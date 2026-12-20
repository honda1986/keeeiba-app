"""馬場が取れていなかった日(2026-10-31〜12-20)の当日の予想を、直した馬場で作り直す(2026-12-20)。

出馬表の見出しの形が変わって馬場が空になり、良として計算していた(keiba.py の parse_header)。
その日に使っていたモデル・馬場差の表・後押しの式(git の履歴の、レースの発走より前の最後のもの)と今のコードで、
馬場だけを直して作り直す(馬場を空のままで作り直すと当日の予想と同じになるレースだけ。
合わないレース(その後コードが変わった)は、当日の予想に馬場を直した分の差だけを足す)。出馬表・馬柱・人気も、そのレースの発走より前の最後の日のファイル(git の履歴)のもの
(後で馬体重・馬柱を取り直した日があるので、今のファイルのままだと当日の予想と合わない)。良のレースは変わらない(空は良として計算していた)ので、稍重・重・不良のレースだけ書き換える。
結果の照合(settle)は今の結果でやり直す。

  python tools/rebaba_repredict.py --check [FROM [TO]]   馬場を空のまま作り直して、元の予想と合うかを数える(保存しない)
  python tools/rebaba_repredict.py [FROM [TO]]           作り直して保存(既定 20261031〜昨日)

git の履歴が要る(浅い clone では古いモデルが無い)。"""
import argparse
import bisect
import collections
import copy
import gzip
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import keiba as K          # noqa: E402
import keiba_logic as L    # noqa: E402
import keiba_model as KM   # noqa: E402
import keiba_push as PU    # noqa: E402
import keiba_speed as SP   # noqa: E402


def git(*a):
    return subprocess.run(["git", "-C", HERE] + list(a), capture_output=True, check=True).stdout


def history(path):
    """そのファイルを変えたコミット [(時刻, sha)](古い順)"""
    rows = [x.split() for x in git("log", "--format=%ct %H", "HEAD", "--", path).decode().split("\n") if x.strip()]
    return sorted((int(t), h) for t, h in rows)


def at(hist, ts):
    """ts より前の最後のコミット(無ければ None)"""
    i = bisect.bisect_right([t for t, _ in hist], ts)
    return hist[i - 1][1] if i else None


_C = {}


def model_at(sha):
    if ("m", sha) not in _C:
        import lightgbm as lgb
        meta = json.loads(git("show", sha + ":" + os.path.basename(KM.META_FILE)))
        names = meta.get("models") or [os.path.basename(KM.MODEL_FILE)]
        _C["m", sha] = ([lgb.Booster(model_str=git("show", sha + ":" + n).decode()) for n in names], meta)
    return _C["m", sha]


def speed_at(sha, key, recs):
    """その時の馬場差の表に、その日の馬柱の走りを足したもの(run_day と同じ)"""
    if ("s", sha, key) not in _C:
        t = json.loads(git("show", sha + ":" + os.path.basename(SP.SPEED_FILE))) if sha else None
        _C["s", sha, key] = SP.extend(copy.deepcopy(t), recs, KM.center_of) if t else None
    return _C["s", sha, key]


def push_at(sha):
    if ("p", sha) not in _C:
        _C["p", sha] = json.loads(git("show", sha + ":keiba/push_model.json")) if sha else None
    return _C["p", sha]


def day_at(sha, d):
    """そのコミットの時の日のファイルに馬柱を戻したもの(keiba.load_day と同じ)"""
    if ("d", sha) not in _C:
        day = json.loads(git("show", "{}:{}/days/{}.json".format(sha, K.OUT, d)))
        try:
            past = json.loads(gzip.decompress(git("show", "{}:{}/past/{}.json.gz".format(sha, K.OUT, d))))
        except (subprocess.CalledProcessError, OSError, ValueError):
            past = {}
        for rid, rc in day["races"].items():
            pm = past.get(rid) or {}
            for h in rc.get("horses") or []:
                if "past" not in h and str(h["umaban"]) in pm:
                    h["past"] = pm[str(h["umaban"])]
        _C["d", sha] = day
    return _C["d", sha]


def use(bst_meta, table, pm):
    KM._MODEL.update(booster=bst_meta[0], meta=bst_meta[1], tried=True)
    SP._TABLE.update(t=table, tried=True)
    PU._M["m"] = pm


def heavy(rc):
    return (rc.get("baba") or "良")[:1] != "良"


def diff(p, q):
    """元の予想 p と作り直した q の違い"""
    a = {h["umaban"]: h for h in p.get("horses") or []}
    b = {h["umaban"]: h for h in q.get("horses") or []}
    dp = max((abs((a[u].get("p3") or 0) - (b[u].get("p3") or 0)) for u in a if u in b), default=0)
    dpush = max((abs((a[u].get(k) or 0) - (b[u].get(k) or 0)) for u in a if u in b for k in ("push", "push2")), default=0)
    return {"p3": dp, "push": dpush, "verdict": p.get("verdict") == q.get("verdict"),
            "marks": (p.get("honmei"), p.get("taikou")) == (q.get("honmei"), q.get("taikou"))}


def shift(p, q0, q1):
    """当日の予想 p に、馬場を直した分の差(q1 - q0。同じモデル・同じコード)だけを足す。印・買い目はそのまま
    (馬場で印や買う/見送りが変わるのは、合うレースで 162 のうち印 1 つだけ)"""
    p = copy.deepcopy(p)
    a = {h["umaban"]: h for h in q0.get("horses") or []}
    b = {h["umaban"]: h for h in q1.get("horses") or []}
    for h in p.get("horses") or []:
        u = h["umaban"]
        for k, nd in (("p3", 3), ("push", 4), ("push2", 4)):
            if h.get(k) is not None and (a.get(u) or {}).get(k) is not None and (b.get(u) or {}).get(k) is not None:
                h[k] = round(h[k] + b[u][k] - a[u][k], nd)
    hs = p.get("horses") or []
    hs.sort(key=lambda h: -(h.get("p3") or 0))
    pu = {h["umaban"]: h.get("p3") for h in hs}
    if p.get("honmei") in pu and p.get("taikou") in pu:
        rest = [h.get("p3") or 0 for h in hs if h["umaban"] not in (p["honmei"], p["taikou"])]
        p1, p2, p3 = pu[p["honmei"]], pu[p["taikou"]], rest[0] if rest else 0
        p.update({"p3": [p1, p2, p3], "gap": round(p2 - p3, 3), "gap12": round(p1 - p2, 3)})
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("frm", nargs="?", default="20261031")
    ap.add_argument("to", nargs="?", default=(datetime.now(K.JST) - timedelta(days=1)).strftime("%Y%m%d"))
    a = ap.parse_args()
    hm, hs, hp = history(os.path.basename(KM.META_FILE)), history(os.path.basename(SP.SPEED_FILE)), history("keiba/push_model.json")
    tot = collections.Counter()
    worst = []
    for f in sorted(os.listdir(os.path.join(K.OUT, "days"))):
        d = f[:8]
        if not f.endswith(".json") or not a.frm <= d <= a.to:
            continue
        day = K.load_day(d)
        races = day["races"]
        today = datetime.strptime(d, "%Y%m%d").date()
        hd = history("{}/days/{}.json".format(K.OUT, d))
        cnt = collections.Counter()
        for rid, rc in sorted(races.items()):
            p = rc.get("pred")
            if (not p or p.get("src") != "live" or not rc.get("horses") or not rc.get("past_at")
                    or not K.target(rid) or not (a.check or heavy(rc))):
                continue
            st = K.start_dt(d, rc.get("start"))
            if not st:
                continue
            ts = int(st.timestamp())
            sha = at(hd, ts)
            r0 = sha and day_at(sha, d)["races"].get(rid)
            if not r0 or not r0.get("horses") or not r0.get("past_at"):
                cnt["no_old"] += 1
                continue
            if r0.get("baba"):                  # 発走前に馬場が取れていた(直したあとの予想)→ そのまま
                cnt["had_baba"] += 1
                continue
            old_day = day_at(sha, d)["races"]
            recs = [r for x in old_day.values() for h in x.get("horses") or [] for r in h.get("past") or []]
            use(model_at(at(hm, ts)), speed_at(at(hs, ts), sha, recs), push_at(at(hp, ts)))
            if a.check:
                q = L.predict(dict(r0, baba=None), today)
                x = diff(p, q)
                cnt["races"] += 1
                cnt["p3_ok"] += x["p3"] < 0.005
                cnt["push_ok"] += x["push"] < 0.005
                cnt["verdict_ok"] += x["verdict"]
                cnt["marks_ok"] += x["marks"]
                worst.append((x["p3"], rid))
                continue
            q0 = L.predict(dict(r0, baba=None), today)
            q1 = L.predict(dict(r0, baba=rc["baba"], baba_yoho=rc.get("baba_yoho")), today)
            x0 = diff(p, q0)
            if x0["p3"] < 0.005 and x0["push"] < 0.005 and x0["verdict"] and x0["marks"]:
                q = q1                          # 馬場が空のままなら当日の予想と同じになる → 作り直したものに替える
                q["rebaba"] = "2026-12-20"
            else:
                q = shift(p, q0, q1)            # 当日の予想と合わない(後でコードが変わった)→ 馬場の分の差だけ足す
                q["rebaba"] = "2026-12-20 差"
                cnt["shifted"] += 1
            q["src"] = "live"
            x = diff(p, q)
            old = rc.get("settle") or {}
            rc["pred"] = q
            K.apply_final(rc, races)
            if rc.get("result"):
                rc["settle"] = L.settle(rc["pred"], rc["result"])
            new = rc.get("settle") or {}
            cnt["races"] += 1
            cnt["verdict_changed"] += not x["verdict"]
            cnt["marks_changed"] += not x["marks"]
            for k in ("stake", "ret"):
                cnt["old_" + k] += old.get(k, 0)
                cnt["new_" + k] += new.get(k, 0)
        if cnt and not a.check:
            K.save_day(d, day)
        print(d, dict(cnt), flush=True)
        tot.update(cnt)
    print("合計", dict(tot))
    if a.check:
        worst.sort(reverse=True)
        print("p3 のずれが大きいレース", [(round(v, 3), r) for v, r in worst[:10]])


if __name__ == "__main__":
    main()

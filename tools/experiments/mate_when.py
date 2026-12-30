"""後押しの買い目の軸と相手は、何時ごろのオッズで決まるか(2026-11-29 からの記録。2026-12-22)
  python tools/experiments/mate_when.py
git に残っている当日の予想ファイル(開催日は10分ごと)の全部の版から、レースごとにオッズと「オッズを取った時刻」(odds_at)を集め、
前日の夜21時・当日の朝9時・発走の60分前・30分前・10分前・発走(ほとんどが1分前に取ったもの)より前でいちばん新しいオッズで後押しの買い目
(軸 x と相手 = 2番人気)を選び直して、確定オッズで選んだものとどれだけ同じかを見る。
決めた時刻より古すぎるオッズ(前日・朝は 12時間、発走前は 15分より古い)しか無いレースは数えない。
後押し(push・push2)と境目は、いちばん新しいファイル・push_model.json のもの(替わるのはオッズだけ)"""
import glob, json, os, subprocess, sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT); os.chdir(ROOT)
import keiba as K, keiba_logic as L, keiba_push as PU
JST = timezone(timedelta(hours=9))
c = PU.load()["cuts"]; W2, X2 = c["win_top"]["0.2"], c["pair_top"]["0.95"]
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout
FROM = "20261129"          # PC が1分おきにオッズを取り始めた日(それより前は直前のオッズが 5〜10分前のもの)
WHEN = ("前日の夜21時", "当日の朝9時", "60分前", "30分前", "10分前", "1分前")


def picks(hs, od):
    return {p["u"]: p["mate"] for p in L.oshi2_picks({h["umaban"]: h.get("push") for h in hs}, {h["umaban"]: h.get("push2") for h in hs}, od, W2, X2, margin=1)}


def when(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=JST)


def one(f):
    """1日分 -> [(時, 値の dict)]"""
    d = os.path.basename(f)[:8]; snap = defaultdict(dict); out = []
    for sha in git("log", "--format=%H", "origin/main", "--", f).split():
        for rid, rc in json.loads(git("show", sha + ":" + f))["races"].items():
            if K.center_of(rid) == "jra" and rc.get("odds_at"):        # 結果と一緒に保存された版にも、発走前に最後に取ったオッズが残っている
                snap[rid][when(rc["odds_at"])] = {h["umaban"]: h["odds"] for h in rc.get("horses") or [] if h.get("odds") and not h.get("scratched")}
    d0 = datetime(int(d[:4]), int(d[4:6]), int(d[6:]), tzinfo=JST)
    for rid, rc in K.load(f, None)["races"].items():
        res = rc.get("result") or {}; pay = res.get("payout") or {}
        if K.center_of(rid) != "jra" or not rc.get("start") or len(res.get("order") or []) < 3 or not pay.get("ワイド") or not pay.get("馬連") or not snap[rid]:
            continue
        hs = (rc.get("pred") or {}).get("horses") or []; fo = {int(u): float(o) for u, o in (res.get("odds") or {}).items() if o}
        fin = picks(hs, fo); fp = sorted(fo, key=lambda u: (fo[u], u))
        st = d0 + timedelta(hours=int(rc["start"][:2]), minutes=int(rc["start"][3:5]))
        ret = lambda p: sum(pay[k].get("{}-{}".format(*sorted(x)), 0) for x in p.items() for k in ("馬連", "ワイド"))
        out.append(("確定", dict(点=2 * len(fin), 払戻=ret(fin))))
        for k, t in zip(WHEN, (d0 - timedelta(hours=3), d0 + timedelta(hours=9), *(st - timedelta(minutes=m) for m in (60, 30, 10, 0)))):
            ok = [a for a in snap[rid] if a <= t and t - a <= timedelta(minutes=720 if k in WHEN[:2] else 15)]
            od = snap[rid][max(ok)] if ok else {}
            if len(od) < 5:
                continue
            p = picks(hs, od); pop = sorted(od, key=lambda u: (float(od[u]), u))
            out.append((k, dict(R=1, 分=(st - max(ok)).total_seconds() / 60, 点=2 * len(p), 払戻=ret(p), 軸=len(p), 確定の軸=len(fin), 軸が同じ=len(set(p) & set(fin)),
                                相手も=sum(p[u] == fin.get(u) for u in p), 人1=pop[0] == fp[0], 人2=pop[1] == fp[1], 上3=pop[1] in fp[:3])))
    return out


if __name__ == "__main__":
    fs = [f for f in sorted(glob.glob("keiba/days/*.json")) if os.path.basename(f)[:8] >= FROM]
    S = defaultdict(lambda: defaultdict(int))
    with Pool(4) as pool:
        for out in pool.imap_unordered(one, fs):
            for k, v in out:
                for a, b in v.items():
                    S[k][a] += b
    for k in WHEN:
        r = S[k]; n = max(r["R"], 1)
        print("{:8s} {:3d}R(平均 {:.0f}分前) | 確定と同じ: 1番人気 {:.0%}・2番人気 {:.0%}(その馬が確定3番人気以内 {:.0%}) | 軸 {}頭(確定 {}頭)・同じ軸 {}・相手も同じ {} | 2点 {:.0f}%".format(
            k, r["R"], r["分"] / n, r["人1"] / n, r["人2"] / n, r["上3"] / n, r["軸"], r["確定の軸"], r["軸が同じ"], r["相手も"], r["払戻"] / max(r["点"], 1)))
    print("確定 2点 {:.0f}%({}点)".format(S["確定"]["払戻"] / S["確定"]["点"], S["確定"]["点"]))

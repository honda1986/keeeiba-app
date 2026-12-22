"""狙い目(「狙」「弱」)の印は、いつ決まるか(2026-11-29 からの記録。2026-12-22)
  python tools/experiments/nerai_when.py
狙い目の点数のうち当日にならないと分からないのは 馬体重・増減・馬場(と取消)。印を付ける線(単勝20倍以下・5倍以下)はオッズで決まる。
  1. 馬体重だけ無い・馬体重も馬場も無い(良とする)形で点数を出し直して、確定オッズで印が何頭替わるか
  2. 前日の夜21時・当日の朝9時・60分前・10分前・1分前に手に入ったオッズで、印が発走時(最後の点数・確定オッズ)とどれだけ同じか。
     60分前までは馬体重なしの点数を使う。オッズの集め方・古すぎるオッズを数えない決まりは mate_when.py と同じ
点数は、いまの式(keiba_nerai.json)で全部出し直したもの"""
import glob, json, os, sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mate_when as MW
import keiba as K, keiba_logic as L, keiba_nerai as N
CUT = N.load(N.APP_FILE)["cuts"]


def marks(nr, od):
    lv = {u: N.level(nr.get(u), od.get(u), CUT) for u in nr}
    return {u for u, v in lv.items() if v == 1}, {u for u, v in lv.items() if v == -1 and od[u] <= 5}


def one(f):
    d = os.path.basename(f)[:8]; day = date(int(d[:4]), int(d[4:6]), int(d[6:])); snap = defaultdict(dict); out = []
    for sha in MW.git("log", "--format=%H", "origin/main", "--", f).split():
        for rid, rc in json.loads(MW.git("show", sha + ":" + f))["races"].items():
            if K.center_of(rid) == "jra" and rc.get("odds_at"):
                snap[rid][MW.when(rc["odds_at"])] = {h["umaban"]: float(h["odds"]) for h in rc.get("horses") or [] if h.get("odds") and not h.get("scratched")}
    d0 = datetime(day.year, day.month, day.day, tzinfo=MW.JST)
    for rid, rc in K.load_day(d)["races"].items():                 # load_day は馬柱(過去のレース)も付ける。付けないと全部が新馬戦と同じ扱いになる
        res = rc.get("result") or {}
        if K.center_of(rid) != "jra" or not rc.get("start") or len(res.get("order") or []) < 3 or not K.target(rid):
            continue
        fo = {int(u): float(o) for u, o in (res.get("odds") or {}).items() if o}
        nr = lambda c: {h["umaban"]: h.get("nr") for h in L.predict(c, day)["horses"] if h.get("nr") is not None}
        light = [dict(h, weight=None, wdiff=None) for h in rc["horses"]]
        full, nw, nb = nr(rc), nr(dict(rc, horses=light)), nr(dict(rc, horses=light, baba="良"))
        if not full or not fo:
            continue
        fin = marks(full, fo); st = d0 + timedelta(hours=int(rc["start"][:2]), minutes=int(rc["start"][3:5]))
        T = [("馬体重なし・確定オッズ", nw, fo), ("馬体重も馬場もなし・確定オッズ", nb, fo)]
        for k, t in zip(MW.WHEN, (d0 - timedelta(hours=3), d0 + timedelta(hours=9), *(st - timedelta(minutes=m) for m in (60, 30, 10, 0)))):
            ok = [a for a in snap[rid] if a <= t and t - a <= timedelta(minutes=720 if k in MW.WHEN[:2] else 15)]
            if ok and len(snap[rid][max(ok)]) >= 5:
                T.append((k, nb if k == MW.WHEN[0] else nw if k in MW.WHEN[1:3] else full, snap[rid][max(ok)]))
        for k, s, od in T:
            m = marks(s, od); out.append((k, [1] + [x for i in (0, 1) for x in (len(m[i]), len(fin[i]), len(m[i] & fin[i]))]))
    return out


if __name__ == "__main__":
    S = defaultdict(lambda: [0] * 7)
    with Pool(4) as pool:
        for out in pool.imap_unordered(one, [f for f in sorted(glob.glob("keiba/days/*.json")) if os.path.basename(f)[:8] >= MW.FROM]):
            for k, v in out:
                S[k] = [a + b for a, b in zip(S[k], v)]
    for k in ("馬体重なし・確定オッズ", "馬体重も馬場もなし・確定オッズ") + MW.WHEN:
        r = S[k]
        if r[0]:
            print("{:16s} {:3d}R | 狙 {}頭のうち発走時も狙 {}({:.0%}) 発走時の {}頭のうち出ていた {:.0%} | 弱 {}頭のうち発走時も弱 {}({:.0%}) 発走時の {}頭のうち出ていた {:.0%}".format(
                k, r[0], r[1], r[3], r[3] / max(r[1], 1), r[2], r[3] / max(r[2], 1), r[4], r[6], r[6] / max(r[4], 1), r[5], r[6] / max(r[5], 1)))

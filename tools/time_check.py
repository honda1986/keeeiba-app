#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""過去のタイムの数値(keiba_time.py)が、次のレースの着順をどれだけ当てるか。開催日ごとに、その日の時点で分かっている走りだけで作り直して数える。
  python tools/time_check.py 20250701 20261227 [何日おき]
  2頭を比べて数値が上の馬が先着した割合・数値1位の馬の勝率・3着内率・単勝と複勝の回収率。比べる相手 = 確定の人気"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import keiba as K            # noqa: E402
import keiba_time as T       # noqa: E402

RS = None


def pair(xs):
    """[(数値, 着順)] -> 数値が上の馬が先着した組, 組の数"""
    c = t = 0.0
    for i, (a, p) in enumerate(xs):
        for b, q in xs[i + 1:]:
            t += 1; c += .5 if a == b else float((a > b) == (p < q))
    return c, t


def one(d):
    races = K.load_day(d)["races"]
    tb = T.day_table(RS, d, races)
    out = []
    for rid, x in tb.items():
        res = races[rid].get("result") or {}; od = res.get("order") or []; fo = res.get("odds") or {}; pay = res.get("payout") or {}
        xs = [(h["t"], od.index(int(u)) + 1, int(u), fo.get(u)) for u, h in x["h"].items() if h["t"] is not None and int(u) in od]
        if len(od) < 5 or len(xs) < 5:
            continue
        xs.sort(key=lambda z: (-z[0], z[2])); u, p = xs[0][2], xs[0][1]
        fav = [(-z[3], z[1]) for z in xs if z[3]]
        kn = next((z[1] for z in sorted(xs, key=lambda z: z[3] or 1e9)), None)
        # 直したタイム(今日の良馬場・今日の斤量)と、数値の広がり
        out.append(pair([z[:2] for z in xs]) + (pair(fav) if len(fav) == len(xs) else (0, 0)) + (p == 1, p <= 3, (pay.get("単勝") or {}).get(str(u), 0), (pay.get("複勝") or {}).get(str(u), 0), kn == 1, kn <= 3, u))
    return d, out


def main(a, b, step=1, load_only=False):
    global RS
    RS = T.load(K.OUT, b, years=int(b[:4]) - int(a[:4]) + T.YEARS)
    days = [os.path.basename(f)[:8] for f in sorted(glob.glob(K.OUT + "/past/*.gz"))]
    days = [d for d in days if a <= d <= b][::step]
    with ProcessPoolExecutor(4) as ex:
        R = [x for _, o in ex.map(one, days, chunksize=2) for x in o]
    s = [sum(x[i] for x in R) for i in range(10)]; n = len(R)
    print("{}〜{} {}日 {}レース: 数値が上の馬が先着 {:.2f}%(人気なら {:.2f}%)/ 数値1位 勝率 {:.1f}% 3着内 {:.1f}% 単勝回収 {:.0f}% 複勝回収 {:.0f}%(1番人気 勝率 {:.1f}% 3着内 {:.1f}%)".format(
        a, b, len(days), n, 100 * s[0] / s[1], 100 * s[2] / max(s[3], 1), 100 * s[4] / n, 100 * s[5] / n, s[6] / n, s[7] / n, 100 * s[8] / n, 100 * s[9] / n), flush=True)


if __name__ == "__main__":
    for kv in filter(None, os.environ.get("TIME_SET", "").split(",")):      # 係数を変えて比べる(例 TIME_SET=OPP=5,FLOOR=99)
        k, v = kv.split("="); setattr(T, k, float(v))
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)

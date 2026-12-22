"""アプリの候補(3連複の期待値・押と狙の馬連)を、予想に後押しが入るレース(新馬戦など過去走の無い馬が多いレースと6頭立て以下を除く)だけで数え直す(2026-12-23)
  BASE=/path/to/dir [PRE=1:0] [PRIOR=_prior] python tools/experiments/use_live.py       … live.json(rid -> 後押しが入るか)も使う"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import use_ev as E
import use_trio as U
B = E.B; LIVE = json.load(open(os.path.join(os.environ["BASE"], "live.json"))); m = B["odds"] <= 20
XC, HI = np.quantile(B["q"][m], .95), np.quantile(E.NR[m], .9)


def one(g):
    a, n = E.ST[g], E.SZ[g]; od = B["odds"][a:a + n]; us = B["u"][a:a + n]; pay = B["pay"][g]; out = []
    ix, e, v = U.pick(g, E.S0[:, a:a + n], E.S1[:, a:a + n], od); H = dict(E.hits(g, "3連複")); K = list(zip(*ix))
    t = [tuple(int(z) for z in K[i]) for i in np.flatnonzero((e >= 1.10) & (v <= 100))]
    f = np.lexsort((us, od))[0]; x = [i for i in range(n) if i != f and od[i] <= 50 and B["q"][a + i] >= XC and E.NR[a + i] >= HI]
    p = [100 * H.get(k, 0) for k in t]; r = [(pay.get("馬連") or {}).get("-".join(str(z) for z in sorted((int(us[i]), int(us[f])))), 0) for i in x]
    return (len(t), sum(p)) if pay.get("3連複") else (0, 0), (len(x), sum(r)) if pay.get("馬連") else (0, 0)


if __name__ == "__main__":
    U.T, U.TI = "3連複", E.TY.index("3連複"); E.S0 = E.fit(E.Z[:, :0]); E.S1 = E.fit(E.Z)
    with Pool(2) as pool:
        E.COEF = E.coef(np.array(sum(pool.map(E.price, np.array_split(np.arange(len(E.SZ)), 24)), [])))
    with Pool(2) as pool:
        R = np.array(pool.map(one, range(len(E.SZ)), chunksize=400), float)
    lv = np.array([LIVE[r] for r in B["rid"]]); yr = np.array(E.RY); tag = os.environ.get("PRE", "確定") + os.environ.get("PRIOR", "")
    for k, nm in enumerate(("3連複 期待値1.10以上・100倍以下", "濃い押+狙(50倍まで)×1番人気 馬連")):
        for t, s in (("全部", np.ones(len(lv), bool)), ("本番で出る", lv), ("出ない", ~lv)):
            q = R[s, k]; print("{:12s} {} {}: {:6.0f}点 {:6.1f}% 大3除く {:6.1f}% [{}]".format(tag, nm, t, q[:, 0].sum(), q[:, 1].sum() / max(q[:, 0].sum(), 1), (q[:, 1].sum() - np.sort(q[:, 1])[-3:].sum()) / max(q[:, 0].sum(), 1),
                  " ".join("{:.0f}".format(R[s & (yr == y), k, 1].sum() / max(R[s & (yr == y), k, 0].sum(), 1)) for y in E.YS)))

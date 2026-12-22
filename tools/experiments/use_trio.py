"""3連複を期待値で選ぶ買い方の中身(use_ev.py のいちばん安定した形。中央。2026-12-22)
  BASE=/path/to/dir [PRE=1:0] [PRIOR=_prior] python tools/experiments/use_trio.py        … 1日の点数・当たるレース・連敗・いちばん深いへこみ
  BASE=/path/to/dir python tools/experiments/use_trio.py real                            … 記録してある本物の発走前オッズ(pre.pkl)で選び直す"""
import os, pickle, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import use_ev as E
B = E.B; FORMS = [(1.05, 50), (1.05, 100), (1.1, 100), (1.15, 100), (1.05, 300), (1.1, 300), (1.15, 300)]
T = os.environ.get("TYPE", "3連複"); TI = E.TY.index(T)


def pick(g, s0, s1, od):
    """-> [(組, 期待値, 払戻の見積もり)] と 当たり {組: 払戻}"""
    n = E.SZ[g]; y = E.YS.index(E.RY[g]); ix = E.idx(T, n); p, q = E.combos(s0, n)[T][ix], E.combos(s1, n)[T][ix]; c = E.COEF[TI, y]; l = np.log(np.maximum(p, 1e-9))
    v = np.maximum(np.minimum(np.exp(c[0] + c[1] * l + c[2] * l * l) * c[3], 1e8), 1.0) if T != "単勝" else od; e = q * v
    return ix, e, v


def one(g):
    a, n = E.ST[g], E.SZ[g]; ix, e, v = pick(g, E.S0[:, a:a + n], E.S1[:, a:a + n], B["odds"][a:a + n]); H = dict(E.hits(g, T)); K = list(zip(*ix)); out = []
    for line, cap in FORMS:
        m = np.flatnonzero((e >= line) & (v <= cap)); out.append((len(m), sum(H.get(tuple(int(z) for z in K[i]), 0) for i in m)))
    return out


def main():
    ok = [g for g in range(len(E.SZ)) if B["pay"][g].get(T)]
    with Pool(4) as pool:
        R = np.array(pool.map(one, ok, chunksize=400))
    dt = np.array([B["date"][g] for g in ok])
    for i, (line, cap) in enumerate(FORMS):
        n, p = R[:, i, 0], R[:, i, 1]; b = n > 0; o = np.argsort(dt[b], kind="stable"); hit = (p[b] > 0)[o]; run = best = 0
        for h in hit:
            run = 0 if h else run + 1; best = max(best, run)
        d, di = np.unique(dt, return_inverse=True); dn, dp = np.bincount(di, n), np.bincount(di, p); cu = np.cumsum(dp - dn); dd = (np.maximum.accumulate(np.maximum(cu, 0)) - cu).max(); w = dn > 0
        print("{} 期待値≧{} 見積もり≦{}倍: {:6.0f}点 {:5.1f}% | 買うレース {:.0%}・1レース {:.1f}点・1日 {:.0f}点 | 当たるレース {:.1%}・いちばん長い外れ続き {}レース | プラスの日 {:.0%} | いちばん深いへこみ {:.0f}点分(全部の儲け {:.0f}点分)".format(
            T, line, cap, n.sum(), 100 * p.sum() / n.sum(), b.mean(), n[b].mean(), dn[w].mean(), hit.mean(), best, (dp[w] > dn[w]).mean(), dd, p.sum() - n.sum()))


def real():
    import use_pre as U
    P = pickle.load(open(os.path.join(os.environ["BASE"], "pre.pkl"), "rb")); k = B["BW"].shape[1]; f = E.B["odds"]
    def S(X, Zc):
        s = np.array([X @ E.BFIT[j, "2026", Zc.shape[1]][:k] + Zc @ E.BFIT[j, "2026", Zc.shape[1]][k:] for j in range(3)]); return np.exp(s - s.max(axis=1, keepdims=True))
    for m in (0, 10):
        A = defaultdict(lambda: [0] * 5); r = 0
        for (rid, mm), (od, tp, wide) in P.items():
            if mm != m or rid not in U.AT:
                continue
            g = U.AT[rid]; a, n = E.ST[g], E.SZ[g]; us = B["u"][a:a + n].tolist()
            if any(u not in od or od[u] <= 1 for u in us) or not B["pay"][g].get(T) or not tp or not wide:
                continue
            r += 1; Zc = E.Z[a:a + n]; X = U.bw(od, us, tp, wide); H = dict(E.hits(g, T)); po = np.array([od[u] for u in us])
            Q = [pick(g, E.S0[:, a:a + n], E.S1[:, a:a + n], f[a:a + n]), pick(g, S(X, Zc[:, :0]), S(X, Zc), po)]; K = [tuple(int(z) for z in t) for t in zip(*Q[0][0])]
            for fm in FORMS:
                M = [(e >= fm[0]) & (v <= fm[1]) for _, e, v in Q]; pv = np.array([H.get(t, 0) for t in K]); z = A[fm]
                for j, v in enumerate((M[0].sum(), pv[M[0]].sum(), M[1].sum(), pv[M[1]].sum(), (M[0] & M[1]).sum())):
                    z[j] += v
        print("■ 本物の発走前オッズ({}分前) {}レース".format(m or 1, r))
        for fm, z in A.items():
            print("  {} 期待値≧{} 見積もり≦{}倍: 確定で {:5d}点 {:5.1f}% | 発走前で {:5d}点 {:5.1f}% | 発走前のうち確定でも同じ {:.0%}".format(T, *fm, z[0], 100 * z[1] / max(z[0], 1), z[2], 100 * z[3] / max(z[2], 1), z[4] / max(z[2], 1)))


if __name__ == "__main__":
    E.S0 = E.fit(E.Z[:, :0]); E.S1 = E.fit(E.Z)
    with Pool(4) as pool:
        E.COEF = E.coef(np.array(sum(pool.map(E.price, np.array_split(np.arange(len(E.SZ)), 24)), [])))
    real() if sys.argv[1:] == ["real"] else main()

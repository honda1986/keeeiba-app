"""5年分のレースに「発走前に見えるオッズ」を再現する(use_marks.py・use_ev.py が使う。2026-12-22)
use_pre.py が集めた 発走前のオッズ(pre.pkl)と確定オッズの差を、確定オッズの近い馬ごとに集めておき、昔のレースの馬に1頭ずつ当てはめる。
前提: 確定オッズが同じなら、発走前のオッズが高かったか低かったかは着順と関係ない(市場の最後の値段がいちばん正しい)。
1分前は PC が1分おきに取り始めた 11/29 から、10分前は(更新が10分ごとなので実際は10〜25分前)11/1 からの記録"""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import keiba_push as PU
BIN = np.log([1.5, 2, 2.5, 3, 4, 5, 7, 10, 14, 20, 30, 50, 80, 150])


def strength(od, us, tp, wide):
    """レースの中でそろえた 単勝・3連複・ワイドの売れ方(train_push.build の zq・zt・zw と同じ)と log q"""
    q = np.array([1 / od[u] for u in us]); q = q / q.sum(); ts, ws = {}, {}
    for k, v in (tp or {}).items():
        for t in k.split("-"):
            ts[int(t)] = ts.get(int(t), 0) + v
    for k, v in (wide or {}).items():
        lo, hi = v if isinstance(v, (list, tuple)) else (v, v)
        if lo and lo > 1:
            for t in k.split("-"):
                ws[int(t)] = ws.get(int(t), 0) + 2 / (lo + hi)
    lz = lambda d: np.array(PU.zs([float(np.log(d[u])) if d.get(u) else None for u in us])); l = np.log(q)
    return l, np.array(PU.zs(l.tolist())), lz(ts), lz(ws)


def table(B, minutes):
    """確定オッズの段ごとの [log(発走前/確定), zt の差, zw の差]"""
    P = pickle.load(open(os.path.join(os.environ["BASE"], "pre.pkl"), "rb")); at = {r: i for i, r in enumerate(B["rid"])}; st = np.concatenate([[0], np.cumsum(B["sizes"])[:-1]]); X, K = [], []
    for (rid, m), (od, tp, wide) in P.items():
        g = at.get(rid)
        if m != (0 if minutes == 1 else 10) or g is None or (m == 0 and B["date"][g] < "20261129"):
            continue
        a, n = st[g], B["sizes"][g]; us = B["u"][a:a + n].tolist()
        if any(u not in od or od[u] <= 1 for u in us):
            continue
        _, _, zt, zw = strength(od, us, tp, wide); f = B["odds"][a:a + n]; ok = tp and wide
        X += [(np.log(od[u] / f[i]), zt[i] - B["BW"][a + i, 3] if ok else 0, zw[i] - B["BW"][a + i, 4] if ok else 0) for i, u in enumerate(us)]; K += list(np.digitize(np.log(f), BIN))
    X, K = np.array(X), np.array(K)
    return [X[K == k] if (K == k).sum() >= 15 else X[np.abs(K - k) <= 2] for k in range(len(BIN) + 1)]


def apply(B, minutes, seed):
    """-> (発走前のオッズ, オッズの土台の材料 BW)"""
    T = table(B, minutes); rg = np.random.default_rng(seed); k = np.digitize(np.log(B["odds"]), BIN); d = np.zeros((len(k), 3))
    for j, t in enumerate(T):
        m = k == j; d[m] = t[rg.integers(0, len(t), m.sum())]
    o = np.maximum(np.round(B["odds"] * np.exp(d[:, 0]), 1), 1.1); G = np.repeat(np.arange(len(B["sizes"])), B["sizes"]); q = 1 / o; l = np.log(q / np.bincount(G, q)[G])
    mu = np.bincount(G, l) / B["sizes"]; sd = np.sqrt(np.bincount(G, (l - mu[G]) ** 2) / B["sizes"]); zq = np.clip((l - mu[G]) / np.maximum(sd[G], 1e-9), -PU.CLIP, PU.CLIP)
    return o, np.column_stack([l, l ** 2, zq, B["BW"][:, 3] + d[:, 1], B["BW"][:, 4] + d[:, 2]])

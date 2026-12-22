"""後押しと狙い目の点数を合わせた確率で、全部の券種の期待値を出し、高い組を全部買ったら(点数は問わない。中央 2022〜2026年。2026-12-22)
  BASE=/path/to/dir python tools/experiments/use_ev.py [both|push|nerai]
確率: 1着・2着・3着を順に選ぶ形(着ごとに別の条件つきロジット)。材料は オッズの土台(売れ方の曲がり) + 後押し2つ + 狙い目。その年を除いて学ぶ
値段: 単勝は確定オッズ。ほかの券種の全部の組のオッズは昔の分が無いので、オッズだけの確率から「当たったときの払戻」を当てる式(その年を除いて、当たった組で合わせる)で見積もる
期待値 = 合わせた確率 × 値段。期待値の線 × 見積もりの払戻の上限 を並べ、use_marks.py と同じ手順(2022〜2024 で選び、2025・2026 で1回だけ確かめる)で見る
PRE=1:種 / PRE=10:種 … 発走の1分前・10分前のオッズ(use_noise.py)で選ぶ  PRIOR=_prior … 前の年までの成績だけの点数  SHUF=種 … 点数を入れ替えた対照。まとめは use_gate.py"""
import os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_push as TP
P_ = os.environ.get("PRIOR", "")                # PRIOR=_prior なら、前の年までの成績だけで作った点数(2024〜2026年)
B = pickle.load(open(os.path.join(os.environ["BASE"], "base%s.pkl" % P_), "rb")); NR = np.load(os.path.join(os.environ["BASE"], "nr%s.npy" % P_))
FO, BW0 = B["odds"], B["BW"]
if os.environ.get("PRE"):                         # use_marks.py と同じ。式は確定オッズで学び、選ぶときだけ発走前のオッズを使う
    import use_noise
    B["odds"], B["BW"] = use_noise.apply(B, *map(int, os.environ["PRE"].split(":")))
SZ = B["sizes"]; ST = np.concatenate([[0], np.cumsum(SZ)[:-1]]); RY = B["year"]; HY = np.repeat(RY, SZ); YS = ("2022", "2023", "2024", "2025", "2026"); G = np.repeat(np.arange(len(SZ)), SZ)
MODE = sys.argv[1] if sys.argv[1:2] and sys.argv[1] in ("both", "push", "nerai") else "both"
Z = np.column_stack({"both": (B["w"], B["q"], NR), "push": (B["w"], B["q"]), "nerai": (NR,)}[MODE])
TY = ("単勝", "複勝", "馬連", "ワイド", "馬単", "3連複", "3連単"); EV = np.array([.9, .95, 1., 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5]); CAP = np.array([5, 10, 20, 50, 100, 300, 1e9])
POS = np.zeros(len(G), int)
for g, o in enumerate(B["order"]):
    m = {u: i + 1 for i, u in enumerate(o[:3])}; a = ST[g]
    for i in range(SZ[g]):
        POS[a + i] = m.get(int(B["u"][a + i]), 0)


ZT = Z                                            # 対照(SHUF=種): 式は本物の点数で学び、選ぶときだけ 同じ年・同じくらいのオッズの馬どうしで点数を入れ替える(点数と着順の関係だけを消す)
if os.environ.get("SHUF"):
    rg = np.random.default_rng(int(os.environ["SHUF"])); ky = np.digitize(np.log(FO), np.log([2, 3, 5, 7, 10, 15, 20, 30, 50, 100])) + 100 * HY.astype(int); ZT = Z.copy()
    for k in np.unique(ky):
        i = np.flatnonzero(ky == k); ZT[i] = Z[rg.permutation(i)]
BFIT = {}


def fit(Zc):
    """着ごと(1〜3着)の式。先に来た馬は除いて選ぶ。-> 年ごとの exp(点数)[着, 馬]"""
    S = np.zeros((3, len(G)))
    for k in range(3):
        keep = ~((POS > 0) & (POS <= k)); y = (POS == k + 1).astype(float); ok = np.bincount(G[keep], y[keep], len(SZ)) == 1; keep &= ok[G]
        for yy in YS:
            tr = keep & (HY != yy); s = np.bincount(G[tr], minlength=len(SZ)); b = TP.fit_win(BW0[tr], Zc[tr], y[tr], s[s > 0], l2=1.0, full=True); BFIT[k, yy, Zc.shape[1]] = b
            te = HY == yy; S[k, te] = B["BW"][te] @ b[:B["BW"].shape[1]] + (ZT if Zc.shape[1] else Zc)[te] @ b[B["BW"].shape[1]:]
            if yy == "2026" and Zc.shape[1] and not os.environ.get("PRE"):
                print("  {}着の式の重み {}".format(k + 1, np.round(b[B["BW"].shape[1]:], 2)), flush=True)
    return np.exp(S - S.max(axis=1, keepdims=True))


def combos(s, n):
    """1レースの券種ごとの確率(行列)"""
    a, b, c = s; M = a[:, None] / a.sum() * b[None] / (b.sum() - b)[:, None]; np.fill_diagonal(M, 0)
    T = M[:, :, None] * c[None, None] / np.maximum(c.sum() - c[:, None] - c[None], 1e-12)[:, :, None]; i = np.arange(n); T[i, :, i] = 0; T[:, i, i] = 0; T[i, i, :] = 0
    W = T.sum(2) + T.sum(1) + T.sum(0); U = M + M.T; tri = T + T.transpose(0, 2, 1); tri = tri + tri.transpose(1, 0, 2) + tri.transpose(2, 1, 0)
    return {"単勝": a / a.sum(), "複勝": (M.sum(1) + M.sum(0) + (T.sum((0, 1)) if n >= 8 else 0)), "馬連": U, "ワイド": W + W.T, "馬単": M, "3連複": tri, "3連単": T}


def idx(t, n, cache={}):
    if (t, n) not in cache:
        if t in ("単勝", "複勝"):
            cache[t, n] = (np.arange(n),)
        elif t in ("馬連", "ワイド"):
            cache[t, n] = np.triu_indices(n, 1)
        elif t == "3連複":
            i, j, k = np.indices((n, n, n)); cache[t, n] = np.nonzero((i < j) & (j < k))
        else:
            cache[t, n] = np.nonzero(np.ones((n,) * (2 if t == "馬単" else 3), bool))
    return cache[t, n]


def hits(g, t):
    a, n = ST[g], SZ[g]; at = {int(u): i for i, u in enumerate(B["u"][a:a + n])}; out = []
    for k, v in (B["pay"][g].get(t) or {}).items():
        us = [at.get(int(x)) for x in k.split("-")]
        if None not in us:
            out.append((tuple(us) if t in ("馬単", "3連単") else tuple(sorted(us)), v / 100))
    return out


def price(gs):
    """当たった組の (券種, 年, log 市場の確率, log 払戻)"""
    out = []
    for g in gs:
        a, n = ST[g], SZ[g]; P = combos(S0[:, a:a + n], n)
        out += [(TY.index(t), int(RY[g]), np.log(max(P[t][ix], 1e-9)), np.log(v)) for t in TY for ix, v in hits(g, t) if v > 0]
    return out


def coef(A):
    """払戻を当てる式(券種・年ごと。その年を除く)"""
    C = np.zeros((len(TY), 5, 4))
    for ti in range(1, len(TY)):
        for yi, y in enumerate(YS):
            r = A[(A[:, 0] == ti) & (A[:, 1] != int(y))]; X = np.column_stack([np.ones(len(r)), r[:, 2], r[:, 2] ** 2]); b = np.linalg.lstsq(X, r[:, 3], rcond=None)[0]; C[ti, yi] = [*b, np.exp(r[:, 3] - X @ b).mean()]
    return C


def bets(gs):
    N = np.zeros((len(TY), len(EV), len(CAP), 5)); H = []
    for g in gs:
        a, n = ST[g], SZ[g]; y = YS.index(RY[g]); P, Q = combos(S0[:, a:a + n], n), combos(S1[:, a:a + n], n)
        for ti, t in enumerate(TY):
            if not B["pay"][g].get(t):
                continue
            ix = idx(t, n); o = B["odds"][a:a + n] if t == "単勝" else None; c = COEF[ti, y]
            pr = (lambda p: np.minimum(np.exp(c[0] + c[1] * p + c[2] * p * p) * c[3], 1e8)) if o is None else None
            v = o if o is not None else np.maximum(pr(np.log(np.maximum(P[t][ix], 1e-9))), 1.0); e = np.digitize(Q[t][ix] * v, EV) - 1; k = np.searchsorted(CAP, v); m = e >= 0
            np.add.at(N, (ti, e[m], k[m], y), 1)
            for h, pay in hits(g, t):
                vv = o[h[0]] if o is not None else max(pr(np.log(max(P[t][h], 1e-9))), 1.0); ee = int(np.digitize(Q[t][h] * vv, EV)) - 1
                if ee >= 0:
                    H.append((ti, ee, int(np.searchsorted(CAP, vv)), y, pay))
    return N, H


if __name__ == "__main__":
    t0 = time.time(); print("材料:", MODE); S0 = fit(Z[:, :0]); S1 = fit(Z); w = POS == 1; w &= (np.bincount(G, w, len(SZ)) == 1)[G]
    ll = lambda S: np.log(S[0] / np.bincount(G, S[0], len(SZ))[G])[w]; print("1着の当たり方の伸び(オッズだけの式から) {:+.1f} ({:.0f}秒)".format((ll(S1) - ll(S0)).sum(), time.time() - t0), flush=True)
    part = np.array_split(np.arange(len(SZ)), 24)
    with Pool(4) as pool:
        A = np.array(sum(pool.map(price, part), []))
    COEF = coef(A)
    with Pool(4) as pool:
        out = pool.map(bets, part)
    N = sum(n for n, _ in out); H = np.array(sum((h for _, h in out), [])); C = []; print("{:.0f}秒".format(time.time() - t0))
    for ti, t in enumerate(TY):
        for ei, e in enumerate(EV):
            for ci, cap in enumerate(CAP):
                n = N[ti, ei:, :ci + 1].sum((0, 1)); h = H[(H[:, 0] == ti) & (H[:, 1] >= ei) & (H[:, 2] <= ci)]; p = np.bincount(h[:, 3].astype(int), h[:, 4], 5)
                if n[:3].sum() < 180 or (ci and N[ti, ei:, ci].sum() == 0):
                    continue
                roi = lambda s: 100 * p[s].sum() / max(n[s].sum(), 1); ex = lambda s: 100 * (p[s].sum() - np.sort(h[np.isin(h[:, 3], np.arange(5)[s]), 4])[-3:].sum()) / max(n[s].sum(), 1)
                yr = 100 * p / np.maximum(n, 1); a, z, f = slice(0, 3), slice(3, 5), slice(0, 5)
                C.append((t, e, cap, int(n.sum()), len(h) / max(n.sum(), 1), roi(f), ex(f), roi(a), roi(z), yr, roi(a) >= 105 and yr[a].min() >= 95 and ex(a) >= 100, roi(z) >= 100 and yr[z].min() >= 90, roi(f) >= 100 and yr.min() >= 90 and ex(f) >= 100 and n.sum() >= 300))
    show = lambda c: "{:4s} 期待値≧{:.2f} 払戻の見積もり≦{:>5s}倍 {:8d}点 的中{:5.1%} | 5年 {:5.1f}% 大3除く {:5.1f}% | 選ぶ3年 {:5.1f}% 確かめる2年 {:5.1f}% | {}{}".format(
        c[0], c[1], "なし" if c[2] > 1e8 else str(int(c[2])), c[3], c[4], c[5], c[6], c[7], c[8], " ".join("{:4.0f}".format(v) for v in c[9]), "  ①" * bool(c[10]) + "②" * bool(c[10] and c[11]) + "③" * bool(c[10] and c[11] and c[12]))
    print("並べた形 {} → 1 で {} → 2 で {} → 3 で {}".format(len(C), sum(c[10] for c in C), sum(c[10] and c[11] for c in C), sum(c[10] and c[11] and c[12] for c in C)))
    pickle.dump(C, open(os.path.join(os.environ["BASE"], "ev_%s%s_%s%s.pkl" % (MODE, P_, os.environ.get("PRE", "").replace(":", "_"), "_s" + os.environ["SHUF"] if os.environ.get("SHUF") else "")), "wb"))
    print("■ 残ったもの"); print(*[show(c) for c in C if c[10] and c[11]], sep="\n")
    print("■ 券種ごと(払戻の上限なし・50倍)"); print(*[show(c) for c in C if c[2] in (50, 1e9) and c[1] in (.95, 1., 1.1, 1.2, 1.3, 1.5)], sep="\n")

"""狙い目(狙・弱)と後押し(押)をどう買いに使うか: 軸 × 相手 × 券種 × レースの形を総当たりで見る(中央 2022〜2026年。2026-12-22)
  BASE=/path/to/dir python tools/experiments/use_marks.py            … base.pkl・nr.npy は use_base.py で作る
  BASE=/path/to/dir python tools/experiments/use_marks.py shuffle N  … 印を、オッズの近いほかの馬のものと入れ替えて(= 印に意味が無いとして)同じことをする
点数はその年を除いて作った式。払戻・人気・オッズは確定。券種と点数は問わない(利用者の希望)。

たくさん(1万通り以上)並べるので、良く見えるものが偶然たくさん出る。先に決めた手順:
  1. 2022〜2024年だけで選ぶ: 回収率 105%以上・どの年も 95%以上・大きい払戻3つを除いて 100%以上・180点以上・90レース以上
  2. 選んだものを、選ぶのに使っていない 2025・2026年で1回だけ確かめる: 合計 100%以上・どちらの年も 90%以上
  3. 残ったものに、いつもの決まり(5年で 100%以上・どの年も 90%以上・大きい払戻3つを除いて 100%以上・300点以上)
軸(x): 濃い / 濃い+1着の式も上1割(両方) / 狙 / 濃い+狙 / 押(濃いか薄い)+狙 / 濃いか狙(どれも単勝20倍以下) / 濃い+狙の50倍以下 / 5倍以下の狙 /
       1番人気 / 弱でない(狙い目も後押しも下2割でない)いちばん人気 / ◎(モデルの1位)で押か狙 / ◎で弱でない
相手(x は除く): 1番人気 / 2番人気(1番人気と x を除いたいちばん人気) / 3番人気 / 人気の上2・上3・上5 / 弱でない馬の人気1・上2・上3 / ◎ / ◎○ / 濃いか狙のほかの馬
券種: 単勝・複勝 / 馬連・ワイド・馬単 x→相手・馬単 相手→x / 3連複・3連単(x が1着・2着・3着)"""
import itertools, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
P_ = os.environ.get("PRIOR", "")                # PRIOR=_prior なら、前の年までの成績だけで作った点数(2024〜2026年)
B = pickle.load(open(os.path.join(os.environ["BASE"], "base%s.pkl" % P_), "rb")); B["nr"] = np.load(os.path.join(os.environ["BASE"], "nr%s.npy" % P_))
FO = B["odds"]
if os.environ.get("PRE"):                         # PRE=1 / PRE=10 なら、発走の1分前・10分前に見えるオッズを5年分に再現して選ぶ(use_noise.py。払戻は本物)。種は SEEDS 回分の平均
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import use_noise
SZ = B["sizes"]; ST = np.concatenate([[0], np.cumsum(SZ)[:-1]]); YR = B["year"]; YS = ("2022", "2023", "2024", "2025", "2026")
AX = ("濃い", "両方", "狙", "濃い+狙", "押+狙", "濃いか狙", "濃い+狙(50倍まで)", "狙(5倍以下)", "1番人気", "弱でない1番目", "◎で押か狙", "◎で弱でない")
PT = ("1番人気", "2番人気", "3番人気", "◎", "弱でない1番目", "人気上2", "人気上3", "人気上5", "弱でない上2", "弱でない上3", "◎○", "濃いか狙")
P2, P3 = ("馬連", "ワイド", "馬単 x→", "馬単 →x"), ("3連複", "3連単 x1着", "3連単 x2着", "3連単 x3着")
KEYS = [(a, "", t) for a in AX for t in ("単勝", "複勝")] + [(a, p, t) for a in AX for p in PT for t in P2] + [(a, p, t) for a in AX for p in PT[5:] for t in P3]
IX = {k: i for i, k in enumerate(KEYS)}
CO = ("全部", "1人気が後押し弱(2倍超。今の買い目)", "1人気が狙い目弱", "1人気がどちらも弱", "1人気がどちらか弱", "1人気がどちらも弱でない", "1人気に押か狙", "1・2人気とも狙い目弱", "1人気2倍未満", "1人気3倍以上",
      "14頭以上", "12頭以下", "濃いか狙が2頭以上", "濃いか狙が1頭だけ", "今の買い目で2人気が弱でない", "今の買い目で2人気が弱")


def prep(w, q, nr):
    m = B["odds"] <= 20
    return {"X2": np.quantile(q[m], .95), "W9": np.quantile(w[m], .9), "W2": np.quantile(w[m], .2), "HI": np.quantile(nr[m], .9), "LO": np.quantile(nr[m], .2)}


def race(g, w, q, nr, c, sets=None):
    a, n = ST[g], SZ[g]; U = B["u"][a:a + n]; od = B["odds"][a:a + n]; w, q, nr, p3 = w[a:a + n], q[a:a + n], nr[a:a + n], B["p3"][a:a + n]; pay = B["pay"][g]
    r = np.argsort(od, kind="stable"); i20 = od <= 20
    D = i20 & (q >= c["X2"]); Us = i20 & (w >= c["W9"]); N = i20 & (nr >= c["HI"]); wn = i20 & (nr <= c["LO"]); wp = i20 & (w <= c["W2"]); wk = wn | wp; f, f2 = r[0], r[1]
    s = lambda m: [i for i in r if m[i]]; nw = [i for i in r if not wk[i]]; hon = np.argsort(-p3, kind="stable")
    ax = (s(D), s(D & Us), s(N), s(D & N), s((D | Us) & N), s(D | N), s((od <= 50) & (q >= c["X2"]) & (nr >= c["HI"])), s(N & (od <= 5)), [f], nw[:1], [hon[0]] if D[hon[0]] or Us[hon[0]] or N[hon[0]] else [], [hon[0]] if not wk[hon[0]] else [])
    dn = s(D | N); nd = len(dn)
    co = (1, wp[f] and od[f] > 2, wn[f], wp[f] and wn[f], wk[f], not wk[f], D[f] or Us[f] or N[f], wn[f] and wn[f2], od[f] < 2, od[f] >= 3, n >= 14, n <= 12, nd >= 2, nd == 1, wp[f] and od[f] > 2 and not wn[f2], wp[f] and od[f] > 2 and wn[f2])
    un = lambda i, j: "-".join(map(str, sorted((U[i], U[j])))); out = []
    def put(k, cs, t):
        if sets is not None and cs:
            sets[IX[k]] = set(cs)
        if cs and pay.get(t):
            out.append((IX[k], len(cs), sum(pay[t].get(x, 0) for x in cs)))
    for A, xs in zip(AX, ax):
        if not xs:
            continue
        for t in ("単勝", "複勝"):
            put((A, "", t), [str(U[i]) for i in xs], t)
        for j, p in enumerate(PT):
            S = {t: set() for t in P2 + P3}
            for x in xs:
                o = [i for i in r if i != x]; nf = [i for i in o if i != f]
                b = ([f] if f != x else [], nf[:1], nf[1:2], [hon[0]] if hon[0] != x else [], [i for i in nw if i != x][:1], o[:2], o[:3], o[:5], [i for i in nw if i != x][:2], [i for i in nw if i != x][:3], [i for i in hon if i != x][:2], [i for i in dn if i != x])[j]
                for i in b:
                    k = un(x, i); S["馬連"].add(k); S["ワイド"].add(k); S["馬単 x→"].add("{}-{}".format(U[x], U[i])); S["馬単 →x"].add("{}-{}".format(U[i], U[x]))
                if j >= 5:
                    for i, k in itertools.combinations(b, 2):
                        S["3連複"].add("-".join(map(str, sorted((U[x], U[i], U[k])))))
                    for i, k in itertools.permutations(b, 2):
                        S["3連単 x1着"].add("{}-{}-{}".format(U[x], U[i], U[k])); S["3連単 x2着"].add("{}-{}-{}".format(U[i], U[x], U[k])); S["3連単 x3着"].add("{}-{}-{}".format(U[i], U[k], U[x]))
            for t in P2 + (P3 if j >= 5 else ()):
                put((A, p, t), S[t], t.split()[0])
    return co, out


def chunk(a):
    gs, seed = a; w, q, nr = shuffled(seed); c = prep(w, q, nr); R = [race(g, w, q, nr, c) for g in gs]
    e = [(g, k, n, p) for g, (_, o) in zip(gs, R) for k, n, p in o]
    return np.array([co for co, _ in R], bool), np.array(e, np.float32).reshape(-1, 4)


def shuffled(seed):
    """seed があれば、同じ年・オッズの近い馬(200頭ずつ)の中で 3つの点数をまとめて入れ替える"""
    w, q, nr = B["w"], B["q"], B["nr"]
    if seed is None:
        return w, q, nr
    rg = np.random.default_rng(seed); o = np.lexsort((B["odds"], np.repeat(YR, SZ))); p = np.arange(len(o))
    for i in range(0, len(o), 200):
        b = o[i:i + 200]; p[b] = b[rg.permutation(len(b))]
    return w[p], q[p], nr[p]


PARTS = (("前", slice(0, 3)), ("後", slice(3, 5)), ("全", slice(0, 5)))


def tally(seed=None):
    """1回分を数える -> 条件ごとの [点数, 払戻, レース, 当たったレース] × 年 と、大きい払戻3つの合計"""
    with Pool(4) as pool:                       # オッズ(B)を替えてから分かれるように、毎回作る
        out = pool.map(chunk, [(gs, seed) for gs in np.array_split(np.arange(len(SZ)), 16)])
    C = np.vstack([a for a, _ in out]); E = np.vstack([b for _, b in out]); g, k = E[:, 0].astype(int), E[:, 1].astype(int); yi = np.searchsorted(YS, YR)[g]; ix = k * 5 + yi; K = len(KEYS)
    h = np.flatnonzero(E[:, 3] > 0); h = h[np.lexsort((-E[h, 3], k[h]))]; T = np.zeros((len(CO), 4, K, 5)); top = np.zeros((len(CO), 3, K))
    for ci in range(len(CO)):
        m = C[g, ci]; x = ix[m]; f = lambda v: np.bincount(x, v, K * 5).reshape(K, 5); T[ci] = f(E[m, 2]), f(E[m, 3]), f(None), f((E[m, 3] > 0).astype(float))
        for pi, (_, sl) in enumerate(PARTS):
            q = h[m[h] & (yi[h] >= sl.start) & (yi[h] < sl.stop)]; kk = k[q]; rk = np.arange(len(q)) - np.searchsorted(kk, kk); top[ci, pi] = np.bincount(kk[rk < 3], E[q, 3][rk < 3], K)
    return T, top


def table(seeds=(None,)):
    """seeds の分を平均する。seeds は印の入れ替えの種(shuffle)か、PRE のときは発走前のオッズの種"""
    T = top = 0
    for s in seeds:
        if os.environ.get("PRE"):
            B["odds"], _ = use_noise.apply(dict(B, odds=FO), int(os.environ["PRE"]), s)
        a, b = tally(None if os.environ.get("PRE") else s); T, top = T + a / len(seeds), top + b / len(seeds)
    R = {}
    with np.errstate(all="ignore"):
        for ci, cn in enumerate(CO):
            for pi, (part, sl) in enumerate(PARTS):
                n, p, r, h = T[ci][:, :, sl]; sn, sp = n.sum(1), p.sum(1); R[cn, part] = {"n": sn, "R": r.sum(1), "hit": h.sum(1) / r.sum(1), "roi": sp / sn, "ex": (sp - top[ci, pi]) / sn, "yr": (p / n).T}
    return R


def select(R):
    """手順 1 -> [(条件, 鍵の番号)]"""
    S = []
    for cn in CO:
        a = R[cn, "前"]
        with np.errstate(all="ignore"):
            ok = (a["roi"] >= 105) & (np.nanmin(np.where(np.isfinite(a["yr"]), a["yr"], 0), axis=0) >= 95) & (a["ex"] >= 100) & (a["n"] >= 180) & (a["R"] >= 90)
        S += [(cn, i) for i in np.flatnonzero(ok)]
    return S


def confirm(R, S):
    return [(c, i) for c, i in S if R[c, "後"]["roi"][i] >= 100 and R[c, "後"]["yr"][:, i].min() >= 90]


def rule5(R, S):
    return [(c, i) for c, i in S if (a := R[c, "全"])["roi"][i] >= 100 and a["yr"][:, i].min() >= 90 and a["ex"][i] >= 100 and a["n"][i] >= 300]


def line(R, c, i):
    a, b, z = R[c, "全"], R[c, "前"], R[c, "後"]; k = KEYS[i]
    return "{:22s} x={:12s} {:10s} {:9s} {:6.0f}点 {:5.0f}R 当たるR {:5.1%} | 5年 {:5.1f}% 大3除く {:5.1f}% | 選ぶ3年 {:5.1f}% 確かめる2年 {:5.1f}% | {}".format(
        c, k[0], k[1], k[2], a["n"][i], a["R"][i], a["hit"][i], a["roi"][i], a["ex"][i], b["roi"][i], z["roi"][i], " ".join("{:4.0f}".format(v) for v in a["yr"][:, i]))


if __name__ == "__main__":
    t0 = time.time(); PRE = os.environ.get("PRE", "")
    if sys.argv[1:2] == ["shuffle"]:
        for s in range(int(sys.argv[2])):
            R = table((s,)); S = select(R); C_ = confirm(R, S); print("入れ替え{}: 1 {} → 2 {} → 3 {}".format(s, len(S), len(C_), len(rule5(R, C_))), flush=True)
        sys.exit()
    R = table(range(int(os.environ.get("SEEDS", 3))) if PRE else (None,))
    pickle.dump(R, open(os.path.join(os.environ["BASE"], "marks%s%s.pkl" % (P_, PRE)), "wb"))
    tried = sum(int((R[c, "前"]["n"] >= 180).sum()) for c in CO); S = select(R); C_ = confirm(R, S); F = rule5(R, C_)
    print("並べた形 {}(180点以上) → 1 で {} → 2 で {} → 3 で {} ({:.0f}秒)".format(tried, len(S), len(C_), len(F), time.time() - t0))
    b = np.array([R[c, "前"]["roi"][i] for c, i in S]); z = np.array([R[c, "後"]["roi"][i] for c, i in S])
    if len(S):
        print("1 で選んだものの真ん中: 選ぶ3年 {:.0f}% → 確かめる2年 {:.0f}%".format(np.median(b), np.nanmedian(z)))
    for c, i in sorted(F, key=lambda t: -R[t[0], "全"]["roi"][t[1]]):
        print(line(R, c, i))

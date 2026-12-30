"""後押しの買い目を決めるオッズの線ぜんぶに、同時に余裕を持たせたら(中央 2022〜2026年。払戻は確定。馬連とワイドの2点。2026-12-30)
  KEIBA_CACHE=/path/to/cache.pkl BASE=/path/to/dir python tools/experiments/oshi2_yoyu.py [回数]
先に oshi2_preodds.py を回して BASE/preodds_base.pkl を作る(前の年までの式は、無ければ oshi2_margin.prior で作る。約1分半)。まね方・差の幅は oshi2_margin.py と同じ。
余裕 m = x は 20/m 倍以下・1番人気は 2m 倍より上・1番人気と2番人気の差が m 倍以上(2番人気の後押しも弱ければ問わない)・相手と次の人気の差が m 倍以上。
BASE/ev.pkl(レース -> {組: [2頭とも3着内の式の確率, ワイドの確定オッズ 低い方, 高い方]})があれば、ワイドの期待値でも分ける(無ければ `ev` で作る)。結果は README"""
import os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oshi2_margin as M
EV = os.path.join(M.BASE, "ev.pkl"); E = pickle.load(open(EV, "rb")) if os.path.exists(EV) else {}


def ev():
    import train_model as T, train_push as TP
    races = T.load_races(); rows = pickle.load(open(T.CACHE, "rb"))[1]; D = TP.build(rows, races, log=lambda *a: None); del rows
    TP.loyo(D, log=lambda *a: None); h, p = D["H"], D["P"]; u = h["u"].astype(int); pst = np.r_[0, np.cumsum(D["psz"])[:-1]]; out = {}
    for g, rid in enumerate(D["rid"]):
        wf = D["info"][rid].get("wide_final") or {}; e = out[rid] = {}
        for j in range(pst[g], pst[g] + D["psz"][g]):
            k = "-".join(map(str, sorted((int(u[p["ia"][j]]), int(u[p["ib"][j]])))))
            if wf.get(k):
                e[k] = (float(D["pp_loyo"][j]), float(wf[k][0]), float(wf[k][-1]))
    pickle.dump(out, open(EV, "wb"))


def picks(po):
    """見えているオッズ po で選んだ [レース, 年, 馬×100+相手, 20倍までの余裕, 2.0倍からの余裕, 1・2番人気の差, 相手と次の人気の差, ワイドの期待値(低い方), 馬連・ワイドの払戻]"""
    out = []
    for g in M.RC:
        a, n = M.ST[g], M.SZ[g]; o = po[a:a + n]; w = M.W[a:a + n]; q = M.Q[a:a + n]; us = M.U[a:a + n]; r = np.lexsort((us, o)); i1, i2 = r[0], r[1]
        if w[i1] > M.FC or o[i1] <= 2:
            continue
        for x in np.where((q >= M.QC[5]) & (o <= 20))[0]:
            if x == i1:
                continue
            z = [v for v in r[:4] if v != x]; m, m2 = z[1], z[2]; k = "-".join(map(str, sorted((int(us[x]), int(us[m]))))); pay = M.B["pay"][g]
            e = E.get(M.B["rid"][g], {}).get(k, (0, 0, 0)); s12 = 99 if w[i2] <= M.FC and x != i2 else o[i2] / o[i1]
            out.append((g, M.YR[g], int(us[x]) * 100 + int(us[m]), 20 / o[x], o[i1] / 2, s12, o[m2] / o[m], e[0] * e[1], (pay.get("馬連") or {}).get(k, 0), (pay.get("ワイド") or {}).get(k, 0)))
    return np.array(out, float)


def job(a):
    prior, T, s = a
    if prior and not getattr(M, "_prior", 0):
        M.setp(); M._prior = 1
    return picks(M.O if T is None else np.maximum(np.round(M.O * np.exp(M.draw(np.random.default_rng(s), T, np.log(M.O))), 1), 1.1))


def show(nm, Ps, rules, fin):
    print("■", nm); fk = set(map(tuple, fin[:, [0, 2]].astype(int))); rg = np.random.default_rng(0); N = len(M.SZ); base = None; t = lambda P: (P[:, 8] + P[:, 9]) / 2; mean = lambda f, Q: np.mean([f(P) for P in Q])
    for k, f in rules:
        Q = [P[f(P)] for P in Ps]; g = np.mean([np.bincount(P[:, 0].astype(int), t(P) - 100, N) for P in Q], 0); c = np.mean([np.bincount(P[:, 0].astype(int), minlength=N) for P in Q], 0); base = base or (g, c)
        u = np.where(base[1] > 0)[0]; d = lambda i: g[i].sum() / max(c[i].sum(), 1e-9) - base[0][i].sum() / base[1][i].sum(); D = [d(u[rg.integers(0, len(u), len(u))]) for _ in range(500)]
        x3 = mean(lambda P: (lambda v: (v.sum() - np.sort(v)[-3:].sum()) / len(v))(np.r_[P[:, 8], P[:, 9]]), Q)
        print(f"  {k:20s}{mean(len, Q):5.0f}頭 確定でも同じ{mean(lambda P: np.mean([tuple(v) in fk for v in P[:, [0, 2]].astype(int)]), Q):4.0%} 2点{mean(lambda P: t(P).mean(), Q):6.1f}% 差{d(u):+5.1f}({np.quantile(D, .05):+.0f}〜{np.quantile(D, .95):+.0f})"
              f" もうけ{g.sum() * 2:+7.0f} 大3除{x3:4.0f} | {' '.join('%4.0f' % np.mean([t(P)[P[:, 1] == y].mean() if (P[:, 1] == y).any() else np.nan for P in Q]) for y in range(2022, 2027))}")


al = lambda m: (lambda P: (P[:, 3] >= m) & (P[:, 4] > m) & (P[:, 5] >= m) & (P[:, 6] >= m))
R = [("今の決め方", lambda P: P[:, 3] > 0)] + [(f"余裕{(m - 1) * 100:.0f}%", al(m)) for m in (1.03, 1.05, 1.07, 1.1, 1.15, 1.2, 1.3)] + [("余裕5%で外れる分", lambda P: ~al(1.05)(P)), ("余裕10%で外れる分", lambda P: ~al(1.1)(P))]
R += [(f"ワイドの期待値{v}以上", lambda P, v=v: P[:, 7] >= v) for v in (.8, .9, 1., 1.1)] if E else []
if __name__ == "__main__":
    if sys.argv[1:2] == ["ev"]:
        ev(); sys.exit()
    t0 = time.time(); n = int(sys.argv[1]) if len(sys.argv) > 1 else 60; G = [("JRA公式のずれ", M.tab("20261226", "20261227")[0]), ("前の取り方のずれ", M.tab("20261129", "20261220")[0])]
    if not os.path.exists(os.path.join(M.BASE, "preodds_prior.pkl")):
        M.prior()
    for p, nm in ((0, "その年を除く式"), (1, "前の年までの式")):
        with Pool(3) as P:
            f = P.map(job, [(p, None, 0)])[0]; show(nm + "・確定オッズ", [f], R, f)
            for k, T in G:
                show(nm + "・" + k, P.map(job, [(p, T, s) for s in range(n)], chunksize=2), R, f)
    print(round(time.time() - t0), "秒")

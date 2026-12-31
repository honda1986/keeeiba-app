"""1着以内率〜8着以内率を8つとも予想して、互いに補正する(2026-12-31。利用者が見つけた記事の考え ①)。
2026-12-27 の scenario.py(pop8)は「8番人気まで」と読んで試したもの。正しくは「8着以内率まで」だったので、読み直して作った。
  python tools/experiments/top8.py prep DIR MODELDS          # 着順と評価値(MODELDS = train_model.build の (rows, 結果))。DIR に scenario.py prep の sc.npz・pay.pkl と r_base・r_odds を先に置く
  python tools/experiments/top8.py gb DIR MAT 1,2,3 [種]      # k着以内率を、k ごとに別の木のモデルで出す(オッズを使わない。その年を除いて作る。DIR/gb_k_年_種.npy)
  python tools/experiments/top8.py lin DIR 1,2,3             # k着以内の後押し(オッズの土台 + 評価値の重み。その年を除いて作る。DIR/lin_k.npy)
  python tools/experiments/top8.py join DIR MAT [種,種]       # レースごとの表にする(DIR/top8.npz)
  python tools/experiments/top8.py run DIR 形,形              # 1着・2着・3着の式に足して、半年ごとに、それより前だけで作って当てる
  python tools/experiments/top8.py eval DIR 形,形             # 当たり方と回収率(scenario.evaluate と、1頭ごとの3着内率)
  python tools/experiments/top8.py stack DIR MAT             # オッズを使わない3着内率(アプリの◎のもと)を、8つの率で補正する。3着以内だけ種1〜4が要る
  python tools/experiments/top8.py fw DIR MAT 3 1,2,3,4      # 半年ごとに、それより前だけで学んだ k着以内率(k=3 は種1〜4、ほかは種1)
  python tools/experiments/top8.py real DIR MODELDS          # それで、今のやり方と、8つの率で補正した形を比べる(モデルの買い目の回収率も)
  python tools/experiments/top8.py rate DIR                  # k着以内率そのものの当たり方
形: base = 今の「3連複の期待値」の式 / 木のモデル: g3 = 3着以内だけ・g123 = 1〜3着以内・g8 = 1〜8着以内 / 後押しの式: l123・l8 / 両方: a123・a8
決まり(先に決めた): 2024/1〜2025/6 の3連複の対数尤度で形を1つ選び、2025/7〜 で今よりはっきり良く(開催日ごとに引き直した95%の幅が0をまたがない)、回収率も下がらなければ採用。
「8着まで」の値打ちは、g8 と g123・l8 と l123・a8 と a123 の差で見る"""
import os, pickle, sys, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path[:0] = [ROOT, os.path.join(HERE, ".."), HERE]
import scenario as SC
import train_cand as TC
KS = range(1, 9)
FORMS = {"base": [], "g3": [2], "g123": [0, 1, 2], "g8": list(range(8)), "l123": [8, 9, 10], "l8": list(range(8, 16)), "a123": [0, 1, 2, 8, 9, 10], "a8": list(range(16))}


def prep(S, ds):
    import train_model as TM, train_push as TP
    t = time.time(); rows, _ = pickle.load(open(ds, "rb")); races = TM.load_races(); od = {rc["id"]: rc["result"]["order"] for _, rc in races}
    at = {k: {u: i + 1 for i, u in enumerate(o)} for k, o in od.items()}
    np.savez(S + "/rk.npz", rid=np.array([r["rid"] for r in rows]), u=np.array([r["u"] for r in rows]), pos=np.array([at.get(r["rid"], {}).get(r["u"], 99) for r in rows]), n=np.array([len(od.get(r["rid"], ())) for r in rows]), date=np.array([r["date"] for r in rows]))
    D = TP.build(rows, races); rid = np.repeat(np.array(D["rid"]), D["sizes"]); u = D["H"]["u"].astype(int)
    np.savez(S + "/lin.npz", Z=D["Z"].astype(np.float32), BW=D["BW"], rid=rid, u=u, year=np.repeat(D["year"], D["sizes"]), sizes=D["sizes"],
             pos=np.array([at[a].get(b, 99) for a, b in zip(rid, u)]), n=np.array([len(od[a]) for a in rid])); print("材料", D["Z"].shape, round(time.time() - t), "秒")


def gb_job(a):
    import lightgbm as lgb
    import time_model as M
    S, mat, k, y, seed = a; out = "{}/gb_{}_{}_{}.npy".format(S, k, y, seed)
    if os.path.exists(out):
        return out, 0
    t = time.time(); z = np.load(mat); names = [str(x) for x in z["names"]]; c = M.cols(names, "base"); X = z["X"][:, c]; nm = [names[i] for i in c]; r = np.load(S + "/rk.npz"); yr = np.array([d[:4] for d in r["date"]])
    assert len(X) == len(yr) and (z["date"] == r["date"]).all()
    te = yr == y; tr = ~te & (r["n"] > k); cat = [nm.index(x) for x in ("venue", "style") if x in nm]           # k頭以下のレースは、全部が k着以内になるので学ばない
    p = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": seed, "num_threads": 1}
    np.save(out, lgb.train(p, lgb.Dataset(X[tr], (r["pos"][tr] <= k).astype(int), categorical_feature=cat), 370).predict(X[te], num_threads=1)); return out, round(time.time() - t)


def gb(S, mat, ks, seed):
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        for o, s in ex.map(gb_job, [(S, mat, k, y, seed) for k in ks for y in ("2022", "2023", "2024", "2025", "2026")]):
            print(os.path.basename(o), s, "累計", round(time.time() - t), flush=True)


def fw_job(a):
    """半年ごとに、それより前だけで学ぶ(学び方は本番と同じ。k=3 は time_model.py wf の base と同じもの)"""
    import lightgbm as lgb
    import time_model as M
    S, mat, k, seed, x, y = a; out = "{}/fw_{}_{}_{}.npy".format(S, k, seed, x)
    if os.path.exists(out):
        return out, 0
    t = time.time(); z = np.load(mat); names = [str(v) for v in z["names"]]; c = M.cols(names, "base"); X = z["X"][:, c]; nm = [names[i] for i in c]; r = np.load(S + "/rk.npz"); d = r["date"]
    te = (d >= x) & (d < y); tr = (d < x) & ((r["n"] > k) | (k == 3)); cat = [nm.index(v) for v in ("venue", "style") if v in nm]
    p = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": seed, "num_threads": 1}
    np.save(out, lgb.train(p, lgb.Dataset(X[tr], (r["pos"][tr] <= k).astype(int), categorical_feature=cat), M.ITERS[seed]).predict(X[te], num_threads=1)); return out, round(time.time() - t)


def fw(S, mat, ks, seeds):
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        for o, s in ex.map(fw_job, [(S, mat, k, sd, x, y) for sd in seeds for x, y in zip(SC.HALF, SC.HALF[1:]) for k in ks]):
            print(os.path.basename(o), s, "累計", round(time.time() - t), flush=True)


def lin_job(a):
    import train_push as TP
    S, k = a; z = np.load(S + "/lin.npz"); Z = z["Z"].astype(float); n = z["n"]; bw = z["BW"]; B = np.column_stack([np.ones(len(n)), bw, (n - 14) / 4, (n - 14) / 4 * bw[:, 0]]); y = (z["pos"] <= k).astype(float); o = np.zeros(len(n))
    for yy in np.unique(z["year"]):
        tr = (z["year"] != yy) & (n > k); te = z["year"] == yy; o[te] = Z[te] @ TP.fit_pair(B[tr], Z[tr], y[tr])
    np.save("{}/lin_{}.npy".format(S, k), o); return k


def lin(S, ks):
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        print(list(ex.map(lin_job, [(S, k) for k in ks])), round(time.time() - t), "秒")


def join(S, mat, seeds):
    """W [レース, 馬, 16] 木のモデルの k着以内率(ロジット。レースの平均を引く)8つ + 後押しの式の k着以内 8つ(どちらも、ばらつきをそろえる)/ PG 木のモデルの確率そのもの / POS 着順 / NF 着順の付いた頭数"""
    D = SC.load(S); at = {r: g for g, r in enumerate(D["rid"])}; R = len(at); W = np.zeros((R, SC.N, 16)); PG = np.zeros((R, SC.N, 8)); POS = np.full((R, SC.N), 99); NF = np.zeros(R, int); r = np.load(S + "/rk.npz"); z = np.load(S + "/lin.npz"); yr = np.array([d[:4] for d in r["date"]])
    U = {(D["rid"][g], int(u)): (g, i) for g in range(R) for i, u in enumerate(D["U"][g]) if D["M"][g, i]}
    def put(A, k, rid, u, v):
        ix = [(j, U[a, int(b)]) for j, (a, b) in enumerate(zip(rid, u)) if (a, int(b)) in U]; j, gi = zip(*ix); gi = np.array(gi); A[(gi[:, 0], gi[:, 1]) + (() if k is None else (k,))] = v[list(j)]; return len(j)
    print("着順", put(POS, None, r["rid"], r["u"], r["pos"]), D["M"].sum()); nf = dict(zip(r["rid"], r["n"])); NF = np.array([nf[x] for x in D["rid"]])
    for k in KS:
        p = np.zeros(len(yr))
        for y in np.unique(yr):
            p[yr == y] = np.mean([np.load("{}/gb_{}_{}_{}.npy".format(S, k, y, s)) for s in seeds], axis=0)
        p = np.clip(p, 1e-4, 1 - 1e-4); put(PG, k - 1, r["rid"], r["u"], p); put(W, k - 1, r["rid"], r["u"], np.log(p / (1 - p))); put(W, k + 7, z["rid"], z["u"], np.load("{}/lin_{}.npy".format(S, k)))
    M = D["M"][:, :, None]; W = np.where(M, W - (W * M).sum(1, keepdims=True) / M.sum(1, keepdims=True), 0); W /= np.sqrt((W ** 2).sum((0, 1)) / M.sum()); np.savez(S + "/top8.npz", W=W, PG=PG, POS=POS, NF=NF)


def job(a):
    S, form, h = a; t = time.time(); D = SC.load(S); D["X"] = np.concatenate([D["X"], np.load(S + "/top8.npz")["W"][:, :, FORMS[form]]], axis=2); d = D["date"]; ok = (D["I"] >= 0).all(1)
    tr, te = SC.cut(D, (d < SC.HALF[h]) & ok), SC.cut(D, (d >= SC.HALF[h]) & (d < SC.HALF[h + 1])); m = SC.Mix(0, 1, D["X"].shape[2]).fit(tr); pickle.dump({"p": m.trio(te), "v": m.split(m.v)}, open("{}/r_{}_{}.pkl".format(S, form, h), "wb")); return form, h, round(time.time() - t)


def run(S, forms):
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        print(list(ex.map(job, [(S, f, h) for f in forms for h in range(len(SC.HALF) - 1)])), round(time.time() - t), "秒")


def marg(S, forms):
    """3連複の確率を1頭ごとの3着内率に足し戻して、当たり方(対数の損失)と、いちばん高い馬の成績"""
    D = SC.load(S); d = D["date"]; pay = pickle.load(open(S + "/pay.pkl", "rb")); L = {f: [] for f in forms}; days = []
    for h in range(len(SC.HALF) - 1):
        te = np.flatnonzero((d >= SC.HALF[h]) & (d < SC.HALF[h + 1])); P = {f: pickle.load(open("{}/r_{}_{}.pkl".format(S, f, h), "rb"))["p"] for f in forms}
        for i, g in enumerate(te):
            if (D["I"][g] < 0).any():
                continue
            n = D["M"][g].sum(); T = np.array(TC.trio_idx(n)).ravel(); y = np.zeros(n); y[D["I"][g]] = 1; days.append(d[g]); fk = pay[g].get("複勝") or {}
            for f in forms:
                q = np.clip(np.bincount(T, np.tile(P[f][i], 3), n), 1e-6, 1 - 1e-6); j = int(q.argmax()); L[f].append((-(y * np.log(q) + (1 - y) * np.log(1 - q)).sum(), y[j], fk.get(str(int(D["U"][g, j])), 0), n))
    days = np.array(days); rng = np.random.default_rng(0)
    for nm, a, b in (("選ぶ期間", "20240101", "20250701"), ("答え合わせ", "20250701", "20270101")):
        k = (days >= a) & (days < b); u, ix = np.unique(days[k], return_inverse=True); bi = rng.integers(0, len(u), (2000, len(u))); B = np.array(L["base"])[k]; c = np.bincount(ix, B[:, 3]); print("■", nm, k.sum(), "レース 1頭ごとの3着内率")
        for f in forms:
            A = np.array(L[f])[k]; s = np.bincount(ix, A[:, 0] - B[:, 0], len(u)); q = np.quantile(s[bi].sum(1) / c[bi].sum(1), (.025, .975)); print("  {:<5} 損失 {:.5f} 今との差 {:+.5f}({:+.5f}〜{:+.5f}) いちばん高い馬の3着内 {:.1%}".format(f, A[:, 0].sum() / A[:, 3].sum(), s.sum() / c.sum(), *q, A[:, 1].mean()))


def stack(S, mat):
    """オッズを使わない3着内率(アプリの◎のもと)を、k着以内率8つで補正すると良くなるか。補正の重みは、半年ごとに、それより前だけで合わせる(3着内かどうかのロジスティック回帰 → レースの合計を3に)。
    s4 = 3着以内を種4本で平均(今のアプリと同じ作り方。比べる相手)/ s1 = 種1本 / c123・c8 = 種1本ずつの k着以内率を合わせる / s4+8 = s4 に残りの7つを足す"""
    import train_model as TM
    r = np.load(S + "/rk.npz"); d, pos, n, rid = r["date"], r["pos"], r["n"], r["rid"]; yr = np.array([x[:4] for x in d]); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); Y = (pos <= 3).astype(float)
    def get(k, s):
        o = np.zeros(len(yr))
        for y in np.unique(yr):
            o[yr == y] = np.load("{}/gb_{}_{}_{}.npy".format(S, k, y, s))
        return o
    P = {k: get(k, 1) for k in KS}; s4 = np.mean([get(3, s) for s in (1, 2, 3, 4)], axis=0); u, gi = np.unique(rid, return_inverse=True); c = np.bincount(gi); cen = lambda x: x - (np.bincount(gi, x) / c)[gi]
    Xs = {"s4": [s4], "s1": [P[3]], "c123": [P[k] for k in (1, 2, 3)], "c8": [P[k] for k in KS], "s4+12": [s4, P[1], P[2]], "s4+8": [s4] + [P[k] for k in KS if k != 3]}; sz = (n - 14) / 4; Q = {}
    for f, xs in Xs.items():
        X = np.column_stack([np.ones(len(d)), sz] + [cen(lg(x)) for x in xs]); q = np.zeros(len(d))
        for a, b in zip(SC.HALF, SC.HALF[1:]):
            tr, te = (d < a) & (n > 4), (d >= a) & (d < b); w = np.zeros(X.shape[1])
            for _ in range(15):
                p = 1 / (1 + np.exp(-X[tr] @ w)); w += np.linalg.solve((X[tr] * (p * (1 - p))[:, None]).T @ X[tr] + np.eye(len(w)), X[tr].T @ (Y[tr] - p) - w)
            q[te] = 1 / (1 + np.exp(-X[te] @ w))
        t = np.bincount(gi, q); q = np.where(t[gi] > 0, np.minimum(.99, q * np.minimum(3, c[gi]) / np.maximum(t[gi], 1e-9)), 0); Q[f] = np.clip(q, 1e-4, .9999)
        print(f, "最後の半年の重み", w[2:].round(2))
    rng = np.random.default_rng(0); L = {f: -(Y * np.log(q) + (1 - Y) * np.log(1 - q)) for f, q in Q.items()}
    for nm, a, b in (("選ぶ期間", "20240101", "20250701"), ("答え合わせ", "20250701", "20270101")):
        k = np.flatnonzero((d >= a) & (d < b) & (n >= 3)); ud, ix = np.unique(d[k], return_inverse=True); bi = rng.integers(0, len(ud), (2000, len(ud))); m = np.bincount(ix); g = gi[k]; print("■ {} {}レース オッズを使わない3着内率".format(nm, len(np.unique(g))))
        for f in Q:
            s = np.bincount(ix, L[f][k] - L["s4"][k], len(ud)); q = np.quantile(s[bi].sum(1) / m[bi].sum(1), (.025, .975)); o = k[np.lexsort((-Q[f][k], g))]; top = o[np.r_[True, gi[o][1:] != gi[o][:-1]]]
            print("  {:<5} 損失 {:.5f} 今との差 {:+.5f}({:+.5f}〜{:+.5f}) AUC {:.4f} ◎の勝率 {:.1%} 3着内 {:.1%}".format(f, L[f][k].mean(), s.sum() / m.sum(), *q, TM.auc(Y[k].astype(int), Q[f][k]), (pos[top] == 1).mean(), Y[top].mean()))


def cen8(P, gi, c):
    """確率のロジットから、レースの平均を引く"""
    x = np.clip(P, 1e-4, 1 - 1e-4); x = np.log(x / (1 - x)); return x - (np.bincount(gi, x) / c)[gi]


def to3(z, gi, c):
    """レースごとに、合計が3(頭数が3より少なければ頭数)になる切片を探して足す -> 確率"""
    lo, hi = np.full(len(c), -25.), np.full(len(c), 25.); want = np.minimum(3, c) - 1e-6
    for _ in range(45):
        m = (lo + hi) / 2; k = np.bincount(gi, 1 / (1 + np.exp(-z - m[gi]))) < want; lo, hi = np.where(k, m, lo), np.where(k, hi, m)
    return 1 / (1 + np.exp(-z - ((lo + hi) / 2)[gi])), ((lo + hi) / 2)[gi]


def fit3(X, y, gi, l2=1.):
    """合計を3にする切片を付けたまま、重みを合わせる(切片を決める → 重みを1歩直す、をくり返す)"""
    _, gi = np.unique(gi, return_inverse=True); c = np.bincount(gi); w = np.zeros(X.shape[1]); w[0] = 1.
    for _ in range(40):
        p, _a = to3(X @ w, gi, c); v = p * (1 - p); vs = np.maximum(np.bincount(gi, v), 1e-9); Z = X - np.column_stack([(np.bincount(gi, v * X[:, j]) / vs)[gi] for j in range(X.shape[1])]); st = np.linalg.solve((Z * v[:, None]).T @ Z + l2 * np.eye(len(w)), X.T @ (y - p) - l2 * (w - np.eye(len(w))[0])); w += st
        if np.abs(st).max() < 1e-6:
            break
    return w


def real(S, ds):
    """前だけで学んだモデル(fw)で、今のやり方(3着以内を種4本で平均)と、8つの率で補正した形を比べる。モデルの買い目の回収率も。
    fix = 補正の重みを、選ぶ期間より前のレース(〜2023年の、その年を除いた確率)だけで1回決めて、ずっと同じに使う形 / upd = 半年ごとに、それより前だけで決め直す形
    s8 = 3着以内を種8本で平均(本数を増やしただけの形。その年を除いたモデルの確率で比べる)"""
    import train_model as TM
    r = np.load(S + "/rk.npz"); d, pos, n, rid = r["date"], r["pos"], r["n"], r["rid"]; yr = np.array([x[:4] for x in d]); Y = (pos <= 3).astype(float); u, gi = np.unique(rid, return_inverse=True); c = np.bincount(gi)
    def ly(k, s):
        o = np.zeros(len(d))
        for y in np.unique(yr):
            o[yr == y] = np.load("{}/gb_{}_{}_{}.npy".format(S, k, y, s))
        return o
    def fw_(k, s):
        o = np.full(len(d), .2)
        for a, b in zip(SC.HALF, SC.HALF[1:]):
            o[(d >= a) & (d < b)] = np.load("{}/fw_{}_{}_{}.npy".format(S, k, s, a))
        return o
    tot = lambda q: np.clip(np.minimum(.99, q * (np.minimum(3, c) / np.bincount(gi, q))[gi]), 1e-4, .9999); ex = [k for k in KS if k != 3]; te = d >= SC.HALF[0]
    L4, F4 = np.mean([ly(3, s) for s in (1, 2, 3, 4)], axis=0), np.mean([fw_(3, s) for s in (1, 2, 3, 4)], axis=0); XL = np.column_stack([cen8(v, gi, c) for v in [L4] + [ly(k, 1) for k in ex]]); XF = np.column_stack([cen8(v, gi, c) for v in [F4] + [fw_(k, 1) for k in ex]])
    Q = {"今": tot(F4)}; t0 = (d < SC.HALF[0]) & (n > 4); w0 = fit3(XL[t0], Y[t0], gi[t0]); print("fix の重み(3着・1・2・4〜8着)", w0.round(3)); Q["fix"] = np.clip(to3(XF @ w0, gi, c)[0], 1e-4, .9999); q, q3 = np.full(len(d), .2), np.full(len(d), .2)
    Q["今+直し"] = np.clip(to3(XF[:, :1] @ fit3(XL[t0][:, :1], Y[t0], gi[t0]), gi, c)[0], 1e-4, .9999)
    for a, b in zip(SC.HALF, SC.HALF[1:]):
        t, e = (d < a) & (n > 4), (d >= a) & (d < b); w = fit3(XL[t], Y[t], gi[t]); q[e] = (XF[e] @ w); w3 = fit3(XL[t][:, :3], Y[t], gi[t]); q3[e] = XF[e][:, :3] @ w3
    print("最後の半年の重み", w.round(3), "3着以内まで", w3.round(3)); Q["upd"] = np.clip(to3(q, gi, c)[0], 1e-4, .9999); Q["upd(1〜3着)"] = np.clip(to3(q3, gi, c)[0], 1e-4, .9999)
    A, B = np.column_stack([cen8(ly(k, 1), gi, c) for k in [3] + ex]), np.column_stack([cen8(fw_(k, 1), gi, c) for k in [3] + ex]); q1 = np.full(len(d), .2)
    for a, b in zip(SC.HALF, SC.HALF[1:]):
        t, e = (d < a) & (n > 4), (d >= a) & (d < b); q1[e] = B[e] @ fit3(A[t], Y[t], gi[t])
    Q["種1本ずつ"] = np.clip(to3(q1, gi, c)[0], 1e-4, .9999); al = n > 4; print("全部のレースで決めた重み(3着・1・2・4〜8着): 3着だけ種4本", fit3(XL[al], Y[al], gi[al]).round(3), "全部1本", fit3(A[al], Y[al], gi[al]).round(3))
    if os.path.exists(S + "/gb_3_2026_8.npy"):
        L8 = np.mean([ly(3, s) for s in range(1, 9)], axis=0); Q["(年を除く)今"], Q["(年を除く)s8"], Q["(年を除く)fix"] = tot(L4), tot(L8), np.clip(to3(XL @ w0, gi, c)[0], 1e-4, .9999)
    np.savez(S + "/real.npz", **{"q{}".format(i): v for i, v in enumerate(Q.values())}); rows, res = pickle.load(open(ds, "rb")); sel = TM.fixed_selects()["jra"]; rng = np.random.default_rng(0); LS = {f: -(Y * np.log(v) + (1 - Y) * np.log(1 - v)) for f, v in Q.items()}
    for nm, a, b in (("選ぶ期間", "20240101", "20250701"), ("答え合わせ", "20250701", "20270101"), ("通し", "20240101", "20270101")):
        k = np.flatnonzero((d >= a) & (d < b)); ud, ix = np.unique(d[k], return_inverse=True); bi = rng.integers(0, len(ud), (2000, len(ud))); m = np.bincount(ix); g = gi[k]; rs = [rows[i] for i in k]; print("■ {} {}レース".format(nm, len(np.unique(g))))
        for f, v in Q.items():
            bs = LS["(年を除く)今" if f[0] == "(" else "今"]; s = np.bincount(ix, (LS[f] - bs)[k], len(ud)); z = np.quantile(s[bi].sum(1) / m[bi].sum(1), (.025, .975)); o = k[np.lexsort((-v[k], g))]; st = np.flatnonzero(np.r_[True, gi[o][1:] != gi[o][:-1]]); top = o[st]
            pw = {(x["rid"], x["u"]): v[i] for x, i in zip(rs, k)}; e = TM.evaluate(rs, None, res, TM.pick_sel(sel, pw), "", "trio"); w = TM.evaluate(rs, None, res, TM.pick_model(0, -1, pw), "", "wide"); pay = lambda t: np.mean([((res[rows[i]["rid"]]["result"].get("payout") or {}).get(t) or {}).get(str(rows[i]["u"]), 0) for i in top])
            print("  {:<8} 損失 {:.5f} 差 {:+.5f}({:+.5f}〜{:+.5f}) AUC {:.4f} | ◎ 勝率 {:.1%} 3着内 {:.1%} 単回 {:.1f}% 複回 {:.1f}% | ◎○ワイド 的中 {:.1%} 回収 {:.1%} | 買い目 {}R 的中 {:.1%} 回収 {:.1%}".format(
                f, LS[f][k].mean(), s.sum() / m.sum(), *z, TM.auc(Y[k].astype(int), v[k]), (pos[top] == 1).mean(), Y[top].mean(), pay("単勝"), pay("複勝"), w["hit"], w["roi"], e["races"], e["hit"], e["roi"]))


def rate(S):
    """k着以内率そのものの当たり方(木のモデル。オッズなし)"""
    import train_model as TM
    D = SC.load(S); z = np.load(S + "/top8.npz"); M = D["M"]; print("k着以内 | 実際 | 見込み | 並べる力(AUC) | 見込みの上1割・下1割の実際")
    for k in KS:
        m = M & (z["NF"] > k)[:, None]; p, y = z["PG"][:, :, k - 1][m], z["POS"][m] <= k; o = np.quantile(p, (.1, .9)); print("  {} | {:.1%} | {:.1%} | {:.3f} | {:.1%} {:.1%}".format(k, y.mean(), p.mean(), TM.auc(y.astype(int), p), y[p >= o[1]].mean(), y[p <= o[0]].mean()))


if __name__ == "__main__":
    a = sys.argv[1:]; ints = lambda s: [int(x) for x in s.split(",")]
    if a[0] == "prep":
        prep(a[1], a[2])
    elif a[0] == "gb":
        gb(a[1], a[2], ints(a[3]), int(a[4]) if len(a) > 4 else 1)
    elif a[0] == "fw":
        fw(a[1], a[2], ints(a[3]), ints(a[4]))
    elif a[0] == "lin":
        lin(a[1], ints(a[2]))
    elif a[0] == "join":
        join(a[1], a[2], ints(a[3]) if len(a) > 3 else [1])
    elif a[0] == "run":
        run(a[1], a[2].split(","))
    elif a[0] == "real":
        real(a[1], a[2])
    elif a[0] == "stack":
        stack(a[1], a[2])
    elif a[0] == "rate":
        rate(a[1])
    else:
        SC.evaluate(a[1], a[2].split(",")); marg(a[1], a[2].split(","))

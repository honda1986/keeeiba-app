"""k着以内率8つでの補正を、本番と同じ月ごとの学び直しで確かめる(2026-12-31。top8.py の続き)。
その月より前のレースだけで学んだモデルで、2024/1〜2026/12 の全部のレースの3着内率を出し、今のやり方(3着以内を種4本で平均)と比べる。
  python tools/experiments/top8_month.py wf DIR              # 36か月 × 11本を学ぶ(4つ並べて約90分。できた分は飛ばす)。DIR に cur.npz(特徴量の表)と top8.py prep の rk.npz
  python tools/experiments/top8_month.py cmp DIR MODELDS     # 誤差・◎の3着内率・モデルの買い目の回収率を比べる
決まり(top8.py と同じ): 誤差がはっきり小さく、買い目の回収率も下がらなければ入れる"""
import json, math, os, pickle, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path[:0] = [ROOT, os.path.join(HERE, "..")]
KS = (1, 2, 4, 5, 6, 7, 8)
W = (0.298, 0.166, 0.166, 0.127, 0.101, 0.099, 0.079, 0.013)      # 3着以内・1・2・4〜8着以内の重み(top8.py real で5年分から)
MS = [f"{y}{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13)]
G = {}


def init(S):
    z = np.load(S + "/cur.npz"); r = np.load(S + "/rk.npz"); assert (z["rid"] == r["rid"]).all() and (z["u"] == r["u"]).all()
    it = json.load(open(os.path.join(ROOT, "keiba_model_meta.json"), encoding="utf-8"))["iterations_by_seed"]
    G.update(X=z["X"].astype(float), d=z["date"], mm=np.array([str(x)[:6] for x in z["date"]]), pos=r["pos"], n=r["n"], y=z["y"], nm=[str(x) for x in z["names"]], it={int(k): int(v / 1.15) for k, v in it.items()})


def job(a):
    import lightgbm as lgb
    S, m, k, s = a; out = f"{S}/wf/{m}_{k}_{s}.npy"
    if not os.path.exists(out):
        tr = (G["d"] < m + "01") & ((G["n"] > k) | (k == 3)); y = G["y"] if k == 3 else (G["pos"] <= k).astype(int); cat = [G["nm"].index(x) for x in ("venue", "style")]
        p = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": s, "num_threads": 1}
        np.save(out, lgb.train(p, lgb.Dataset(G["X"][tr], y[tr], categorical_feature=cat), G["it"][s]).predict(G["X"][G["mm"] == m], num_threads=1))
    return a


def wf(S):
    os.makedirs(S + "/wf", exist_ok=True); t = time.time(); jobs = [(S, m, k, s) for m in reversed(MS) for k, s in [(3, 1), (3, 2), (3, 3), (3, 4)] + [(k, 1) for k in KS]]
    with ProcessPoolExecutor(4, initializer=init, initargs=(S,)) as ex:
        for i, a in enumerate(ex.map(job, jobs)):
            if i % 11 == 10: print(a[1], i + 1, "/", len(jobs), round(time.time() - t), "秒", flush=True)


def topk(ps):
    """1レース分。それぞれのロジットからレースの平均を引き、重みで足す。合計が3になる切片を探す"""
    if len(ps[0]) <= 3: return [0.99] * len(ps[0])
    P = np.clip(np.array(ps, float), 1e-4, 1 - 1e-4); x = np.log(P / (1 - P)); z = np.array(W) @ (x - x.mean(1, keepdims=True)); lo, hi = -25., 25.
    for _ in range(45):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if (1 / (1 + np.exp(-z - m))).sum() < 3 else (lo, m)
    return np.minimum(0.99, 1 / (1 + np.exp(-z - lo)))


def tables(S):
    """(今のやり方, 8つで補正)。{rid: {馬番: 3着内率}}(4けた。アプリと同じ)"""
    z = np.load(S + "/cur.npz"); rid, u, mm = z["rid"], z["u"], np.array([str(x)[:6] for x in z["date"]]); A, B = {}, {}
    for m in MS:
        ix = np.where(mm == m)[0]; L = lambda k, s: np.load(f"{S}/wf/{m}_{k}_{s}.npy"); P = np.array([np.mean([L(3, s) for s in (1, 2, 3, 4)], axis=0)] + [L(k, 1) for k in KS]); by = {}
        for i, j in enumerate(ix): by.setdefault(str(rid[j]), []).append(i)
        for r, q in by.items():
            p = P[:, q]; us = [int(u[ix[i]]) for i in q]; c = min(3, len(q)) / p[0].sum()
            A[r] = {h: round(float(min(0.99, v * c)), 4) for h, v in zip(us, p[0])}; B[r] = {h: round(float(v), 4) for h, v in zip(us, topk(p))}
    return A, B


def boot(M, f, B=5000):
    """開催日ごとに引き直した95%の幅"""
    k = np.random.default_rng(1).integers(0, len(M), (B, len(M))); return (f(M.sum(0)),) + tuple(np.percentile([f(x) for x in M[k].sum(1)], [2.5, 97.5]))


def cmp(S, ds):
    import train_model as T
    A, B = tables(S); z = np.load(S + "/cur.npz"); Y = {(str(a), int(b)): int(c) for a, b, c in zip(z["rid"], z["u"], z["y"])}; D = {str(a): str(b) for a, b in zip(z["rid"], z["date"])}
    rows, res = pickle.load(open(ds, "rb")); rows = T.of_center(rows, "jra"); sel = T.fixed_selects()["jra"]

    def bets(w):
        pr = {(r, h): v for r, q in w.items() for h, v in q.items()}; o = {}
        for r, q in T.group([x for x in rows if (x["rid"], x["u"]) in pr]).items():
            e = T.evaluate(q, None, res, T.pick_sel(sel, pr), "", T.center_bet("jra"))
            if e["races"]: o[r] = (e["stake"], e["ret"])
        return o

    def loss(w, r):
        p = np.clip(np.array(list(w[r].values())), 1e-4, 1 - 1e-4); t = np.array([Y[r, h] for h in w[r]]); return -(t * np.log(p) + (1 - t) * np.log(1 - p)).sum()
    BA, BB = bets(A), bets(B); roi = lambda x: 100 * sum(v[1] for v in x) / max(1, sum(v[0] for v in x))
    for lab, a, b in [("2024", "2024", "2025"), ("2025", "2025", "2026"), ("2026", "2026", "2027"), ("選ぶ期間 2024/1〜2025/6", "2024", "202507"), ("答え合わせ 2025/7〜", "202507", "2027"), ("全部", "2024", "2027")]:
        R = [r for r in A if a <= D[r] < b]; ix = {x: i for i, x in enumerate(sorted({D[r] for r in R}))}; M = np.zeros((len(ix), 8))
        for r in R:
            t = [Y[r, max(w[r], key=w[r].get)] for w in (A, B)]; M[ix[D[r]]] += [loss(B, r) - loss(A, r), len(A[r]), t[1] - t[0], 1, *BA.get(r, (0, 0)), *BB.get(r, (0, 0))]
        x, y = {r: v for r, v in BA.items() if a <= D[r] < b}, {r: v for r, v in BB.items() if a <= D[r] < b}
        print(f"{lab} {len(R)}R  誤差の差 %+.5f(%+.5f〜%+.5f)" % boot(M, lambda q: q[0] / q[1]), " 確率1位の3着内率の差 %+.2f(%+.2f〜%+.2f)" % boot(M, lambda q: 100 * q[2] / q[3]))
        print(f"   モデルの買い目 今 {len(x)}R {roi(x.values()):.1f}% → 8つ {len(y)}R {roi(y.values()):.1f}%", " 差 %+.1f(%+.1f〜%+.1f)" % boot(M, lambda q: 100 * (q[7] / max(1, q[6]) - q[5] / max(1, q[4]))))
        off, new = [v for r, v in x.items() if r not in y], [v for r, v in y.items() if r not in x]; print(f"   買い目から消えたレース {len(off)}R {roi(off):.1f}% / 新しく入ったレース {len(new)}R {roi(new):.1f}%", flush=True)


if __name__ == "__main__":
    {"wf": wf, "cmp": cmp}[sys.argv[1]](*sys.argv[2:])

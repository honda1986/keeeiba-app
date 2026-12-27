"""確率モデルの古いタイム指数(keiba_speed.py の spd_*)を、「タイムの数値」(keiba_time.py)に入れ替えると良くなるか(2026-12-27)。
  python tools/experiments/time_model.py fig DIR      # 新しい数値を、開催日ごとにその日の時点の走りだけで作る(DIR/newfig.pkl。約2分)
  python tools/experiments/time_model.py wf DIR FROM TO [種,種] [形,形]   # 半年ごとに、それより前だけで学んだモデルの確率(DIR/wf_形_種_期間.npy)
  python tools/experiments/time_model.py eval DIR FROM TO                 # 比べる
  python tools/experiments/time_model.py push DIR 形                      # 後押し・狙い目の式を、その形の材料で作る(その年を除いて作り、その年で確かめる。保存はしない)
  python tools/experiments/time_model.py pusheval DIR                     # 後押しの式の当たり方を比べる
  DIR/ds.pkl … (train_model.build の rows, {rid: 結果}) を先に置く
形: base = 今のまま / swap = spd_* を外して新しい数値 / both = 両方 / none = どちらも無し(参考)
    dup = 今の指数をもう1組そのまま足す(参考。both の良さが、タイムの材料の数が増えただけのせいでないかを見る)
決まり(先に決めた): 形は 2024/1〜2025/6 の当たり方(対数の損失)で1つ選ぶ。2025/7〜2026/12 で、選んだ形の損失が今よりはっきり小さく
(開催日ごとに引き直した95%の幅が0をまたがない)、モデルの買い目・後押しの買い目の回収率も下がらなければ採用
結果: 両方の形が −0.00040(−0.00082〜+0.00001)で、わずかに届かず、入れなかった。README「「タイムの数値」を予想の材料に入れてみた」"""
import glob, json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [ROOT, os.path.join(HERE, "..")]
import keiba as K, keiba_model as M, keiba_time as KT
import train_model as TM
FORMS = ("base", "swap", "both", "none", "dup")
ITERS = {1: 616, 2: 887, 3: 422, 4: 578}                     # keiba_model_meta.json の種ごとの学習の回数(÷1.15)
RAW = ("nt_total", "nt_best", "nt_last", "nt_mean3", "nt_best_surf", "nt_best_dist")
RELN = ("nt_total", "nt_best", "nt_last", "nt_mean3", "nt_best_surf")
RS = None


def fig_day(d):
    fg = KT.figures(RS, d)
    if not fg:
        return d, {}
    out = {}
    for rid, rc in K.load_day(d)["races"].items():
        if rc.get("center") == "jra" and rc.get("surface") in ("芝", "ダ"):
            for h in rc.get("horses") or []:
                xs = []
                for r in (h.get("past") or [])[:5]:
                    i = RS.ix.get(KT.run_key(r)) if KT.usable(r) else None
                    j = fg["at"][i] if i is not None else -1
                    if j >= 0:
                        xs.append((float(fg["p"][j][0]), r["surface"], r["dist"]))
                out[(rid, h["umaban"])] = xs
    return d, out


def make_fig(S):
    global RS
    t = time.time(); RS = KT.load(K.OUT, "20261227", 9); F, ng = {}, []
    days = sorted(os.path.basename(f)[:8] for f in glob.glob(K.OUT + "/past/*.gz"))
    with ProcessPoolExecutor(4) as ex:
        for d, o in ex.map(fig_day, days, chunksize=4):
            F.update(o)
            if not o:
                ng.append(d)
    pickle.dump(F, open(S + "/newfig.pkl", "wb"), 4); print("馬", len(F), "作れない日", ng, round(time.time() - t))


def add_new(rows, F, surf, dist):
    """新しい数値の材料(spd_* と同じ取り方 + まとめの数値)。レースの中の比べも同じ形で足す"""
    by = {}
    for r in rows:
        f = {k: None for k in RAW}
        xs = F.get((r["rid"], r["u"])) or []
        s, m = surf.get(r["rid"]), dist.get(r["rid"]) or 0
        if xs:
            v = [x[0] for x in xs]; same = [x[0] for x in xs if x[1] == s]; near = [x[0] for x in xs if x[1] == s and abs(x[2] - m) <= 200]
            f.update(nt_best=max(v), nt_last=v[0], nt_mean3=sum(v[:3]) / len(v[:3]), nt_best_surf=max(same) if same else None, nt_best_dist=max(near) if near else None,
                     nt_total=KT.total(same) - 10 * KT.KIN * ((r["f"].get("kinryo") or 55) - 55) if same else None)
        r["nf"] = f; by.setdefault(r["rid"], []).append(f)
    for fs in by.values():
        for k in RELN:
            vals = [f[k] for f in fs if f[k] is not None]
            if not vals:
                continue
            hi, lo, mean, srt = max(vals), min(vals), sum(vals) / len(vals), sorted(vals, reverse=True)
            for f in fs:
                v = f[k]
                if v is not None:
                    f[k + "_dhi"], f[k + "_dlo"], f[k + "_dmean"], f[k + "_rank"] = v - hi, v - lo, v - mean, srt.index(v) + 1


def matrix(S):
    if os.path.exists(S + "/mat.npz"):
        return
    rows, res = pickle.load(open(S + "/ds.pkl", "rb")); F = pickle.load(open(S + "/newfig.pkl", "rb"))
    add_new(rows, F, {k: v["surface"] for k, v in res.items()}, {k: v["dist"] for k, v in res.items()})
    old = sorted({k for r in rows for k in r["f"]}); new = sorted({k for r in rows for k in r["nf"]})
    X = np.array([[M._num(r["f"].get(k)) for k in old] + [M._num(r["nf"].get(k)) for k in new] for r in rows], dtype=np.float32)
    np.savez(S + "/mat.npz", X=X, y=np.array([r["y"] for r in rows]), date=np.array([r["date"] for r in rows]), names=np.array(old + new))
    print("材料", X.shape)


def cols(names, form):
    if form == "dup":
        return cols(names, "base") + [i for i, n in enumerate(names) if n.startswith("spd_")]
    return [i for i, n in enumerate(names) if not (n.startswith("nt_") and form in ("base", "none") or n.startswith("spd_") and form in ("swap", "none"))]


def halves(a, b):
    xs = [(y, h) for y in range(2024, 2027) for h in ("01", "07")]
    return [(str(y) + h + "01", str(y) + "0701" if h == "01" else str(y + 1) + "0101") for y, h in xs if a <= str(y) + h + "01" < b]


def fit(job):
    import lightgbm as lgb
    S, form, seed, a, b = job; out = "{}/wf_{}_{}_{}.npy".format(S, form, seed, a)
    if os.path.exists(out):
        return out, 0
    t = time.time(); z = np.load(S + "/mat.npz"); names = list(z["names"]); c = cols(names, form); d = z["date"]; X = z["X"][:, c]; nm = [names[i] for i in c]
    tr, te = d < a, (d >= a) & (d < b)
    cat = [nm.index(k) for k in ("venue", "style") if k in nm]
    params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.7, "bagging_fraction": 0.8,
              "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": seed, "num_threads": 1}
    np.save(out, lgb.train(params, lgb.Dataset(X[tr], z["y"][tr], categorical_feature=cat), ITERS[seed]).predict(X[te], num_threads=1))
    return out, round(time.time() - t)


def wf(S, a, b, seeds, forms):
    matrix(S); t = time.time()
    jobs = [(S, f, s, x, y) for s in seeds for x, y in halves(a, b) for f in forms]
    with ProcessPoolExecutor(4) as ex:
        for o, sec in ex.map(fit, jobs):
            print(os.path.basename(o), sec, "累計", round(time.time() - t), flush=True)


def probs(S, form, a, b, d):
    """種の平均 -> 使えた種の数と確率"""
    ps = []
    for s in ITERS:
        fs = ["{}/wf_{}_{}_{}.npy".format(S, form, s, x) for x, _ in halves(a, b)]
        if all(map(os.path.exists, fs)):
            ps.append(np.concatenate([np.load(f) for f in fs]))
    return len(ps), np.mean(ps, axis=0) if ps else None


def evaluate(S, a, b):
    rows, res = pickle.load(open(S + "/ds.pkl", "rb")); a0, b0 = halves(a, b)[0][0], halves(a, b)[-1][1]
    rows = [r for r in rows if a0 <= r["date"] < b0]; y = np.array([r["y"] for r in rows]); d = np.array([r["date"] for r in rows]); days = np.unique(d, return_inverse=True)
    g = {}
    for i, r in enumerate(rows):
        g.setdefault(r["rid"], []).append(i)
    sel = TM.fixed_selects()["jra"]; rng = np.random.default_rng(0); L0 = None
    print("{}〜{} {}レース".format(a0, b0, len(g)))
    for form in FORMS:
        n, p = probs(S, form, a, b, d)
        if p is None:
            continue
        q = p.copy()
        for ix in g.values():
            q[ix] = np.minimum(.99, p[ix] * min(3, len(ix)) / p[ix].sum())
        q = np.clip(q, 1e-4, .9999); loss = -(y * np.log(q) + (1 - y) * np.log(1 - q)); pw = {(r["rid"], r["u"]): v for r, v in zip(rows, q)}
        top = [max(ix, key=lambda i: q[i]) for ix in g.values()]; win = [res[rows[i]["rid"]]["result"]["order"][0] == rows[i]["u"] for i in top]
        pay = lambda k, i: ((res[rows[i]["rid"]]["result"].get("payout") or {}).get(k) or {}).get(str(rows[i]["u"]), 0)
        m = TM.evaluate(rows, None, res, TM.pick_sel(sel, pw), "", "trio"); w = TM.evaluate(rows, None, res, TM.pick_model(0, -1, pw), "", "wide")
        ci = ""
        if L0 is None:
            L0 = loss
        else:
            s = np.bincount(days[1], loss - L0); c = np.bincount(days[1]); bs = [s[k].sum() / c[k].sum() for k in rng.integers(0, len(s), (2000, len(s)))]
            ci = " 今との差 {:+.5f}({:+.5f}〜{:+.5f})".format((loss - L0).mean(), *np.quantile(bs, (.025, .975)))
        print("{:<5}種{} 損失{:.5f} AUC{:.4f}{} | ◎ 勝率{:.1%} 3着内{:.1%} 単回{:.1f}% 複回{:.1f}% | ◎○ワイド {}R 的中{:.1%} 回収{:.1%} | 買い目 {}R 的中{:.1%} 回収{:.1%}".format(
            form, n, loss.mean(), TM.auc(y, q), ci, np.mean(win), y[top].mean(), np.mean([pay("単勝", i) for i in top]), np.mean([pay("複勝", i) for i in top]),
            w["races"], w["hit"], w["roi"], m["races"], m["hit"], m["roi"]))


def push(S, form):
    """本番の train_push / train_nerai を、材料だけ替えて回す。書き出す先は全部 DIR の中"""
    import types
    import train_push as TP
    import train_nerai as TN
    rows, res = pickle.load(open(S + "/ds.pkl", "rb")); F = pickle.load(open(S + "/newfig.pkl", "rb")); races = TM.load_races()
    add_new(rows, F, {k: v["surface"] for k, v in res.items()}, {k: v["dist"] for k, v in res.items()})
    for r in rows:
        if form in ("swap", "none"):
            r["f"] = {k: v for k, v in r["f"].items() if not k.startswith("spd_")}
        if form in ("swap", "both"):
            r["f"].update(r["nf"])
        del r["nf"]
    D = TP.build(rows, races); w, q, _, _ = TP.loyo(D, log=lambda *a: None); print("■ 後押し", form, flush=True); TP.stats(D, w, q)
    st = np.concatenate([[0], np.cumsum(D["sizes"])[:-1]]); X = np.column_stack([D["BW"], w]); b = TP.fit_win(X, X[:, :0], D["H"]["win"], D["sizes"], full=True)
    p = D["P"]; y = p["y"]; pp = np.clip(D["pp_loyo"], 1e-6, 1 - 1e-6)
    np.savez(S + "/push_" + form, date=np.array(D["date"]), win=TN.logp(X @ b, st, D["sizes"])[D["H"]["win"] == 1],
             pair=np.bincount(np.repeat(np.arange(len(D["psz"])), D["psz"]), y * np.log(pp) + (1 - y) * np.log(1 - pp), len(D["psz"])))
    N = TN.N; N.FILE, N.APP_FILE, N.PAST_FILE = (S + "/nr_{}_{}.json".format(form, k) for k in "abc")
    TN.T.CACHE = S + "/ds.pkl"; out = S + "/" + form; TN.T.load_races = lambda: races
    TN.pickle = types.SimpleNamespace(load=lambda f: (None, rows)); sv = np.savez; TN.np.savez = lambda p_, **k: sv(out + "_nerai", **k)
    sys.argv = sys.argv[:1]; print("■ 狙い目", form, flush=True); TN.main()


def pusheval(S):
    z = {f: np.load(S + "/push_" + f + ".npz") for f in FORMS if os.path.exists(S + "/push_" + f + ".npz")}; d = z["base"]["date"]; u, ix = np.unique(d, return_inverse=True)
    for lo, hi in (("20220101", "20250701"), ("20250701", "99999999"), ("20220101", "99999999")):
        k = (d >= lo) & (d < hi)
        for f in z:
            for nm in ("win", "pair"):
                x = (z[f][nm] - z["base"][nm])[k]; s = np.bincount(ix[k], x, len(u)); s = s[np.unique(ix[k])]
                bs = s[np.random.default_rng(0).integers(0, len(s), (4000, len(s)))].sum(1)
                print("{}〜 {:<5}{:<5} 今より {:+.1f}({:+.1f}〜{:+.1f}) 対数尤度・{}R".format(lo, f, nm, x.sum(), *np.quantile(bs, (.025, .975)), k.sum()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fig":
        make_fig(a[1])
    elif a[0] == "wf":
        wf(a[1], a[2], a[3], [int(x) for x in a[4].split(",")] if len(a) > 4 else [1, 2], a[5].split(",") if len(a) > 5 else FORMS)
    elif a[0] == "push":
        push(a[1], a[2])
    elif a[0] == "pusheval":
        pusheval(a[1])
    else:
        evaluate(a[1], a[2], a[3])

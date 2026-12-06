"""血統(父・母・母父)を材料にすると、3着内の当たり方は良くなるか。市場(オッズ)に足して効くか(中央 2022〜2026年)。
  KEIBA_CACHE=/path/to/cache.pkl PRED=/path/to/pred.npy python tools/experiments/ped_check.py
  血統は「過去の日を再現」の mode=ped で取った h["ped"](2026-12-06)。
  先に決めた確かめ方だけを見る(良く見える分け方を探さない):
    A. モデル(LightGBM。fresh_years.py と同じ作り方)に血統の材料を足す/足さないを、その年を除いて学んで比べる(対数尤度・AUC)
    B. 市場(単勝オッズ・3連複・ワイドから見た馬ごとの強さ)のロジスティック回帰に、血統の材料を足す。
       物差しとして、乱数を同じ数だけ足したときと、モデルの確率を足したとき(これまでの確かめでほぼ効かない)も出す
    C. A・B を、効くはずの場面(新馬 = 過去走なし・初めての芝/ダート・2歳)だけでも出す
    D. 馬券: B の「市場+血統」が「市場だけ」より来ると見る分(ロジットの差)が大きい馬の複勝・単勝(上1割・上2割・全部)
  血統の成績は、そのレースの日より前の走りだけで数える(馬柱に載っている前の走りも、その日に見えた分から足す)。中央の走りだけ"""
import gc, math, os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import keiba_model as M
import keiba_logic as L
import keiba_push as PU
import lightgbm as lgb
YS = ("2022", "2023", "2024", "2025", "2026")
PED = ["ped_s", "ped_s_surf", "ped_s_surf_d", "ped_s_dist_d", "ped_s_baba_d", "ped_ms_surf", "ped_ms_dist_d",
       "ped_dam", "ped_dam_n", "ped_s_n"]
K_S, K_D = 30, 10                       # 縮める強さ(父・母父は30走ぶん、母〈きょうだい〉は10走ぶん、上の段の率に寄せる)
t0 = time.time()


def band(dist):
    return "S" if (dist or 0) <= 1400 else ("M" if dist <= 1800 else "L")


def heavy(baba):
    return 1 if (baba or "良")[:1] in ("重", "不") else 0


def is_jra(venue):
    vi = L.venue_info(venue)[1]
    return bool(vi) and vi[0] == "jra"


# ---------------------------------------------------------------- 血統の成績(日付の順に、その日より前の走りだけ)
races = T.load_races()
print("レース {} ({:.0f}秒)".format(len(races), time.time() - t0), flush=True)
acc = defaultdict(lambda: [0, 0])     # key -> [走った数, 3着内]
seen = set()


def add_run(hid, ped, surf, dist, bb, top3):
    s, d, m = ped
    keys = [("all", surf)]
    if s:
        keys += [("s", s), ("s", s, surf), ("s", s, surf, band(dist)), ("sh", s, surf, heavy(bb))]
    if m:
        keys += [("m", m), ("m", m, surf), ("m", m, surf, band(dist))]
    if d:
        keys += [("d", d), ("h", hid)]
    for k in keys:
        a = acc[k]; a[0] += 1; a[1] += top3


def rate(key, prior, k):
    n, t = acc.get(key, (0, 0))
    return (t + k * prior) / (n + k)


PF = {}                                 # (rid, 馬番) -> 血統の材料
cur, todays = None, []
n_ped = n_all = 0


def flush_results(rcs, d):
    for rc in rcs:
        top3 = set(rc["result"]["order"][:3])
        for h in rc["horses"]:
            if h.get("scratched") or not h.get("ped") or not h.get("horse_id") or (h["horse_id"], d) in seen:
                continue
            seen.add((h["horse_id"], d))
            add_run(h["horse_id"], h["ped"], rc["surface"], rc.get("dist"), rc.get("baba"), int(h["umaban"] in top3))


for d, rc in races:
    if d != cur:
        flush_results(todays, cur)
        todays, cur = [], d
    iso = "{}-{}-{}".format(d[:4], d[4:6], d[6:])
    hs = [h for h in rc["horses"] if not h.get("scratched")]
    # その日に見えた馬柱の前の走り(中央・芝ダ)を足す
    for h in hs:
        if not h.get("ped") or not h.get("horse_id"):
            continue
        for r in h.get("past") or []:
            key = (h["horse_id"], r.get("date"))
            if (r.get("date") or "9") >= iso or key in seen or r.get("surface") not in ("芝", "ダ") or not r.get("rank") or not is_jra(r.get("venue")):
                continue
            seen.add(key)
            add_run(h["horse_id"], h["ped"], r["surface"], r.get("dist"), r.get("baba"), int(r["rank"] <= 3))
    surf, b, hv = rc["surface"], band(rc.get("dist")), heavy(rc.get("baba"))
    n_all += len(hs)
    for h in hs:
        if not h.get("ped"):
            continue
        n_ped += 1
        s, dam, m = h["ped"]
        base = rate(("all", surf), 0.22, 100)
        rs = rate(("s", s), base, K_S); rsS = rate(("s", s, surf), rs, K_S)
        rsSB = rate(("s", s, surf, b), rsS, K_S); rsH = rate(("sh", s, surf, hv), rsS, K_S)
        rm = rate(("m", m), base, K_S); rmS = rate(("m", m, surf), rm, K_S); rmSB = rate(("m", m, surf, b), rmS, K_S)
        nd = acc.get(("d", dam), (0, 0)); no = acc.get(("h", h.get("horse_id")), (0, 0))
        sib_n, sib_t = nd[0] - no[0], nd[1] - no[1]          # きょうだい(自分の走りを除く)
        PF[(rc["id"], h["umaban"])] = {
            "ped_s": rs, "ped_s_surf": rsS, "ped_s_surf_d": rsS - rs, "ped_s_dist_d": rsSB - rsS, "ped_s_baba_d": rsH - rsS,
            "ped_ms_surf": rmS, "ped_ms_dist_d": rmSB - rmS,
            "ped_dam": (sib_t + K_D * base) / (sib_n + K_D), "ped_dam_n": math.log1p(max(sib_n, 0)),
            "ped_s_n": math.log1p(acc.get(("s", s), (0, 0))[0])}
    todays.append(rc)
print("血統あり {} / {} 頭・数えた走り {} ({:.0f}秒)".format(n_ped, n_all, len(seen), time.time() - t0), flush=True)

# 場面(C)と、市場(B)の材料
INFO, PAY = {}, {}
for d, rc in races:
    res = rc["result"]; od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
    tp = rc.get("trio_pair_final") or {}; wf = rc.get("wide_final") or {}
    ts, ws = defaultdict(float), defaultdict(float)
    for key, v in tp.items():
        for t in key.split("-"):
            ts[int(t)] += v
    for key, v in wf.items():
        if v and v[0] > 1:
            for t in key.split("-"):
                ws[int(t)] += 2 / (v[0] + v[1])
    INFO[rc["id"]] = (od, ts, ws, rc["surface"])
    PAY[rc["id"]] = (res.get("payout") or {})
del races; gc.collect()

# ---------------------------------------------------------------- A. モデルに足す
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
keep = [i for i, r in enumerate(rows) if r["f"].get("center") == 0]
rows = [rows[i] for i in keep]
p_model = np.load(os.environ["PRED"])[keep] if os.environ.get("PRED") else None
feats = sorted({k for r in rows for k in r["f"]})
y = np.array([r["y"] for r in rows]); dts = np.array([r["date"] for r in rows]); yr = np.array([d[:4] for d in dts])
X0 = np.array([[M._num(r["f"].get(k)) for k in feats] for r in rows], dtype=np.float32)
XP = np.array([[PF.get((r["rid"], r["u"]), {}).get(k, np.nan) for k in PED] for r in rows], dtype=np.float32)
has = ~np.isnan(XP[:, 0])
# 場面: 新馬(過去走なし)・初めての芝/ダート(過去走はあるが、この面は初めて)・2歳
nr = np.array([r["f"].get("n_runs") or 0 for r in rows]); ss = np.array([M._num(r["f"].get("same_surface")) for r in rows])
age = np.array([M._num(r["f"].get("age")) for r in rows])
SCN = {"全部": np.ones(len(rows), bool), "新馬(過去走なし)": nr == 0, "初めての芝/ダート": (nr > 0) & (ss == 0), "2歳": age == 2}
print("材料 {}頭・血統あり {:.1%} ({:.0f}秒)".format(len(rows), has.mean(), time.time() - t0), flush=True)
for k, m in SCN.items():
    print("  {} {}頭".format(k, m.sum()))
cat = [feats.index(k) for k in ("venue", "style") if k in feats]
params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.7,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": 1, "num_threads": 4}


def ll(p, yy):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))


def auc(p, yy):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    npos = yy.sum(); nneg = len(yy) - npos
    return float((r[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")


def loyo_lgb(X):
    tr, va = dts < T.VALID_FROM, (dts >= T.VALID_FROM) & (dts < T.TEST_FROM)
    dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=cat); dva = lgb.Dataset(X[va], y[va], categorical_feature=cat, reference=dtr)
    it = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)]).best_iteration
    pred = np.full(len(y), np.nan)
    for yy in YS:
        m = yr == yy
        pred[m] = lgb.train(params, lgb.Dataset(X[~m], y[~m], categorical_feature=cat), it).predict(X[m])
    return pred, it


pa, ia = loyo_lgb(X0)
print("A 足さない 回数 {} ({:.0f}分)".format(ia, (time.time() - t0) / 60), flush=True)
pb, ib = loyo_lgb(np.hstack([X0, XP]))
print("A 血統を足す 回数 {} ({:.0f}分)".format(ib, (time.time() - t0) / 60), flush=True)
print("\n■ A. モデル(3着内)に血統の材料を足す。その年を除いて学んだ確率。対数尤度は1頭あたり×1000の伸び(+ が良い)")
for name, m0 in SCN.items():
    out = []
    for yy in YS:
        m = m0 & (yr == yy)
        if m.sum() < 200:
            out.append("  -"); continue
        out.append("{:+5.1f}".format(1000 * (ll(pb[m], y[m]) - ll(pa[m], y[m]))))
    m = m0
    print("  {:18s} 伸び [{}]  AUC {:.4f} → {:.4f}".format(name, " ".join(out), auc(pa[m], y[m]), auc(pb[m], y[m])))
gc.collect()

# ---------------------------------------------------------------- B. 市場に足す
rid_of = np.array([r["rid"] for r in rows]); u_of = np.array([r["u"] for r in rows])
grp = defaultdict(list)
for i, (rid, u) in enumerate(zip(rid_of, u_of)):
    if u in INFO.get(rid, ({},))[0]:
        grp[rid].append(i)
grp = {k: v for k, v in grp.items() if len(v) >= 5}
idx = np.concatenate([np.array(v) for v in grp.values()])
B = np.zeros((len(rows), 5)); ZP = np.zeros((len(rows), len(PED))); ZM = np.zeros((len(rows), 1))
rng = np.random.default_rng(7); ZR = rng.normal(size=(len(rows), len(PED)))
for rid, ix in grp.items():
    od, ts, ws, surf = INFO[rid]
    us = u_of[ix]
    q = np.array([1 / od[u] for u in us]); q = q / q.sum()
    B[ix, 0] = np.log(q); B[ix, 1] = np.log(q) ** 2
    B[ix, 2] = PU.zs([float(np.log(v)) for v in q])
    B[ix, 3] = PU.zs([float(np.log(ts[u])) if ts.get(u) else None for u in us])
    B[ix, 4] = PU.zs([float(np.log(ws[u])) if ws.get(u) else None for u in us])
    for j, k in enumerate(PED):
        col = XP[ix, j]
        ZP[ix, j] = PU.zs([None if np.isnan(v) else float(v) for v in col])
    if p_model is not None:
        pm = p_model[ix]
        ZM[ix, 0] = PU.zs([None if np.isnan(v) else float(np.log(max(v, 1e-4) / max(1 - v, 1e-4))) for v in pm])


def fit_lr(Xf, yy, l2=1.0, it=30):
    """ロジスティック回帰(ニュートン法。切片あり。L2 は切片以外)"""
    Xf = np.hstack([np.ones((len(Xf), 1)), Xf]); w = np.zeros(Xf.shape[1])
    R = np.eye(Xf.shape[1]) * l2; R[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-Xf @ w)); g = Xf.T @ (p - yy) + R @ w
        H = (Xf * (p * (1 - p))[:, None]).T @ Xf + R
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def pred_lr(w, Xf):
    return 1 / (1 + np.exp(-(np.hstack([np.ones((len(Xf), 1)), Xf]) @ w)))


def loyo_lr(Xf):
    out = np.full(len(rows), np.nan)
    for yy in YS:
        te = idx[yr[idx] == yy]; trn = idx[yr[idx] != yy]
        out[te] = pred_lr(fit_lr(Xf[trn], y[trn]), Xf[te])
    return out


cands = {"市場だけ": B, "+血統10個": np.hstack([B, ZP]), "+乱数10個(物差し)": np.hstack([B, ZR])}
if p_model is not None:
    cands["+モデルの確率"] = np.hstack([B, ZM])
PR = {k: loyo_lr(v) for k, v in cands.items()}
print("\n■ B. 市場に足す(馬ごとの3着内。その年を除いて作った式)。対数尤度は1頭あたり×1000の伸び(市場だけとの差。+ が良い)")
for name, m0 in SCN.items():
    m0 = m0 & np.isin(np.arange(len(rows)), idx)
    print("  {}({}頭。市場だけ {:.5f})".format(name, m0.sum(), ll(PR["市場だけ"][m0], y[m0])))
    for k in cands:
        if k == "市場だけ":
            continue
        out = []
        for yy in YS:
            m = m0 & (yr == yy)
            out.append("{:+5.2f}".format(1000 * (ll(PR[k][m], y[m]) - ll(PR["市場だけ"][m], y[m]))) if m.sum() >= 200 else "    -")
        print("    {:16s} 全体 {:+5.2f} [{}]".format(k, 1000 * (ll(PR[k][m0], y[m0]) - ll(PR["市場だけ"][m0], y[m0])), " ".join(out)))
w = fit_lr(np.hstack([B, ZP])[idx], y[idx])
print("\n  血統の係数(5年まとめて): " + " ".join("{} {:+.3f}".format(k, v) for k, v in zip(PED, w[6:])))

# ---------------------------------------------------------------- D. 馬券
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
lift = lg(PR["+血統10個"]) - lg(PR["市場だけ"])
fuku = np.array([(PAY.get(rid) or {}).get("複勝", {}).get(str(u), 0) for rid, u in zip(rid_of, u_of)], float)
tan = np.array([(PAY.get(rid) or {}).get("単勝", {}).get(str(u), 0) for rid, u in zip(rid_of, u_of)], float)
hasf = np.array([bool((PAY.get(rid) or {}).get("複勝")) for rid in rid_of])
odds = np.array([INFO.get(rid, ({},))[0].get(u, 0) for rid, u in zip(rid_of, u_of)], float)
print("\n■ D. 「市場+血統」が「市場だけ」より来ると見る馬の馬券(単勝 50倍以下。その年を除いて作った式。[ ] は 2022〜2026年)")
for name, m0 in SCN.items():
    base = m0 & np.isin(np.arange(len(rows)), idx) & hasf & (odds > 0) & (odds <= 50)
    if base.sum() < 500:
        continue
    cut1, cut2 = np.quantile(lift[base], [0.9, 0.8])
    print("  " + name)
    for lab, m in (("上1割", base & (lift >= cut1)), ("上2割", base & (lift >= cut2)), ("全部", base)):
        yr_s = " ".join("{:3.0f}".format(fuku[m & (yr == yy)].mean()) if (m & (yr == yy)).sum() else "  -" for yy in YS)
        yr_t = " ".join("{:3.0f}".format(tan[m & (yr == yy)].mean()) if (m & (yr == yy)).sum() else "  -" for yy in YS)
        print("    {:6s} {:6d}頭 複勝 {:5.1f}% [{}] / 単勝 {:5.1f}% [{}]".format(lab, m.sum(), fuku[m].mean(), yr_s, tan[m].mean(), yr_t))
print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

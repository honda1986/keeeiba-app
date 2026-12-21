"""勝負した相手の強さ(対戦の強さ = Elo のレーティング)を、後押しの式・モデルに足したら(2026-12-21)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/opp_rating.py          # 後押しの式(その年を除いて作った式で5年)
  KEIBA_CACHE=/path/to/cache.pkl MODEL=1 SEEDS=1,2 python tools/experiments/opp_rating.py   # モデル(月ごとの学び直し)も

2026-11-09 の「前走のレースの強さ」(race_level*.py。一緒に走った馬の、次の1走の3着内率)は、相手の相手までは見ていなかった。
ここでは、中央の全レースの着順から、馬ごとのレーティングを日付の順に作る(相手に先着すれば上がり、負ければ下がる。
上がり方・下がり方は相手のレーティングで変わるので、強い相手に先着するほど大きく上がる。相手の強さは、その相手の相手の結果も含めて決まる)。
  - 多頭数の Elo: 2頭ずつの先着で、期待 E = 1 / (1 + 10^((Rj - Ri)/400))、Ri += K/(n-1) × Σ(先着 - E)。初めての馬は 1500。
    K は 2022〜2023年の2頭ずつの先着の当たり方だけで {8, 16, 32, 64} から選ぶ(先に決めた。2024年からは見ない)
  - 材料(結果を見る前に決めた。どれもそのレースより前の結果だけ):
    opp_elo … そのレースの前のレーティング / opp_elo_n … レーティングに使った走りの数 /
    opp_beat3 … 前の3走で先着した相手の、いまのレーティングの平均 / opp_lost3 … 前の3走で先着された相手の、いまのレーティングの平均
入れる決まり(先に決めた。2026-12-08 の後押しの式のときと同じ):
  後押しの式: 1着の式・2頭とも3着内の式の対数尤度が5年の合計で良くなり、後押しの買い目の3点の合計が下がらないこと
  モデル: 対数尤度が 2024・2025・2026年とも良くなり、今の買い方の回収率(種の平均)が下がらないこと
結果(2026-12-21。README「勝負した相手の強さ」): どちらも当たり方は良くなるが買い目の回収率が下がり、満たさない。入れない
  後押しの式: 3点 113.7% → 104.3% / モデル: 回収率(種1・2の平均) 115.0% → 102.6%"""
import bisect, gc, os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
NEW = ("opp_elo", "opp_elo_n", "opp_beat3", "opp_lost3")
t0 = time.time()
races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
print("レース {} ({:.0f}秒)".format(len(races), time.time() - t0), flush=True)

# ---------------------------------------------------------------- レーティング
SEQ = []                                     # [(日付, rid, [(馬番, horse_id)](全頭), [horse_id](着順))]
for d, rc in sorted(races, key=lambda x: (x[0], x[1]["id"])):
    if rc.get("center") != "jra":
        continue
    hm = {h["umaban"]: h.get("horse_id") for h in rc.get("horses") or [] if h.get("horse_id")}
    order = [hm[u] for u in (rc.get("result") or {}).get("order") or [] if u in hm]
    SEQ.append((d, rc["id"], list(hm.items()), order))


def run(K, keep=False):
    """K でレーティングを日付の順に作る。-> (2022〜2023年の2頭ずつの先着の対数尤度の平均, そのレースの前の材料 {(rid, 馬番): {...}})"""
    R, N, hist = defaultdict(lambda: 1500.0), defaultdict(int), defaultdict(list)
    ll, cnt, feats = 0.0, 0, {}
    for d, rid, hs, order in SEQ:
        if keep:
            for u, hid in hs:
                f = {"opp_elo": R[hid] if N[hid] else None, "opp_elo_n": N[hid]}
                last = hist[hid][-3:]
                b = [R[o] for x in last for o in x[0]]; l_ = [R[o] for x in last for o in x[1]]
                f["opp_beat3"] = float(np.mean(b)) if b else None
                f["opp_lost3"] = float(np.mean(l_)) if l_ else None
                feats[(rid, u)] = f
        n = len(order)
        if n < 2:
            continue
        r = np.array([R[h] for h in order])
        E = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))         # E[i, j] = i が j に先着する見込み
        S = np.triu(np.ones((n, n)), 1)                                  # 着順の上の馬が先着
        if "20220101" <= d < "20240101":
            iu = np.triu_indices(n, 1)
            ll += float(np.log(np.clip(E[iu], 1e-9, 1)).sum()); cnt += len(iu[0])
        Ed = E.copy(); np.fill_diagonal(Ed, 0)                           # 自分どうしは数えない(S の対角は 0)
        delta = K / (n - 1) * (S - Ed).sum(axis=1)
        for i, h in enumerate(order):
            R[h] += delta[i]; N[h] += 1
            hist[h].append((order[i + 1:], order[:i]))
            if len(hist[h]) > 3:
                hist[h].pop(0)
    return ll / max(cnt, 1), feats


best = None
for K in (8, 16, 32, 64):
    v, _ = run(K)
    print("  K={:2d} 2022〜2023年の先着の対数尤度 {:.5f}".format(K, v), flush=True)
    if best is None or v > best[1]:
        best = (K, v)
K = best[0]
_, FE = run(K, keep=True)
print("K={} に決めた。材料 {}頭 ({:.0f}秒)".format(K, len(FE), time.time() - t0), flush=True)
n_add = 0
for r in rows:
    v = FE.get((r["rid"], r["u"]))
    if v is not None and r["f"].get("center") == 0:
        r["f"].update(v); n_add += 1
del FE; gc.collect()
print("材料を足した馬 {}".format(n_add), flush=True)

# ---------------------------------------------------------------- モデル(月ごとの学び直し)。MODEL=1 のときだけ
if os.environ.get("MODEL"):
    import keiba_model as M
    import lightgbm as lgb
    races_by_id = {rc["id"]: (rc if d >= T.VALID_FROM else {"id": rc["id"], "center": rc.get("center"), "result": rc["result"],
                                                           "trio_wide_u": T.trio_wide_us(rc)}) for d, rc in races}
    base_feats = sorted({k for r in rows for k in r["f"]} - set(NEW))
    y = np.array([r["y"] for r in rows]); dts = np.array([r["date"] for r in rows])
    Xb = np.array([[M._num(r["f"].get(k)) for k in base_feats] for r in rows])
    Xn = np.column_stack([Xb, np.array([[M._num(r["f"].get(k)) for k in NEW] for r in rows])])
    cat = [base_feats.index(k) for k in ("venue", "style") if k in base_feats]
    params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 80, "feature_fraction": 0.7,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": 1}
    tr, va = dts < T.VALID_FROM, (dts >= T.VALID_FROM) & (dts < T.TEST_FROM)
    sels = T.fixed_selects(); jra_g = T.group(T.of_center(rows, "jra"))

    def norm_race(pred):
        by = defaultdict(list)
        for r, v in zip(rows, pred):
            if not np.isnan(v):
                by[r["rid"]].append((r["u"], v))
        out = {}
        for rid, us in by.items():
            tot = sum(v for _, v in us); want = min(3, len(us))
            for u, v in us:
                out[(rid, u)] = min(0.99, v * want / tot)
        return out

    def walk(X, seed, names=None):
        pr = dict(params, seed=seed)
        dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=cat, free_raw_data=False)
        dva = lgb.Dataset(X[va], y[va], categorical_feature=cat, reference=dtr)
        bst = lgb.train(pr, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
        it = bst.best_iteration
        if names:
            imp = dict(zip(names, bst.feature_importance("gain"))); order = sorted(imp, key=lambda k: -imp[k])
            print("  効き方の順位(全{}個): ".format(len(order)) + " / ".join("{} {}位".format(k, order.index(k) + 1) for k in NEW), flush=True)
        pred = np.full(len(rows), np.nan)
        for mth in [m for m in sorted({d[:6] for d in dts}) if m >= T.WF_FROM]:
            m_tr, m_pr = dts < mth + "01", np.array([d[:6] == mth for d in dts])
            b = lgb.train(pr, lgb.Dataset(X[m_tr], y[m_tr], categorical_feature=cat), it)
            pred[m_pr] = b.predict(X[m_pr])
        return norm_race(pred), it

    def per_race(pw):
        pick = T.pick_sel(sels["jra"], pw); out = {}
        for rid, rs in jra_g.items():
            s_ = pick(rid, rs, None)
            if not s_ or not s_[2]:
                continue
            b = "wide" if T.trio_wide(races_by_id[rid], s_[2][0]) else "trio"
            pay = (races_by_id[rid]["result"].get("payout") or {}).get("3連複" if b == "trio" else "ワイド") or {}
            out[rid] = pay.get("-".join(str(x) for x in sorted([s_[0], s_[1], s_[2][0]] if b == "trio" else [s_[0], s_[1]])), 0)
        return out

    YRS = ("2024", "2025", "2026")
    summ = defaultdict(list)
    print("\n■ モデル: 今の買い方の回収率 [2024 2025 2026] 全体 / 対数尤度 [2024 2025 2026]", flush=True)
    rid_date = {rid: rs[0]["date"] for rid, rs in jra_g.items()}
    for seed in [int(x) for x in os.environ.get("SEEDS", "1").split(",")]:
        for name, X, nm in (("今の材料", Xb, None), ("+対戦の強さ", Xn, base_feats + list(NEW))):
            pw, it = walk(X, seed, nm if seed == 1 else None)
            pr_ = per_race(pw)
            rois = [np.mean([x for rid, x in pr_.items() if rid_date[rid][:4] == yy] or [0]) for yy in YRS]
            lls = []
            for yy in YRS:
                sel = [i for i, r in enumerate(rows) if r["date"][:4] == yy and (r["rid"], r["u"]) in pw]
                p = np.clip(np.array([pw[(rows[i]["rid"], rows[i]["u"])] for i in sel]), 1e-4, 1 - 1e-4); yt = y[sel]
                lls.append(float(np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p))))
            tot = np.mean(list(pr_.values()))
            summ[name].append((tot, lls, rois))
            print("  種{} {:10s} 回数{:4d} 回収率 [{}] 全体 {:4.0f}%({}R) / 対数尤度 [{}] ({:.0f}分)".format(
                seed, name, it, " ".join("{:4.0f}%".format(v) for v in rois), tot, len(pr_), " ".join("{:.5f}".format(v) for v in lls),
                (time.time() - t0) / 60), flush=True)
    for name, S in summ.items():
        print("  平均 {:10s} 回収率 {:.1f}% / 対数尤度 [{}]".format(name, np.mean([s[0] for s in S]),
              " ".join("{:.5f}".format(np.mean([s[1][k] for s in S])) for k in range(3))))
    del Xb, Xn; gc.collect()

# ---------------------------------------------------------------- 後押しの式(push_course_drop.py と同じ比べ方)
def ll(D, names_keep):
    """その年を除いて作った式の対数尤度(年ごと)。1着の式(条件つきロジット)・2頭とも3着内の式(push_course_drop.py と同じ)"""
    h, p = D["H"], D["P"]
    Z = D["Z"][:, names_keep]
    ZP = Z[p["ia"]] + Z[p["ib"]]
    kw, kb = D["BW"].shape[1], D["BP"].shape[1]
    out = {}
    for yy in sorted(set(D["year"])):
        te = D["hyear"] == yy; tp_ = D["pyear"] == yy
        bw = TP.fit_win(D["BW"][~te], Z[~te], h["win"][~te], D["sizes"][D["year"] != yy], full=True)
        bp = TP.fit_pair(D["BP"][~tp_], ZP[~tp_], p["y"][~tp_], full=True)
        s = D["BW"][te] @ bw[:kw] + Z[te] @ bw[kw:]
        sz = D["sizes"][D["year"] == yy]; st = np.concatenate([[0], np.cumsum(sz)[:-1]])
        s = s - np.repeat(np.maximum.reduceat(s, st), sz)
        lse = np.log(np.add.reduceat(np.exp(s), st))
        lw = float((s * h["win"][te]).sum() - lse.sum())
        z = D["BP"][tp_] @ bp[:kb] + ZP[tp_] @ bp[kb:]
        pr = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9); y = p["y"][tp_]
        lp = float((y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum())
        out[yy] = (lw, lp)
    return out


D = TP.build(rows, races, log=lambda *a: None)
del rows; gc.collect()
names = D["names"]
base = np.array([nm not in NEW for nm in names])
print("\n後押しの式に足した材料:", [nm for nm in names if nm in NEW], flush=True)
res = {}
for lab, keep in (("今の式", base), ("対戦の強さを足した式", np.ones(len(names), bool))):
    L_ = ll(D, keep)
    D2 = dict(D); D2["Z"] = D["Z"][:, keep]; D2["names"] = [nm for nm, k in zip(names, keep) if k]
    w, q, bw, bp = TP.loyo(D2, log=lambda *a: None)
    cuts, st = TP.stats(D2, w, q, log=lambda *a: None)
    res[lab] = (L_, st, dict(zip(D2["names"], zip(bw, bp))))
    del D2; gc.collect()
a, b = res["今の式"][0], res["対戦の強さを足した式"][0]
print("\n■ 対数尤度の差(足した式 - 今の式。その年を除いて作った式。大きいほど良い)")
for yy in sorted(a):
    print("  {}  1着の式 {:+.1f}  2頭とも3着内の式 {:+.1f}".format(yy, b[yy][0] - a[yy][0], b[yy][1] - a[yy][1]))
dw, dp = sum(b[y][0] - a[y][0] for y in a), sum(b[y][1] - a[y][1] for y in a)
print("  合計  1着の式 {:+.1f}  2頭とも3着内の式 {:+.1f}".format(dw, dp))
print("\n■ 足した材料の重み(1着の式 / 2頭とも3着内の式。レースの中でそろえた値1つあたり)")
for nm in NEW:
    if nm in res["対戦の強さを足した式"][2]:
        print("  {:10s} {:+.4f} / {:+.4f}".format(nm, *res["対戦の強さを足した式"][2][nm]))
print("\n■ 後押しの買い目など(その年を除いて作った式・確定オッズ)")
for lab in res:
    st = res[lab][1]; o = st["oshi2"]
    print("  {}: x {}頭 / 馬連 {:.1f}% / ワイド {:.1f}% / 足したワイド {:.1f}% / 3点 {:.1f}% / 単勝(20倍以下・上5%) {:.1f}% {} / 1番人気に押の単勝 {}R {:.1f}% {}".format(
        lab, o["n"], o["uma"]["roi"], o["wide"]["roi"], o["wide2"]["roi"], o["all3"]["roi"], st["win_top"]["top5"]["roi"], st["win_top"]["top5"]["yr"],
        st["favp"]["n"], st["favp"]["roi"], st["favp"]["yr"]))
ok = dw > 0 and dp > 0 and res["対戦の強さを足した式"][1]["oshi2"]["all3"]["roi"] >= res["今の式"][1]["oshi2"]["all3"]["roi"]
print("\n後押しの式に入れる決まり: {}".format("満たした" if ok else "満たさない"))
print("かかった時間 {:.0f}分".format((time.time() - t0) / 60))

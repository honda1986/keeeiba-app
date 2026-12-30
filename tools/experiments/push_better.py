"""後押しの式の作り方を変えると、精度は上がるか(中央 2022〜2026年。2026-12-22 利用者の希望)
  TAB=/path/to/tab.pkl python tools/experiments/push_better.py win    # 1着の式の作り方(その年を除いて学んで、その年の対数尤度)
  TAB=... python tools/experiments/push_better.py pair                # 2頭とも3着内の式の作り方
  TAB=... python tools/experiments/push_better.py roi                 # 選んだ形の回収率(1回だけ見る)
今の式: 64個の評価値を足し算・重みは L2=100 で縮める・1着の式は1着の馬だけを見る。変えるところ:
  縮め方    … L2 を 10〜3000
  2・3着も  … 1着の式を、残りの馬から2着・3着が決まる段も一緒に学ぶ(土台は段ごと、評価値の重みは共通。後の段の重み a2・a3)
  3つの材料 … push_course_drop.py の course_top3・course_miss・drop_last
  条件ごと  … 芝/ダート・クラス・頭数・年齢で、重みのずれも学ぶ(ずれは強めに縮める)
採用の決まり(結果を見る前に決めた。2026-12-22):
  形は対数尤度だけで選ぶ(回収率を見て選ばない)。選んだ形が次の全部を満たしたら入れる
  1. 1着の式・2頭とも3着内の式の対数尤度が、どちらも5年の合計で今より良く、それぞれ5年のうち4年以上で良い
  2. 単勝20倍以下で、後押しが強い(上1割)馬と弱い(下2割)馬の単勝の回収率の差が、今より縮まらない
  3. 後押しの買い目の3点が、買い方の決まり(5年 100%以上・毎年 90%以上・大きい当たり3つを除いて 100%以上)を満たし、今より下がらない
  (OTHER=1 ... roi は、癖をその年を除いたほかの年から数えた形。front は前の年までだけで作った形。win other・win ae・win seg もある。
   RUNS=/path/to/runs.pkl(push_ae.py)・SCORES=/path/to/scores.npz(roi の途中の値)が要る)
結果(README「後押しの精度を上げる」): 3つの材料 + 癖(騎手・厩舎・血統・枠などの、オッズのわりに来る・来ない癖)・L2=1000 で 1着の式 +65・
2頭とも3着内の式 +92(どちらも5年とも)。単勝の上1割は 92% → 99%。後押しの買い目の3点は 114% → 106% で、決まり3だけ満たさない"""
import os, pickle, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
YS = ("2022", "2023", "2024", "2025", "2026")
NEW = ("course_top3", "course_miss", "drop_last")
D = pickle.load(open(os.environ["TAB"], "rb"))
h, P, sizes, hy, py, ry, pos = D["H"], D["P"], D["sizes"], D["hyear"], D["pyear"], D["year"], D["pos"]
names = D["names"]; OLD = np.array([nm not in NEW for nm in names])
rid = np.repeat(np.arange(len(sizes)), sizes); RC = D["RC"]
SEG = {"芝ダ": RC["surface"] > 0, "クラス": RC["cls_now"] >= 2, "頭数": RC["n"] >= 15, "若い": RC["age"] <= 3}      # 下で ±0.5 にそろえる


def zrace(X):
    """レースの中で平均0・ばらつき1にそろえる(keiba_push.zs と同じ。無い値は 0・±3 で切る)"""
    st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); ok = np.isfinite(X); V = np.where(ok, X, 0.0).astype(float)
    n = np.maximum(np.add.reduceat(ok, st, axis=0, dtype=float), 1); m = np.add.reduceat(V, st, axis=0) / n
    C = np.where(ok, V - np.repeat(m, sizes, axis=0), 0.0); sd = np.sqrt(np.add.reduceat(C ** 2, st, axis=0) / n)
    return np.clip(np.where(np.repeat(sd, sizes, axis=0) > 1e-9, C / np.maximum(np.repeat(sd, sizes, axis=0), 1e-9), 0.0), -3, 3)


AEK = {}
AE1 = ("基本", 1, True, None, "z")      # 選んだ癖の材料


def ae_z(spec):
    """癖の材料(push_ae.ae_table)をそろえた列。spec = (相手の組, K の倍率, 見込みを直すか, 半減期, そろえ方 z/raw)"""
    if spec not in AEK:
        import push_ae as A
        R = pickle.load(open(os.environ["RUNS"], "rb")); ents = {"基本": A.BASIC, "全部": A.BASIC + A.MORE, "血": tuple(e for e in A.BASIC + A.MORE if "父" in e or e == "母")}[spec[0]]
        nm, X = A.ae_table(R, len(pos), ents, 30.0 * spec[1], 60.0 * spec[1], spec[2], spec[3], spec[0] != "血"); AEK.clear()
        Z = zrace(X)
        if spec[4] == "raw":      # ロジットのずれの大きさを残す(全体のばらつきで割るだけ)
            for i, n_ in enumerate(nm):
                if n_[-2:] in ("_w", "_p") and not n_.startswith("前走"):
                    v = np.nan_to_num(X[:, i].astype(float)); st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); v = v - np.repeat(np.add.reduceat(v, st) / sizes, sizes); Z[:, i] = np.clip(v / v.std(), -4, 4)
        AEK[spec] = Z; AEK["names"] = nm
    return AEK[spec]


def ae_other(Y, nohorse=False, past=False):
    """癖を、その年を除いたほかの年から数えた列(学ぶ行は、その行の年と確かめる年 Y の両方を除く)。馬そのものの癖と過去の売れ方は、前の日までで数えたもの(ae_z)のまま。
    数え始めの 2022年にも、本番(5年分の記録がある)に近い量の記録で確かめるため"""
    import push_ae as A
    R = pickle.load(open(os.environ["RUNS"], "rb")); y1, y3 = (R["rk"] == 1).astype(float), (R["rk"] <= 3).astype(float); pw, pp = R["pw"], R["pp"]; V = (y1 - pw, pw * (1 - pw), y3 - pp, pp * (1 - pp))
    Z = ae_z(AE1).copy(); nm = AEK["names"]; row = R["row"]; ok = row >= 0; ry_ = np.full(len(row), ""  , dtype="<U4"); ry_[ok] = hy[row[ok]]; X = np.full((len(pos), len(nm)), np.nan); done = []
    for e in A.BASIC:
        if e == "馬":
            continue
        idx = R[e]; m = idx.max() + 1; g = idx >= 0; T_ = {y: [np.bincount(idx[g & (ry_ == y)], v[g & (ry_ == y)], m) for v in V] for y in YS}
        if nohorse:      # 同じ馬のほかの年の成績も除く(先の年の同じ馬の成績が混ざって良く見えていないかの確かめ)
            _, hk = np.unique(np.where(g, idx, 0).astype(np.int64) * 10 ** 11 + np.maximum(R["hid"], 0), return_inverse=True); mh = hk.max() + 1
            Th = {y: [np.bincount(hk[g & (ry_ == y)], v[g & (ry_ == y)], mh) for v in V] for y in YS}
        for y in YS:
            r = g & (ry_ == y); k = idx[r]; o = [z for z in YS if z not in (y, Y) and (z < Y or not past)]
            t = [sum(T_[z][c] for z in o)[k] - (sum(Th[z][c] for z in o)[hk[r]] if nohorse else 0) for c in range(4)]
            for c, n_, KK in ((0, e + "_w", 30.0), (2, e + "_p", 60.0)):
                X[row[r], nm.index(n_)] = t[c] / (t[c + 1] + KK)
        done += [nm.index(e + "_w"), nm.index(e + "_p")]
    Z[:, done] = zrace(X[:, done])
    return Z


def cols(new=False, seg=(), ae=None, Y=None):
    """評価値の行列と、ずれの列かどうか"""
    Z = D["Z"] if new else D["Z"][:, OLD]
    if ae:
        Z = np.hstack([Z, (ae_other(Y[:4], len(Y) > 4)) if Y else ae_z(ae)])
    if not seg:
        return Z, np.zeros(Z.shape[1], bool)
    parts = [Z] + [Z * (SEG[s].astype(float) - 0.5)[:, None] for s in seg]
    return np.hstack(parts), np.concatenate([np.full(Z.shape[1], i > 0) for i in range(len(parts))])


def fit_stages(Z, pen, tr, a):
    """1着(・2着・3着)の条件つきロジット。a = 段の重み。土台 BW は段ごと、評価値の重みは共通。-> (1着の段の土台の重み, 評価値の重み)"""
    B = D["BW"]; kb = B.shape[1]; S = [s for s in range(len(a)) if a[s] > 0]; k = kb * len(S) + Z.shape[1]
    data = []
    for i, s in enumerate(S):
        m = tr & (pos > s); idx = np.flatnonzero(m); r = rid[idx]; st = np.flatnonzero(np.r_[True, r[1:] != r[:-1]]); sz = np.diff(np.r_[st, len(r)])
        y = (pos[idx] == s + 1).astype(float); ok = np.repeat(np.add.reduceat(y, st) == 1, sz)
        if not ok.all():
            idx = idx[ok]; r = rid[idx]; st = np.flatnonzero(np.r_[True, r[1:] != r[:-1]]); sz = np.diff(np.r_[st, len(r)]); y = (pos[idx] == s + 1).astype(float)
        data.append((i, a[s], np.hstack([B[idx], Z[idx]]), st, sz, y))
    b = np.zeros(k); b[[i * kb for i in range(len(S))]] = 1.0
    R = np.r_[np.zeros(kb * len(S)), pen]
    for _ in range(40):
        H = np.diag(R + 1e-8); g = -R * b
        for i, wt, F, st, sz, y in data:
            c = np.r_[np.arange(i * kb, (i + 1) * kb), np.arange(kb * len(S), k)]
            s = F @ b[c]; s -= np.repeat(np.maximum.reduceat(s, st), sz); e = np.exp(s); p = e / np.repeat(np.add.reduceat(e, st), sz)
            Fp = F * p[:, None]; M = np.add.reduceat(Fp, st, axis=0)
            H[np.ix_(c, c)] += wt * (Fp.T @ F - M.T @ M); g[c] += wt * (F.T @ (y - p))
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-6:
            break
    return b[:kb], b[kb * len(S):]


def ll_win(s, m):
    """馬ごとの点数 s から、選んだ年の1着馬の対数尤度の合計"""
    r = rid[m]; st = np.flatnonzero(np.r_[True, r[1:] != r[:-1]]); sz = np.diff(np.r_[st, len(r)]); x = s[m] - np.repeat(np.maximum.reduceat(s[m], st), sz)
    return float((x * (pos[m] == 1)).sum() - np.log(np.add.reduceat(np.exp(x), st)).sum())


def job_win(c):
    """1つの形 -> 年ごとの対数尤度・後押し w"""
    w = np.zeros(len(pos)); s = np.zeros(len(pos)); out = []
    for Y in YS:
        if Y == YS[0] or c.get("other"):
            Z, isseg = cols(c.get("new"), c.get("seg", ()), c.get("ae"), Y + ("h" if c["other"] == "馬も除く" else "") if c.get("other") else None); pen = np.where(isseg, c.get("l2s", 1000.0), c["l2"])
        te = hy == Y; b0, b = fit_stages(Z, pen, ~te, c.get("a", (1,))); w[te] = Z[te] @ b; s[te] = D["BW"][te] @ b0 + w[te]; out.append(ll_win(s, te))
    return c, np.array(out), w


def fit_pair(BP, Z, ia, ib, y, pen):
    """2頭とも3着内のロジスティック回帰(大きいので、少しずつ足して解く)"""
    kb = BP.shape[1]; k = kb + Z.shape[1]; R = np.r_[np.zeros(kb), pen]; b = np.zeros(k); n = len(y); C = 100000
    for _ in range(30):
        H = np.diag(R + 1e-8); g = -R * b; v = Z @ b[kb:]
        for i in range(0, n, C):
            j = slice(i, i + C); F = np.hstack([BP[j], Z[ia[j]] + Z[ib[j]]]); p = 1 / (1 + np.exp(-(BP[j] @ b[:kb] + v[ia[j]] + v[ib[j]])))
            H += (F * (p * (1 - p))[:, None]).T @ F; g += F.T @ (y[j] - p)
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-5:
            break
    return b


def job_pair(c):
    """2頭とも3着内の式。1年分ずつ(c["Y"])"""
    Z, isseg = cols(c.get("new"), c.get("seg", ()), c.get("ae"), c["Y"] + ("h" if c["other"] == "馬も除く" else "") if c.get("other") else None); pen = np.where(isseg, c.get("l2s", 1000.0), c["l2"]); kb = D["BP"].shape[1]; Y = c["Y"]
    te = py == Y; b = fit_pair(D["BP"][~te], Z, P["ia"][~te], P["ib"][~te], P["y"][~te], pen)
    q = Z[hy == Y] @ b[kb:]; full = np.zeros(len(pos)); full[hy == Y] = q
    z = D["BP"][te] @ b[:kb] + full[P["ia"][te]] + full[P["ib"][te]]; pr = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9); y = P["y"][te]
    return c, float((y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum()), q, pr


def show(nm, d):
    print("  {:44s} {:+7.1f}  {} ({}/5年)".format(nm, d.sum(), " ".join("{:+6.1f}".format(v) for v in d), int((d > 0).sum())), flush=True)


lab = lambda c: " ".join("{}={}".format(k, v) for k, v in c.items() if k != "Y")
CUR = {"l2": 100.0}
WIN = [CUR] + ([{"l2": 300.0, "new": True, "seg": (x,), "l2s": v} for x in SEG for v in (300.0, 1000.0, 3000.0)] if "seg" in sys.argv else
      [{"l2": l, "new": True, "ae": AE1, "other": o} for l, o in ((1000.0, True), (1000.0, "馬も除く"), (3000.0, "馬も除く"))] if "other" in sys.argv else
      [{"l2": l, "new": True, "ae": a} for a in (("基本", 1, False, None, "z"), ("基本", 1, True, None, "z"), ("基本", 1, True, None, "raw"), ("基本", .4, True, None, "z"), ("基本", 3, True, None, "z"),
       ("基本", 1, True, 730, "z"), ("全部", 1, True, None, "z"), ("全部", 1, True, None, "raw"), ("全部", 3, True, None, "raw")) for l in (1000.0, 3000.0)] if "ae" in sys.argv else
      [{"l2": v} for v in (10.0, 30.0, 300.0, 1000.0, 3000.0)] + [{"l2": v, "a": a} for a in ((1, 1), (1, 1, 1), (1, .5, .25)) for v in (100.0, 1000.0)] +
      [{"l2": 300.0, "new": True}])
PAIR = [CUR, {"l2": 1000.0}, {"l2": 3000.0, "new": True}] + [{"l2": v, "new": True, "ae": AE1} for v in (1000.0, 3000.0, 10000.0)]

def job_front(a):
    """前の年までだけで作った1着の式(癖の表も前の年まで)。a = (確かめる年, 新しい形か)"""
    Y, new = a; Z = np.hstack([D["Z"], ae_other(Y, True, True)]) if new else D["Z"][:, OLD]; te = hy == Y
    b0, b = fit_stages(Z, np.full(Z.shape[1], 1000.0 if new else 100.0), hy < Y, (1,)); s = np.zeros(len(pos)); w = np.zeros(len(pos)); w[te] = Z[te] @ b; s[te] = D["BW"][te] @ b0 + w[te]
    return Y, new, ll_win(s, te), w[te]


PICK = {"l2": 1000.0, "new": True, "ae": AE1, **({"other": "馬も除く"} if os.environ.get("OTHER") else {})}      # 対数尤度だけで選んだ形(回収率を見る前に決めた)


def scores(c):
    """その年を除いて学んだ w・q・組の確率"""
    q = np.zeros(len(pos)); pp = np.zeros(len(P["y"]))
    with Pool(4) as pool:
        a = pool.apply_async(job_win, (c,)); r = pool.map(job_pair, [{**c, "Y": Y} for Y in YS], chunksize=1); w = a.get()[2]
    print("対数尤度", lab(c), "1着の式", a.get()[1].round(1).tolist(), "2頭とも3着内の式", [round(x[1], 1) for x in r])
    for cc, l, qq, pr in r:
        q[hy == cc["Y"]] = qq; pp[py == cc["Y"]] = pr
    return w, q, pp


def bets(w, q, pp):
    """後押しの買い目の1点ごと [(年, レース, x, 券種, 払戻)] と境目(train_push.stats と同じ)"""
    import keiba_logic as L
    m = h["odds"] <= 20; fc, xc = np.quantile(w[m], float(L.OSHI2["fav_q"])), np.quantile(q[m], float(L.OSHI2["x_q"])); out = []; u = h["u"].astype(int)
    st, ps = np.concatenate([[0], np.cumsum(sizes)[:-1]]), np.concatenate([[0], np.cumsum(D["psz"])[:-1]])
    for g, (a, n) in enumerate(zip(st, sizes)):
        us = [int(v) for v in u[a:a + n]]; od = dict(zip(us, map(float, h["odds"][a:a + n]))); pw = dict(zip(us, w[a:a + n])); p2 = dict(zip(us, q[a:a + n]))
        if not L.oshi2_picks(pw, p2, od, fc, xc, margin=1):
            continue
        rp = {"{}-{}".format(*sorted((int(u[P["ia"][j]]), int(u[P["ib"][j]])))): float(pp[j]) for j in range(ps[g], ps[g] + D["psz"][g])}; pay = D["info"][D["rid"][g]]["result"].get("payout") or {}
        for k in L.oshi2_picks(pw, p2, od, fc, xc, rp, margin=1):
            for t, b in (("馬連", k["mate"]), ("ワイド", k["mate"]), ("足したワイド", k["mate2"])):
                if b:
                    out.append((ry[g], g, k["u"], t, (pay.get(t[-3:]) or {}).get("{}-{}".format(*sorted((k["u"], b))), 0)))
    return out


if __name__ == "__main__":
    t0 = time.time(); mode = sys.argv[1]
    if mode == "win":
        base = np.array([ll_win(D["BW"] @ fit_stages(np.zeros((len(pos), 1)), np.ones(1), hy != Y, (1,))[0], hy == Y) for Y in YS])
        res = {}
        with Pool(4) as pool:
            for c, l, w in pool.imap(job_win, WIN):
                if c == CUR:
                    cur = l; print("1着の式。オッズだけの式からの伸び(今の式): {:+.1f} [{}]\n今の式との差(対数尤度の合計。+ が良い。2022〜2026):".format((l - base).sum(), " ".join("{:+.1f}".format(v) for v in l - base)))
                else:
                    show(lab(c), l - cur)
    elif mode == "pair":
        jobs = [{**c, "Y": Y} for c in PAIR for Y in YS]; L = {}
        with Pool(int(os.environ.get("NP", 3))) as pool:
            for c, l, q, pr in pool.imap(job_pair, jobs):
                L.setdefault(lab(c), []).append(l)
                if len(L[lab(c)]) == 5:
                    show(lab(c), np.array(L[lab(c)]) - np.array(L[lab(CUR)]))
    elif mode == "front":
        tan = np.array([(D["info"][D["rid"][g]]["result"].get("payout") or {}).get("単勝", {}).get(str(int(u)), 0) for g, u in zip(rid, h["u"])], float); R_ = {}
        with Pool(3) as pool:
            for Y, new, l, w in pool.imap(job_front, [(Y, n) for Y in YS[2:] for n in (False, True)]):
                R_[Y, new] = l; m = h["odds"][hy == Y] <= 20; t = tan[hy == Y]
                print("{} {}: 対数尤度 {:.1f}{} / 単勝20倍以下 上1割 {:.1f}% 上2割 {:.1f}% 下2割 {:.1f}%".format(Y, "新" if new else "今", l, "(今との差 {:+.1f})".format(l - R_[Y, False]) if new else "",
                      *(t[m & (w >= np.quantile(w[m], k))].mean() for k in (.9, .8)), t[m & (w <= np.quantile(w[m], .2))].mean()), flush=True)
    elif mode == "roi":
        fn = os.environ["SCORES"]
        if not os.path.exists(fn):
            np.savez(fn, cur=np.array(scores(CUR), dtype=object), new=np.array(scores(PICK), dtype=object))
        z = np.load(fn, allow_pickle=True); tan = np.array([(D["info"][D["rid"][g]]["result"].get("payout") or {}).get("単勝", {}).get(str(int(u)), 0) for g, u in zip(rid, h["u"])], float); B = {}
        for nm in ("cur", "new"):
            w, q, pp = (np.asarray(v, float) for v in z[nm]); m = h["odds"] <= 20; print("■", {"cur": "今の式", "new": "新しい式 " + lab(PICK)}[nm]); r = {}
            for t, x in (("1着の式", w), ("3着内の式", q)):
                for k, sel in (("上5%", m & (x >= np.quantile(x[m], .95))), ("上1割", m & (x >= np.quantile(x[m], .9))), ("上2割", m & (x >= np.quantile(x[m], .8))), ("下2割", m & (x <= np.quantile(x[m], .2)))):
                    r[t, k] = tan[sel].mean(); print("  単勝20倍以下 {} {} {}頭 勝率 {:.1%} 単勝 {:.1f}% [{}]".format(t, k, sel.sum(), (pos[sel] == 1).mean(), tan[sel].mean(), " ".join("{:.0f}".format(tan[sel & (hy == Y)].mean()) for Y in YS)))
                print("    上1割 - 下2割 の差 {:.1f}".format(r[t, "上1割"] - r[t, "下2割"]))
            b = B[nm] = bets(w, q, pp)
            for t in ("馬連", "ワイド", "足したワイド", None):
                v = [(y, x) for y, g, u, tt, x in b if t in (None, tt)]; a = np.array([x for _, x in v], float)
                print("  後押しの買い目 {:6s} {}点 的中 {:.1%} {:.1f}% [{}] 大3除 {:.1f}%".format(t or "3点の合計", len(a), (a > 0).mean(), a.mean(), " ".join("{:.0f}".format(np.mean([x for y, x in v if y == Y])) for Y in YS), (a.sum() - np.sort(a)[-3:].sum()) / len(a)))
        X = {k: {(g, u) for y, g, u, t, x in v} for k, v in B.items()}; print("x の馬: 今 {}頭・新 {}頭・両方 {}頭".format(len(X["cur"]), len(X["new"]), len(X["cur"] & X["new"])))
        for nm, S in (("両方", X["cur"] & X["new"]), ("今だけ", X["cur"] - X["new"]), ("新だけ", X["new"] - X["cur"])):
            v = [x for y, g, u, t, x in B["new" if nm == "新だけ" else "cur"] if (g, u) in S]; print("  {} {}頭 3点 {:.1f}%".format(nm, len(S), np.mean(v)))
        rng = np.random.default_rng(0); G = np.zeros((2, len(sizes), 2))                 # レースごとに引き直した差のぶれ
        for i, k in enumerate(("cur", "new")):
            for y, g, u, t, x in B[k]:
                G[i, g] += (1, x)
        dd = [(lambda T: T[1, 1] / T[1, 0] - T[0, 1] / T[0, 0])(G[:, rng.integers(0, len(sizes), len(sizes))].sum(1)) for _ in range(1000)]
        print("3点の合計の差(新 - 今)のぶれ: 平均 {:+.1f} ±{:.1f}(2σ)・新が上の割合 {:.0%}".format(np.mean(dd), 2 * np.std(dd), np.mean(np.array(dd) > 0)))
    print("かかった時間 {:.0f}秒".format(time.time() - t0))

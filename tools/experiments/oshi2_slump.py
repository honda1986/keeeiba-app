"""後押しの買い目(oshi2)が 2026年9月から当たらない原因を調べる(中央 2022〜2026年。払戻・人気は確定)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/oshi2_slump.py
  期間は「2022〜2025年の1〜8月」「2022〜2025年の9〜12月(同じ季節)」「2026年1〜8月」「2026年9〜12月(不調)」の4つ。
  1. 偶然か: 買い目の組の、市場(3連複から見た2頭とも3着内の確率・単勝オッズから見た馬連の確率)と後押し込みの式が見込む的中数と、
     実際の的中数。見込みどおりなら、実際の的中数がこれ以下になる確率
  2. どの馬が来ていないか: x・相手(2番人気)・1番人気 の3着内の割合と、単勝オッズから見た見込み(全部の馬のオッズごとの割合)
  3. 後押しの効き目が落ちたか: 買い目に限らず全部の馬・組で、式の土台(オッズ)に後押しを足したときの重み
     (その年を除いて作った後押し。1 なら式どおりに効いている・0 なら効いていない)を期間ごとに
  4. 材料の欠け: 評価値が無い(レースの平均で埋めた = 0)割合を期間ごとに
  5. 中身の違い: 1番人気のオッズ・x のオッズ・頭数・クラス・芝ダ
  6. 前の年まで(前の日まで)だけで作った式で買ったら(実際に使うときに近い)
  7. 馬体重が無いと買い目が変わるか(2026年10月から、出馬表を取り直さずに馬体重が抜けたレースが2〜3割ある。
     欠けていない期間で体重の材料を抜いて買い目を作り直す)
  8. 2番人気が来なかったのは買い目のレースだけか(全部のレース・1番人気の後押しが弱いレース)"""
import os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
import keiba_logic as L
YS = ("2022", "2023", "2024", "2025", "2026")
SLUMP = "20260901"
t0 = time.time()
log = lambda *a: print(*a, flush=True)
races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
D = TP.build(rows, races, log=log)
del rows, races
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h, P = D["H"], D["P"]; sizes = D["sizes"]; psz = D["psz"]
st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); pst = np.concatenate([[0], np.cumsum(psz)[:-1]])
race_of = np.repeat(np.arange(len(sizes)), sizes)
dates = np.array(D["date"])


def period(d):
    if d >= SLUMP:
        return "26 9-12月"
    if d >= "20260101":
        return "26 1-8月"
    return "22-25 9-12月" if d[4:6] >= "09" else "22-25 1-8月"


PER = ("22-25 1-8月", "22-25 9-12月", "26 1-8月", "26 9-12月")
rper = np.array([period(d) for d in dates])
log("材料 {:.0f}分".format((time.time() - t0) / 60))

# 馬ごとの3着内と、単勝オッズごとの3着内の割合(全部の馬)
top3 = np.zeros(len(h["u"]), int)
for g, rid in enumerate(D["rid"]):
    o3 = set((D["info"][rid]["result"].get("order") or [])[:3])
    s0 = st[g]
    for j in range(sizes[g]):
        top3[s0 + j] = int(int(h["u"][s0 + j]) in o3)
EDGES = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 16.0, 20.0, 30.0, 50.0, 100.0, 1e9])
obin = np.digitize(h["odds"], EDGES) - 1
cal = np.array([top3[obin == b].mean() if (obin == b).any() else np.nan for b in range(len(EDGES))])


def pb_le(ps, k):
    """的中の確率が ps の買い目で、的中が k 回以下になる確率"""
    dp = np.zeros(len(ps) + 1); dp[0] = 1.0
    for p in ps:
        dp[1:] = dp[1:] * (1 - p) + dp[:-1] * p; dp[0] *= 1 - p
    return float(dp[:k + 1].sum())


def picks(wv, qv, fcut, xcut, rmask=None):
    """oshi2 の買い目を1頭ずつ(rmask のレースだけ)"""
    out = []
    for g in range(len(sizes)):
        if rmask is not None and not rmask[g]:
            continue
        s0, n = st[g], sizes[g]
        us = h["u"][s0:s0 + n].astype(int); od = {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}
        pw = {int(u): float(v) for u, v in zip(us, wv[s0:s0 + n])}; p2 = {int(u): float(v) for u, v in zip(us, qv[s0:s0 + n])}
        pk = L.oshi2_picks(pw, p2, od, fcut, xcut, margin=1)
        if not pk:
            continue
        rc = D["info"][D["rid"][g]]; pay = rc["result"].get("payout") or {}
        pos = {int(u): s0 + j for j, u in enumerate(us)}
        pr = {}
        for j in range(pst[g], pst[g] + psz[g]):
            pr[(min(P["ia"][j], P["ib"][j]), max(P["ia"][j], P["ib"][j]))] = j
        qn = {u: 1 / o for u, o in od.items()}; s = sum(qn.values()); qn = {u: v / s for u, v in qn.items()}
        for p in pk:
            x, m, f = p["u"], p["mate"], p["fav"]
            key = "-".join(str(t) for t in sorted((x, m)))
            j = pr.get((min(pos[x], pos[m]), max(pos[x], pos[m])))
            out.append(dict(g=g, d=D["date"][g], y=D["date"][g][:4], per=rper[g],
                            uma=(pay.get("馬連") or {}).get(key, 0), wide=(pay.get("ワイド") or {}).get(key, 0),
                            pt=None if j is None else float(P["pt"][j]), pp=None if j is None else float(D["pp_loyo"][j]),
                            ph=qn[x] * qn[m] / (1 - qn[x]) + qn[m] * qn[x] / (1 - qn[m]),
                            ox=od[x], om=od[m], of=od[f], n=n, cls=rc.get("cls"), shin="新馬" in (rc.get("name") or ""),
                            sf=rc.get("surface"), x3=top3[pos[x]], m3=top3[pos[m]], f3=top3[pos[f]],
                            ex=cal[obin[pos[x]]], em=cal[obin[pos[m]]], ef=cal[obin[pos[f]]],
                            wf=float(wv[pos[f]]), qx=float(qv[pos[x]])))
    return out


m20 = h["odds"] <= 20
fcut, xcut = float(np.quantile(w[m20], float(L.OSHI2["fav_q"]))), float(np.quantile(q[m20], float(L.OSHI2["x_q"])))
X = picks(w, q, fcut, xcut)
log("後押しの買い目 {}頭 (境目 1番人気 {:.3f}・x {:.3f})".format(len(X), fcut, xcut))


def roi(sel, k):
    return float(np.mean([x[k] for x in sel])) if sel else float("nan")     # 払戻は100円あたり = そのまま %


log("\n■ 1. 偶然か(期間ごと。見込みは 市場 = 3連複から見た確率・単勝からの馬連、式 = その年を除いて作った後押し込みの式)")
log("  {:14s} {:>5s} | {:>22s} | {:>36s} | {:>30s}".format("期間", "頭数", "馬連 的中/見込み(市場)", "ワイド 的中/見込み(市場・式)", "これ以下の確率(馬連・ワイド市場・式)"))
for pe in PER:
    sel = [x for x in X if x["per"] == pe]
    if not sel:
        continue
    hu = sum(x["uma"] > 0 for x in sel); hw = sum(x["wide"] > 0 for x in sel)
    eu = sum(x["ph"] for x in sel)
    sw = [x for x in sel if x["pt"] is not None]
    ew, ep = sum(x["pt"] for x in sw), sum(x["pp"] for x in sw)
    hw2 = sum(x["wide"] > 0 for x in sw)
    log("  {:14s} {:5d} | {:3d} / {:5.1f} 回収 {:5.1f}% | {:3d} / {:5.1f}・{:5.1f} 回収 {:5.1f}% | {:6.1%}  {:6.1%}  {:6.1%}".format(
        pe, len(sel), hu, eu, roi(sel, "uma"), hw, ew, ep, roi(sel, "wide"),
        pb_le([x["ph"] for x in sel], hu), pb_le([x["pt"] for x in sw], hw2), pb_le([x["pp"] for x in sw], hw2)))

log("\n■ 2. どの馬が来ていないか(3着内の割合 / 単勝オッズから見た見込み)")
for pe in PER:
    sel = [x for x in X if x["per"] == pe]
    if not sel:
        continue
    out = []
    for k, e, nm in (("x3", "ex", "x"), ("m3", "em", "相手"), ("f3", "ef", "1番人気")):
        a = np.mean([x[k] for x in sel]); b = np.mean([x[e] for x in sel])
        out.append("{} {:5.1%}/{:5.1%}({:+5.1f})".format(nm, a, b, 100 * (a - b)))
    both = np.mean([x["x3"] * x["m3"] for x in sel])
    log("  {:14s} {:5d}頭 | {} | x と相手が両方 {:5.1%}".format(pe, len(sel), " | ".join(out), both))
log("  (同じ買い目を1頭ずつ並べた。x が3着内なのに相手が来ない、などの組み合わせは下)")
for pe in PER:
    sel = [x for x in X if x["per"] == pe]
    c = defaultdict(int)
    for x in sel:
        c[(x["x3"], x["m3"])] += 1
    log("  {:14s} x○相手○ {:4.1%}  x○相手× {:4.1%}  x×相手○ {:4.1%}  x×相手× {:4.1%}".format(
        pe, *(c[k] / max(len(sel), 1) for k in ((1, 1), (1, 0), (0, 1), (0, 0)))))

log("\n■ 3. 後押しの効き目(全部の馬・組。土台に、その年を除いて作った後押しを足したときの重み。1 = 式どおり・0 = 効いていない。± は標準誤差)")


def slope_win(rmask):
    """1着の式: 条件つきロジット(土台 5列 + 後押し w)。後押しの重みと標準誤差"""
    hm = rmask[race_of]
    B = D["BW"][hm]; F = np.column_stack([B, w[hm]]); y = h["win"][hm]; sz = sizes[rmask]
    s_ = np.concatenate([[0], np.cumsum(sz)[:-1]]); k = F.shape[1]
    b = np.zeros(k); b[0] = 1.0
    for _ in range(60):
        s = F @ b; s -= np.repeat(np.maximum.reduceat(s, s_), sz)
        e = np.exp(s); p = e / np.repeat(np.add.reduceat(e, s_), sz)
        Fp = F * p[:, None]; M = np.add.reduceat(Fp, s_, axis=0)
        Hs = Fp.T @ F - M.T @ M + 1e-8 * np.eye(k)
        step = np.linalg.solve(Hs, F.T @ (y - p)); b += step
        if np.abs(step).max() < 1e-8:
            break
    return b[-1], float(np.sqrt(np.linalg.inv(Hs)[-1, -1]))


def slope_pair(rmask):
    """2頭とも3着内の式: ロジスティック回帰(土台 7列 + 2頭の後押しの合計)"""
    pm = rmask[race_of[P["ia"]]]
    F = np.column_stack([D["BP"][pm], q[P["ia"][pm]] + q[P["ib"][pm]]]); y = P["y"][pm]; k = F.shape[1]
    b = np.zeros(k)
    for _ in range(60):
        p = 1 / (1 + np.exp(-(F @ b)))
        Hs = (F * (p * (1 - p))[:, None]).T @ F + 1e-8 * np.eye(k)
        step = np.linalg.solve(Hs, F.T @ (y - p)); b += step
        if np.abs(step).max() < 1e-8:
            break
    return b[-1], float(np.sqrt(np.linalg.inv(Hs)[-1, -1]))


for yy in YS:
    for a, b_, nm in (("0101", "0831", "1〜8月"), ("0901", "1231", "9〜12月")):
        rm = (dates >= yy + a) & (dates <= yy + b_)
        if rm.sum() < 50:
            continue
        kw, sw_ = slope_win(rm); kp, sp_ = slope_pair(rm)
        log("  {} {:6s} {:5d}R | 1着の式 {:5.2f} ±{:4.2f} | 2頭とも3着内の式 {:5.2f} ±{:4.2f}".format(yy, nm, int(rm.sum()), kw, sw_, kp, sp_))

log("\n■ 4. 材料の欠け(評価値が 0 = レースの平均で埋めた割合。全部の馬)")
Z = D["Z"]; zr = {}
for pe in PER:
    zr[pe] = (Z[(rper == pe)[race_of]] == 0).mean(axis=0)
    log("  {:14s} 平均 {:5.1%}".format(pe, zr[pe].mean()))
diff = zr["26 9-12月"] - zr["26 1-8月"]
log("  2026年1〜8月 → 9〜12月 で欠けがいちばん増えた材料:")
for i in np.argsort(-diff)[:8]:
    log("    {:28s} {} ".format(D["names"][i], " ".join("{:5.1%}".format(zr[pe][i]) for pe in PER)))
log("  後押しのばらつき(20倍以下の馬の標準偏差 1着の式・2頭とも3着内の式):")
for pe in PER:
    mm = (rper == pe)[race_of] & m20
    log("    {:14s} {:.3f}  {:.3f}".format(pe, w[mm].std(), q[mm].std()))

log("\n■ 5. 中身(買い目の平均。クラス 1 = 新馬・未勝利)")
for pe in PER:
    sel = [x for x in X if x["per"] == pe]
    if not sel:
        continue
    nr = len({x["g"] for x in sel}); nall = int((rper == pe).sum())
    log("  {:14s} レース {:4d}/{:5d}({:4.1%}) 1番人気 {:4.2f}倍(3倍より上 {:4.0%}) x {:5.2f}倍 相手 {:4.2f}倍 頭数 {:4.1f} "
        "新馬 {:4.0%} 未勝利 {:4.0%} 1〜2勝 {:4.0%} 上 {:4.0%} 芝 {:4.0%}".format(
            pe, nr, nall, nr / nall, np.median([x["of"] for x in sel]), np.mean([x["of"] > 3 for x in sel]),
            np.median([x["ox"] for x in sel]), np.median([x["om"] for x in sel]), np.mean([x["n"] for x in sel]),
            np.mean([x["shin"] for x in sel]), np.mean([x["cls"] == 1 and not x["shin"] for x in sel]),
            np.mean([x["cls"] in (2, 3) for x in sel]), np.mean([(x["cls"] or 0) >= 4 for x in sel]), np.mean([x["sf"] == "芝" for x in sel])))
log("  1番人気のオッズで分けた回収率(馬連・ワイド)")
for lo, hi in ((2.0, 3.0), (3.0, 99)):
    for pe in PER:
        sel = [x for x in X if x["per"] == pe and lo < x["of"] <= hi]
        log("    {:4.1f}〜{:4.1f}倍 {:14s} {:4d}頭 馬連 {:6.1f}% ワイド {:6.1f}%".format(lo, hi if hi < 99 else 0, pe, len(sel), roi(sel, "uma"), roi(sel, "wide")))

log("\n■ 6. 前の年まで(前の日まで)だけで作った式で買ったら(境目も作った年の分から)")
ZP = None


def fit_until(tr_h, tr_r):
    """tr_h(馬)・tr_r(レース)で式を作る -> 全部の馬の後押し(1着の式・2頭とも3着内の式)と境目"""
    global ZP
    if ZP is None:
        ZP = Z[P["ia"]] + Z[P["ib"]]
    tr_p = tr_r[race_of[P["ia"]]]
    b1 = TP.fit_win(D["BW"][tr_h], Z[tr_h], h["win"][tr_h], sizes[tr_r])
    b2 = TP.fit_pair(D["BP"][tr_p], ZP[tr_p], P["y"][tr_p])
    wv, qv = Z @ b1, Z @ b2
    mm = tr_h & m20
    return wv, qv, float(np.quantile(wv[mm], float(L.OSHI2["fav_q"]))), float(np.quantile(qv[mm], float(L.OSHI2["x_q"])))


def show(nm, sel):
    log("  {:34s} {:4d}頭 馬連 {:3d}回 {:6.1f}% | ワイド {:3d}回 {:6.1f}%".format(
        nm, len(sel), sum(x["uma"] > 0 for x in sel), roi(sel, "uma"), sum(x["wide"] > 0 for x in sel), roi(sel, "wide")))


for yy in YS[1:]:
    tr_r = dates < yy + "0101"
    wv, qv, fc, xc = fit_until(tr_r[race_of], tr_r)
    te = (dates >= yy + "0101") & (dates <= yy + "1231")
    sel = picks(wv, qv, fc, xc, te)
    show("{}年(〜{}年で作った)".format(yy, int(yy) - 1), sel)
    if yy == "2026":
        show("  うち 1〜8月", [x for x in sel if x["d"] < SLUMP])
        show("  うち 9〜12月", [x for x in sel if x["d"] >= SLUMP])
    show("  (比べる: その年を除いて作った式)", [x for x in X if x["y"] == yy])
tr_r = dates < SLUMP
wv, qv, fc, xc = fit_until(tr_r[race_of], tr_r)
show("2026年9〜12月(〜8月で作った)", picks(wv, qv, fc, xc, ~tr_r))
alln = np.ones(len(sizes), bool)
wv, qv, fc, xc = fit_until(alln[race_of], alln)
show("2026年9〜12月(全部で作った = 答えを見た式)", picks(wv, qv, fc, xc, ~tr_r))

log("\n■ 7. 馬体重の材料を抜いたら(欠けていない 2026年8月まで。1着の式・2頭とも3着内の式から体重の分を引く。重みは全部の年で作った式)")
wc = [i for i, nm in enumerate(D["names"]) if nm in ("weight", "wdiff")]
log("  材料 {} 重み 1着の式 {} 2頭とも3着内の式 {}".format([D["names"][i] for i in wc], np.round(bw[wc], 4), np.round(bp[wc], 4)))
w0 = w - Z[:, wc] @ bw[wc]; q0 = q - Z[:, wc] @ bp[wc]
ok = dates < SLUMP
A = picks(w, q, fcut, xcut, ok); B0 = picks(w0, q0, fcut, xcut, ok)
ka = {(x["g"], x["ox"]) for x in A}; kb = {(x["g"], x["ox"]) for x in B0}
show("今の式", A); show("体重の材料を抜いた式", B0)
log("  同じ買い目 {}頭・抜くと消える {}頭・抜くと増える {}頭".format(len(ka & kb), len(ka - kb), len(kb - ka)))
wm = {g for g, rid in enumerate(D["rid"]) if dates[g] >= SLUMP and not any(hh.get("weight") for hh in D["info"][rid].get("horses") or [] if not hh.get("scratched"))}
show("2026年9〜12月 馬体重が無いレース", [x for x in X if x["g"] in wm])
show("2026年9〜12月 馬体重があるレース", [x for x in X if x["per"] == "26 9-12月" and x["g"] not in wm])

log("\n■ 8. 2番人気の3着内(実際 / 単勝オッズから見た見込み)。レースごとに1回数える")
fav_w = np.zeros(len(sizes)); fav_o = np.zeros(len(sizes)); r2 = np.zeros(len(sizes), int); e2 = np.zeros(len(sizes))
for g in range(len(sizes)):
    s0, n = st[g], sizes[g]
    o = np.argsort(h["odds"][s0:s0 + n], kind="stable")
    fav_w[g] = w[s0 + o[0]]; fav_o[g] = h["odds"][s0 + o[0]]
    r2[g] = top3[s0 + o[1]]; e2[g] = cal[obin[s0 + o[1]]]
weak = (fav_w <= fcut) & (fav_o > L.OSHI2["fav_min_odds"])
bet_r = np.zeros(len(sizes), bool); bet_r[[x["g"] for x in X]] = True
for pe in PER:
    pm = rper == pe
    out = []
    for nm, mm in (("全部", pm), ("1番人気が弱い", pm & weak), ("買い目のあるレース", pm & bet_r)):
        out.append("{} {:5d}R {:5.1%}/{:5.1%}({:+5.1f})".format(nm, int(mm.sum()), r2[mm].mean(), e2[mm].mean(), 100 * (r2[mm].mean() - e2[mm].mean())))
    log("  {:14s} {}".format(pe, " | ".join(out)))
mm = (rper == "26 9-12月") & bet_r
log("  2026年9〜12月の買い目のあるレース: 2番人気が3着内 {}/{}R。見込みどおりなら これ以下になる確率 {:.1%}".format(
    int(r2[mm].sum()), int(mm.sum()), pb_le(list(e2[mm]), int(r2[mm].sum()))))
mm = (rper == "26 9-12月") & weak
log("  2026年9〜12月の1番人気が弱いレース全部: 2番人気が3着内 {}/{}R。これ以下になる確率 {:.1%}".format(
    int(r2[mm].sum()), int(mm.sum()), pb_le(list(e2[mm]), int(r2[mm].sum()))))
log("  月ごと(2026年。全部のレースの2番人気 / 1番人気が弱いレースの2番人気)")
for mo in ("01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"):
    pm = np.array([d[:6] == "2026" + mo for d in dates])
    if pm.any():
        log("    {}月 全部 {:5.1%}/{:5.1%}  弱い {:3d}R {:5.1%}/{:5.1%}".format(mo, r2[pm].mean(), e2[pm].mean(), int((pm & weak).sum()),
            r2[pm & weak].mean() if (pm & weak).any() else float("nan"), e2[pm & weak].mean() if (pm & weak).any() else float("nan")))
log("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

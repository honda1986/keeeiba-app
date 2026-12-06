"""後押しの買い目(oshi2)の馬 x を、複勝で買ったら(中央 2022〜2026年。払戻・人気は確定。後押しはその年を除いて作った式)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/oshi2_fuku.py
  x は今の買い目と同じ(1番人気の後押し〈1着の式〉が下20%・1番人気が2.0倍より上のレースで、1番人気でない・単勝20倍以下・
  後押し〈2頭とも3着内の式〉が上5%)。同じ x の 単勝・馬連・ワイド(相手は2番人気)と並べる。
  先に決めた分け方だけを見る(良く見える分け方を探さない):
    1. 今の x(年ごと・2026年9〜12月・大きい3つを除く・買い目を引き直した幅)
    2. レースの条件を外すと(1番人気が2.0倍以下も買う / 1番人気の条件なし = 前に調べた「後押しが強い馬の複勝」)
    3. 1番人気のオッズ・x のオッズで分ける
    4. 前の年までだけで作った式で買ったら(1番人気のオッズでも分ける)
    5. ぶれ(月ごとの回収率・3か月の回収率のいちばん悪いところ・続けて外れた数)"""
import os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
import keiba_logic as L
YS = ("2022", "2023", "2024", "2025", "2026")
KINDS = (("fuku", "複勝"), ("tan", "単勝"), ("uma", "馬連"), ("wide", "ワイド"))
t0 = time.time()
log = lambda *a: print(*a, flush=True)
races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
D = TP.build(rows, races, log=log)
del rows, races
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h, P, Z = D["H"], D["P"], D["Z"]; sizes = D["sizes"]
st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); race_of = np.repeat(np.arange(len(sizes)), sizes)
dates = np.array(D["date"]); m20 = h["odds"] <= 20


def picks(wv, qv, fcut, xcut, fav_min=L.OSHI2["fav_min_odds"], fav_cond=True, rmask=None):
    """x を1頭ずつ。fav_min = 1番人気がこれ以下なら買わない、fav_cond = 1番人気の後押しが弱いレースだけ"""
    out = []
    for g in range(len(sizes)):
        if rmask is not None and not rmask[g]:
            continue
        s0, n = st[g], sizes[g]
        us = h["u"][s0:s0 + n].astype(int); od = {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}
        rank = sorted(od, key=lambda u: (od[u], u)); fav = rank[0]
        if fav_cond and (wv[s0 + list(us).index(fav)] > fcut or od[fav] <= fav_min):
            continue
        pay = D["info"][D["rid"][g]]["result"].get("payout") or {}
        for j, u in enumerate(us):
            u = int(u)
            if u == fav or od[u] > L.OSHI2["max_odds"] or qv[s0 + j] < xcut:
                continue
            m = [v for v in rank if v != u][1]
            key = "-".join(str(t) for t in sorted((u, m)))
            out.append(dict(g=g, d=dates[g], y=dates[g][:4], ox=od[u], of=od[fav],
                            fuku=(pay.get("複勝") or {}).get(str(u), 0), tan=(pay.get("単勝") or {}).get(str(u), 0),
                            uma=(pay.get("馬連") or {}).get(key, 0), wide=(pay.get("ワイド") or {}).get(key, 0)))
    return out


def line(nm, sel, kinds=KINDS):
    if not sel:
        log("  {:30s}    0頭".format(nm)); return
    y = np.array([x["y"] for x in sel]); out = []
    for k, kn in kinds:
        r = np.array([x[k] for x in sel], float); top = np.sort(r)[-3:].sum()
        out.append("{} {:5.1f}%(除3 {:5.1f}・的中 {:4.1%})[{}]".format(
            kn, r.mean(), (r.sum() - top) / len(r), (r > 0).mean(),
            " ".join("{:3.0f}".format(r[y == yy].mean()) if (y == yy).any() else "  -" for yy in YS)))
    log("  {:30s} {:5d}頭 | {}".format(nm, len(sel), " | ".join(out)))


def boot(sel, k, n=4000):
    """レースごとに引き直した回収率の 95% の幅"""
    rng = np.random.default_rng(1)
    by = defaultdict(list)
    for x in sel:
        by[x["g"]].append(x[k])
    R = [np.array(v, float) for v in by.values()]
    s = np.array([v.sum() for v in R]); c = np.array([len(v) for v in R])
    out = []
    for _ in range(n):
        ix = rng.integers(0, len(R), len(R))
        out.append(s[ix].sum() / c[ix].sum())
    return np.quantile(out, [0.025, 0.975])


fcut, xcut = float(np.quantile(w[m20], float(L.OSHI2["fav_q"]))), float(np.quantile(q[m20], float(L.OSHI2["x_q"])))
X = picks(w, q, fcut, xcut)
log("材料 {:.0f}分。[ ] は 2022〜2026年の回収率".format((time.time() - t0) / 60))

log("\n■ 1. 今の x(1番人気の後押しが弱い・1番人気 2.0倍より上)")
line("全部", X)
line("2026年1〜8月", [x for x in X if "20260101" <= x["d"] < "20260901"])
line("2026年9〜12月", [x for x in X if x["d"] >= "20260901"])
for k, kn in KINDS:
    lo, hi = boot(X, k)
    log("  {} 回収率の 95% の幅(レースを引き直す) {:5.1f}〜{:5.1f}%".format(kn, lo, hi))

log("\n■ 2. レースの条件を外すと")
WK = picks(w, q, fcut, xcut, fav_min=0)
line("1番人気 2.0倍以下も買う", WK)
line("1番人気 2.0倍以下だけ", [x for x in WK if x["of"] <= 2.0])
ALL = picks(w, q, fcut, xcut, fav_cond=False)
line("1番人気の条件なし(全部のレース)", ALL)
wk_g = {x["g"] for x in WK}
line("  うち 1番人気の後押しが弱くない", [x for x in ALL if x["g"] not in wk_g])

log("\n■ 3. 分けると(今の x)")
for lo, hi in ((2.0, 3.0), (3.0, 99)):
    line("1番人気 {}〜{}倍".format(lo, hi if hi < 99 else ""), [x for x in X if lo < x["of"] <= hi])
for lo, hi in ((0, 5), (5, 10), (10, 20)):
    line("x {}〜{}倍".format(lo, hi), [x for x in X if lo < x["ox"] <= hi])

log("\n■ 4. 前の年までだけで作った式で買ったら(境目も作った年の分から)")
ZP = Z[P["ia"]] + Z[P["ib"]]
FW = []
for yy in YS[1:]:
    tr = dates < yy + "0101"; th = tr[race_of]; tp = tr[race_of[P["ia"]]]
    b1 = TP.fit_win(D["BW"][th], Z[th], h["win"][th], sizes[tr]); b2 = TP.fit_pair(D["BP"][tp], ZP[tp], P["y"][tp])
    wv, qv = Z @ b1, Z @ b2
    fc, xc = float(np.quantile(wv[th & m20], float(L.OSHI2["fav_q"]))), float(np.quantile(qv[th & m20], float(L.OSHI2["x_q"])))
    sel = picks(wv, qv, fc, xc, fav_min=0, rmask=(dates >= yy + "0101") & (dates <= yy + "1231"))
    FW += sel
    line("{}年(〜{}年で作った)".format(yy, int(yy) - 1), [x for x in sel if x["of"] > L.OSHI2["fav_min_odds"]])
line("2023〜2026年の合計", [x for x in FW if x["of"] > L.OSHI2["fav_min_odds"]])
log("  1番人気のオッズで分けると(前の年までで作った式。2023〜2026年)")
for lo, hi in ((0, 2.0), (2.0, 3.0), (3.0, 99)):
    line("  1番人気 {}〜{}倍".format(lo, hi if hi < 99 else ""), [x for x in FW if lo < x["of"] <= hi])
del ZP

log("\n■ 5. ぶれ(今の x。100円ずつ)")
mon = defaultdict(lambda: defaultdict(list))
for x in X:
    for k, _ in KINDS:
        mon[x["d"][:6]][k].append(x[k])
ms = sorted(mon)
for k, kn in KINDS:
    r = np.array([np.mean(mon[m][k]) for m in ms])
    q3 = []
    for i in range(len(ms) - 2):
        v = mon[ms[i]][k] + mon[ms[i + 1]][k] + mon[ms[i + 2]][k]
        q3.append(np.mean(v))
    seq = [x[k] for x in sorted(X, key=lambda x: (x["d"], x["g"]))]
    run = best = 0
    for v in seq:
        run = 0 if v > 0 else run + 1; best = max(best, run)
    cum = np.cumsum(np.array(seq, float) - 100); dd = float((np.maximum.accumulate(cum) - cum).max())
    log("  {:4s} 100%を超えた月 {:2d}/{:2d}・3か月でいちばん悪い {:5.1f}%・続けて外れた最大 {:3d}頭・いちばん大きい落ち込み {:7.0f}円".format(
        kn, int((r > 100).sum()), len(r), min(q3), best, dd))
log("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

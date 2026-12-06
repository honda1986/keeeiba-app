"""後押しの買い目(oshi2)の相手を「2番人気だから」でなく、予想で選んだら(中央 2022〜2026年。払戻・人気は確定)
  KEIBA_CACHE=/path/to/cache.pkl PRED=/path/to/pred.npy python tools/experiments/oshi2_mate.py
  PRED … fresh_years.py(YEARS=2022,...,2026)の3着内の確率(その年を除いて学んだモデル。KEIBA_CACHE と同じ材料で作ったもの)。
  x は今と同じ(1番人気の後押し〈1着の式〉が下20%・1番人気が2.0倍より上のレースで、1番人気でない・単勝20倍以下・後押し〈2頭とも3着内の式〉が上5%)。
  相手の選び方を先に決めて並べる(1点と、2〜3点・期待値で点数が変わるもの)。後押しの式は、その年を除いて作ったもの。
    人気: 2番人気(今)・1番人気・3番人気・1と2・2と3・1〜3番人気
    予想: モデルの3着内の確率(◎)・2頭とも3着内の式(x と組んだ確率。土台はオッズ)・市場(3連複から見た組の確率)・
          期待値(2頭とも3着内の式 × ワイドのオッズ)・相手の後押し
  最後に、前の年までだけで作った式(後押し・2頭とも3着内の式)で同じことをする(モデルの確率を使うものは除く)"""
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
P3 = {}                                 # (rid, 馬番) -> 3着内の確率(レースで合計3にそろえる)
if os.environ.get("PRED"):
    p3 = np.load(os.environ["PRED"])
    assert len(p3) == len(rows), "PRED は KEIBA_CACHE と同じ材料で作ったもの"
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if not np.isnan(p3[i]):
            by[r["rid"]].append(i)
    for rid, ix in by.items():
        tot = p3[ix].sum(); want = min(3, len(ix))
        for i in ix:
            P3[(rid, rows[i]["u"])] = p3[i] * want / tot
D = TP.build(rows, races, log=log)
del rows, races
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h, P, Z = D["H"], D["P"], D["Z"]; sizes, psz = D["sizes"], D["psz"]
st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); pst = np.concatenate([[0], np.cumsum(psz)[:-1]])
race_of = np.repeat(np.arange(len(sizes)), sizes)
dates = np.array(D["date"]); m20 = h["odds"] <= 20
EFF = P["lo"] + L.PRE["alpha"] * (P["hi"] - P["lo"])


def items(wv, qv, ppv, fcut, xcut, rmask=None):
    """x ごとに、相手の候補(ほかの全部の馬)と、その組の値・払戻"""
    out = []
    for g in range(len(sizes)):
        if rmask is not None and not rmask[g]:
            continue
        s0, n = st[g], sizes[g]
        us = [int(u) for u in h["u"][s0:s0 + n]]; pos = {u: s0 + j for j, u in enumerate(us)}
        od = {u: float(h["odds"][pos[u]]) for u in us}
        rank = sorted(od, key=lambda u: (od[u], u)); fav = rank[0]; nk = {u: k + 1 for k, u in enumerate(rank)}
        if wv[pos[fav]] > fcut or od[fav] <= L.OSHI2["fav_min_odds"]:
            continue
        xs = [u for u in us if u != fav and od[u] <= L.OSHI2["max_odds"] and qv[pos[u]] >= xcut]
        if not xs:
            continue
        rid = D["rid"][g]; pay = D["info"][rid]["result"].get("payout") or {}
        pr = {(min(P["ia"][j], P["ib"][j]), max(P["ia"][j], P["ib"][j])): j for j in range(pst[g], pst[g] + psz[g])}
        for x in xs:
            C = []
            for m in us:
                if m == x:
                    continue
                j = pr.get((min(pos[x], pos[m]), max(pos[x], pos[m])))
                key = "-".join(str(t) for t in sorted((x, m)))
                C.append(dict(m=m, nk=nk[m], o=od[m], q=float(qv[pos[m]]), p3=P3.get((rid, m)),
                              pt=None if j is None else float(P["pt"][j]), pp=None if j is None else float(ppv[j]),
                              ev=None if j is None else float(ppv[j] * EFF[j]),
                              uma=(pay.get("馬連") or {}).get(key, 0), wide=(pay.get("ワイド") or {}).get(key, 0)))
            out.append(dict(g=g, y=dates[g][:4], d=dates[g], x=x, nkx=nk[x], C=C))
    return out


def top(C, key, k=1, cond=lambda c: True):
    cc = [c for c in C if c.get(key) is not None and cond(c)]
    return sorted(cc, key=lambda c: -c[key])[:k]


def nth(it, k):
    """k番人気(x がその人気なら次の人気)"""
    want = k + 1 if it["nkx"] == k else k
    return [c for c in it["C"] if c["nk"] == want]


def second_plus_model(it):
    a = nth(it, 2)
    b = [c for c in top(it["C"], "p3", 2) if c["m"] != a[0]["m"]][:1] if a else []
    return a + b


def second_plus_pp(it):
    a = nth(it, 2)
    b = [c for c in top(it["C"], "pp", 2) if c["m"] != a[0]["m"]][:1] if a else []
    return a + b


RULES = [
    ("2番人気(今)", lambda it: nth(it, 2)),
    ("1番人気", lambda it: [c for c in it["C"] if c["nk"] == 1]),
    ("3番人気", lambda it: nth(it, 3)),
    ("モデルの確率がいちばん高い馬", lambda it: top(it["C"], "p3")),
    ("2頭とも3着内の式がいちばん高い相手", lambda it: top(it["C"], "pp")),
    ("市場(3連複)がいちばん高い相手", lambda it: top(it["C"], "pt")),
    ("期待値がいちばん高い相手", lambda it: top(it["C"], "ev")),
    ("相手の後押しがいちばん強い(20倍以下)", lambda it: top(it["C"], "q", cond=lambda c: c["o"] <= 20)),
    ("1・2番人気(2点)", lambda it: [c for c in it["C"] if c["nk"] == 1] + nth(it, 2)),
    ("2・3番人気(2点)", lambda it: nth(it, 2) + [c for c in nth(it, 3) if c not in nth(it, 2)]),
    ("1〜3番人気(3点。x を除く)", lambda it: [c for c in it["C"] if c["nk"] <= 3]),
    ("2番人気 + モデルのいちばん(2点)", second_plus_model),
    ("2番人気 + 2頭とも3着内の式のいちばん(2点)", second_plus_pp),
    ("モデルの上2頭(2点)", lambda it: top(it["C"], "p3", 2)),
    ("モデルの上3頭(3点)", lambda it: top(it["C"], "p3", 3)),
    ("2頭とも3着内の式の上2頭(2点)", lambda it: top(it["C"], "pp", 2)),
    ("2頭とも3着内の式の上3頭(3点)", lambda it: top(it["C"], "pp", 3)),
    ("期待値 1.0 以上の相手全部", lambda it: [c for c in it["C"] if c["ev"] is not None and c["ev"] >= 1.0]),
    ("期待値 1.2 以上の相手全部", lambda it: [c for c in it["C"] if c["ev"] is not None and c["ev"] >= 1.2]),
]


def run(name, its, fn, base=None):
    """1つの選び方の成績。base(今の選び方の レース -> [馬連の払戻, ワイドの払戻, 点数])があれば、回収率の差の幅も"""
    pts, xw, xu, race = [], [], [], defaultdict(lambda: np.zeros(3))
    for it in its:
        ch = fn(it)
        for c in ch:
            pts.append((it["y"], it["d"], c["uma"], c["wide"]))
            race[it["g"]] += (c["uma"], c["wide"], 1)
        xw.append(any(c["wide"] > 0 for c in ch)); xu.append(any(c["uma"] > 0 for c in ch))
    if not pts:
        log("  {:30s} 0点".format(name)); return race
    y = np.array([p[0] for p in pts]); d = np.array([p[1] for p in pts]); out = []
    for k, kn in ((3, "ワイド"), (2, "馬連")):
        r = np.array([p[k] for p in pts], float); top3 = np.sort(r)[-3:].sum()
        out.append("{} 的中 {:4.1%} 回収 {:5.1f}%(除3 {:5.1f})[{}] 9-12月 {:4.0f}%".format(
            kn, (r > 0).mean(), r.mean(), (r.sum() - top3) / len(r),
            " ".join("{:3.0f}".format(r[y == yy].mean()) if (y == yy).any() else "  -" for yy in YS),
            r[d >= SLUMP].mean() if (d >= SLUMP).any() else float("nan")))
    extra = ""
    if base is not None and fn is not RULES[0][1]:
        gs = sorted(set(base) | set(race)); rng = np.random.default_rng(1)
        A = np.array([race[g] if g in race else np.zeros(3) for g in gs]); B = np.array([base[g] for g in gs])
        dif = []
        for _ in range(2000):
            ix = rng.integers(0, len(gs), len(gs)); a, b = A[ix].sum(0), B[ix].sum(0)
            dif.append((a[1] / max(a[2], 1) - b[1] / max(b[2], 1), a[0] / max(a[2], 1) - b[0] / max(b[2], 1)))
        dif = np.array(dif)
        extra = " | 今より良い確率 ワイド {:3.0%} 馬連 {:3.0%}".format((dif[:, 0] > 0).mean(), (dif[:, 1] > 0).mean())
    log("  {:30s} {:5d}点(x 1頭に {:3.1f}点・x ごとのワイド的中 {:4.1%}) | {} | {}{}".format(
        name, len(pts), len(pts) / len(its), np.mean(xw), out[0], out[1], extra))
    return race


fcut, xcut = float(np.quantile(w[m20], float(L.OSHI2["fav_q"]))), float(np.quantile(q[m20], float(L.OSHI2["x_q"])))
IT = items(w, q, D["pp_loyo"], fcut, xcut)
log("x {}頭・モデルの確率 {} ({:.0f}分)。[ ] は 2022〜2026年の回収率".format(len(IT), "あり" if P3 else "なし", (time.time() - t0) / 60))
log("\n■ 1. 相手の選び方(その年を除いて作った式・モデル)")
base = None
for nm, fn in RULES:
    if not P3 and "モデル" in nm:
        continue
    r = run(nm, IT, fn, base)
    if base is None:
        base = {g: v.copy() for g, v in r.items()}

def added(its, fn, nm):
    """2番人気に足した1点を、その馬の人気で分ける。お金の動き(1頭の x に 馬連とワイドを100円ずつ。今は2点・足すと4点)も"""
    log("  ◆ {}".format(nm))
    grp = defaultdict(list)
    for it in its:
        for c in fn(it)[1:]:
            grp["1番人気" if c["nk"] == 1 else "3〜5番人気" if c["nk"] <= 5 else "6番人気以下"].append(c)
    for k in ("1番人気", "3〜5番人気", "6番人気以下"):
        v = grp[k]
        if v:
            log("    足した1点が{:8s} {:5d}点 ワイド 的中 {:4.1%} 回収 {:5.1f}% | 馬連 的中 {:4.1%} 回収 {:5.1f}%".format(
                k, len(v), np.mean([c["wide"] > 0 for c in v]), np.mean([c["wide"] for c in v]),
                np.mean([c["uma"] > 0 for c in v]), np.mean([c["uma"] for c in v])))
    allv = [c for k in grp for c in grp[k]]
    log("    足した1点の全部      {:5d}点 ワイド 回収 {:5.1f}% | 馬連 回収 {:5.1f}%".format(
        len(allv), np.mean([c["wide"] for c in allv]), np.mean([c["uma"] for c in allv])))
    def pays(it, f, wide_only_extra):
        """[(賭け, 払戻)] 1点ずつ。wide_only_extra なら足した相手はワイドだけ"""
        ch = f(it); out = []
        for i, c in enumerate(ch):
            out.append((100, c["wide"]))
            if i == 0 or not wide_only_extra:
                out.append((100, c["uma"]))
        return out
    for lab, f, wo in (("今(2番人気の馬連・ワイド)", lambda it: nth(it, 2), False), ("足す(2頭の馬連・ワイド。4点)", fn, False),
                       ("足す(足した相手はワイドだけ。3点)", fn, True)):
        seq = []
        for it in sorted(its, key=lambda it: (it["d"], it["g"], it["x"])):
            pp_ = pays(it, f, wo)
            seq.append((sum(a for a, _ in pp_), sum(b for _, b in pp_), any(b > 0 for _, b in pp_)))
        stake = sum(a for a, _, _ in seq); ret = sum(b for _, b, _ in seq)
        run = best = 0
        for _, _, hit in seq:
            run = 0 if hit else run + 1; best = max(best, run)
        cum = np.cumsum([b - a for a, b, _ in seq]); dd = float((np.maximum.accumulate(cum) - cum).max())
        log("    {:30s} 賭け {:8,d}円 もうけ {:+8,.0f}円(x 1頭あたり {:+5.1f}円・回収 {:5.1f}%) 当たった x {:4.1%} 続けて外れた最大 {:3d}頭 いちばん大きい落ち込み {:7,.0f}円".format(
            lab, stake, ret - stake, (ret - stake) / len(seq), 100 * ret / stake, np.mean([hh for _, _, hh in seq]), best, dd))


log("\n■ 1b. 2番人気に1点足したときの、足した1点の成績とお金の動き")
if P3:
    added(IT, second_plus_model, "2番人気 + モデルのいちばん")
added(IT, second_plus_pp, "2番人気 + 2頭とも3着内の式のいちばん")

log("\n■ 2. 相手の人気(今の x。1点ずつ)")
for k in range(1, 8):
    run("{}番人気".format(k), IT, lambda it, k=k: [c for c in it["C"] if c["nk"] == k])

log("\n■ 3. 前の年までだけで作った式で(後押し・2頭とも3着内の式。境目も作った年の分から。モデルの確率を使う選び方は除く)")
ZP = Z[P["ia"]] + Z[P["ib"]]
kb = D["BP"].shape[1]
FIT = []
for yy in YS[1:]:
    tr = dates < yy + "0101"; th = tr[race_of]; tp = tr[race_of[P["ia"]]]
    b1 = TP.fit_win(D["BW"][th], Z[th], h["win"][th], sizes[tr]); b2 = TP.fit_pair(D["BP"][tp], ZP[tp], P["y"][tp], full=True)
    wv, qv = Z @ b1, Z @ b2[kb:]
    ppv = 1 / (1 + np.exp(-(D["BP"] @ b2[:kb] + ZP @ b2[kb:])))
    fc, xc = float(np.quantile(wv[th & m20], float(L.OSHI2["fav_q"]))), float(np.quantile(qv[th & m20], float(L.OSHI2["x_q"])))
    FIT += items(wv, qv, ppv, fc, xc, rmask=(dates >= yy + "0101") & (dates <= yy + "1231"))
del ZP
log("  x {}頭(2023〜2026年)".format(len(FIT)))
base = None
for nm, fn in RULES:
    if "モデル" in nm:
        continue
    r = run(nm, FIT, fn, base)
    if base is None:
        base = {g: v.copy() for g, v in r.items()}
log("\n■ 3b. 前の年までだけで作った式で、2番人気に1点足したとき")
added(FIT, second_plus_pp, "2番人気 + 2頭とも3着内の式のいちばん")
log("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

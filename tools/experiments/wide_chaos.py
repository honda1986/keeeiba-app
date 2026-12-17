"""荒れそうなレースで買い目を広げたら(2026-12-17。中央。tools/experiments/bet_by_chaos.py の続き)
  KEIBA_CACHE=/tmp/keiba_dataset.pkl python tools/experiments/wide_chaos.py
  荒れそう = 荒れ度 高(55%以上)。参考に 中(40〜55%)も出す。荒れ度・後押しはその年を除いて作った式(bet_by_chaos.py と同じ)。オッズ・払戻は確定
  馬の順(◎○▲△☆ = 上から5頭): 後押し込み(オッズ + 後押しの1着の強さ。2022年〜)・人気(2022年〜)・印(月ごとの確率。2024年〜)。
     どれも「1番人気を外した」順も見る(1番人気が来ないと見たレースなので)
  広げ方(結果を見る前に決めた。点数):
     単勝 ◎(1) / ◎○(2) / ◎○▲(3)
     馬単 ◎→○(1) / ◎→○▲(2) / ◎⇄○(2) / ◎○▲ボックス(6) / ◎○▲→◎○▲△☆(12)
     3連単 ◎→○→▲(1) / ◎→○▲→○▲△(4) / ◎○▲ボックス(6) / ◎○▲△ボックス(24) / ◎○▲→◎○▲△→◎○▲△☆(27)
     物差しに ワイド◎○▲ボックス(3) / 馬連◎○▲ボックス(3)・◎○▲△ボックス(6) / 3連複◎○▲△ボックス(4)・◎○▲△☆ボックス(10)・◎-○▲△☆(6)
  広げ方が多いので、いちばん良いものは偶然でも良く見える。2022〜2024年でいちばん良いものを選び、2025〜2026年で確かめる"""
import gc, gzip, json, os, pickle, sys, time
from collections import defaultdict
from itertools import permutations
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
import keiba_final as F
TYPES = ("単勝", "馬連", "ワイド", "馬単", "3連複", "3連単")
rng = np.random.default_rng(1)
t0 = time.time()

races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
D = TP.build(rows, races, log=lambda *a: None)
del rows; gc.collect()
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h, sizes = D["H"], D["sizes"]; st = np.concatenate([[0], np.cumsum(sizes)[:-1]])

# 荒れ度(bet_by_chaos.py と同じ)
X, Y, YR, G = [], [], [], []
for g, (s0, n) in enumerate(zip(st, sizes)):
    res = D["info"][D["rid"][g]]["result"]
    od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
    us = h["u"][s0:s0 + n].astype(int)
    x = F.chaos_push_x(od, {int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}, {int(u): float(v) for u, v in zip(us, q[s0:s0 + n])})
    if not x:
        continue
    fav = sorted(od, key=lambda u: (od[u], u))[0]
    X.append(x); Y.append(int(fav not in res["order"][:3])); YR.append(D["year"][g]); G.append(g)
X, Y, YR = np.array(X), np.array(Y, float), np.array(YR)
cv = np.zeros(len(Y))
for yy in sorted(set(YR)):
    tr, te = YR != yy, YR == yy
    m_, s_ = X[tr].mean(0), X[tr].std(0) + 1e-9
    w2 = F.fit_logit((X[tr] - m_) / s_, Y[tr])
    cv[te] = 1 / (1 + np.exp(-(w2[0] + ((X[te] - m_) / s_) @ w2[1:])))
CH = {G[i]: cv[i] for i in range(len(G))}
lvl = lambda p: "高" if p >= .55 else "中" if p >= .4 else "低"


def form(a, b, c=None):
    """フォーメーション(1着 a・2着 b・3着 c の中から、同じ馬を除く)"""
    if c is None:
        return [(x, y) for x in a for y in b if x != y]
    return [(x, y, z) for x in a for y in b for z in c if len({x, y, z}) == 3]


def box(us, k):
    return list(permutations(us, k))


def ubox(us, k):
    return sorted({tuple(sorted(c)) for c in permutations(us, k)})


V = {
    "単勝 ◎": lambda r: [("単勝", (r[0],))],
    "単勝 ◎○": lambda r: [("単勝", (x,)) for x in r[:2]],
    "単勝 ◎○▲": lambda r: [("単勝", (x,)) for x in r[:3]],
    "馬単 ◎→○": lambda r: [("馬単", (r[0], r[1]))],
    "馬単 ◎→○▲": lambda r: [("馬単", c) for c in form(r[:1], r[1:3])],
    "馬単 ◎⇄○": lambda r: [("馬単", c) for c in box(r[:2], 2)],
    "馬単 ◎○▲ボックス": lambda r: [("馬単", c) for c in box(r[:3], 2)],
    "馬単 ◎○▲→◎○▲△☆": lambda r: [("馬単", c) for c in form(r[:3], r[:5])],
    "3連単 ◎→○→▲": lambda r: [("3連単", (r[0], r[1], r[2]))],
    "3連単 ◎→○▲→○▲△": lambda r: [("3連単", c) for c in form(r[:1], r[1:3], r[1:4])],
    "3連単 ◎○▲ボックス": lambda r: [("3連単", c) for c in box(r[:3], 3)],
    "3連単 ◎○▲△ボックス": lambda r: [("3連単", c) for c in box(r[:4], 3)],
    "3連単 ◎○▲→◎○▲△→◎○▲△☆": lambda r: [("3連単", c) for c in form(r[:3], r[:4], r[:5])],
    "ワイド ◎○▲ボックス": lambda r: [("ワイド", c) for c in ubox(r[:3], 2)],
    "馬連 ◎○▲ボックス": lambda r: [("馬連", c) for c in ubox(r[:3], 2)],
    "馬連 ◎○▲△ボックス": lambda r: [("馬連", c) for c in ubox(r[:4], 2)],
    "3連複 ◎○▲△ボックス": lambda r: [("3連複", c) for c in ubox(r[:4], 3)],
    "3連複 ◎○▲△☆ボックス": lambda r: [("3連複", c) for c in ubox(r[:5], 3)],
    "3連複 ◎-○▲△☆": lambda r: [("3連複", (r[0],) + c) for c in ubox(r[1:5], 2)],
}
key = lambda typ, c: "-".join(str(x) for x in (c if typ in ("馬単", "3連単") else sorted(c)))
wf = json.load(gzip.open(os.path.join(HERE, "..", "..", "keiba", "model_wf.json.gz")))["probs"]
wb = D["win_base"]
R = defaultdict(list)          # (選び方, 荒れ度, 広げ方) -> [(年, 払戻, 点数)]
nr = defaultdict(int)
for g, (s0, n) in enumerate(zip(st, sizes)):
    if g not in CH or lvl(CH[g]) == "低":
        continue
    rid = D["rid"][g]; rc = D["info"][rid]; res = rc["result"]; pay = res.get("payout") or {}
    if not all(pay.get(k) for k in TYPES):
        continue
    od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
    if len(od) < 7:
        continue
    us = [int(u) for u in h["u"][s0:s0 + n]]
    fav = sorted(od, key=lambda u: (od[u], u))[0]
    picks = {"人気": sorted(od, key=lambda u: (od[u], u))}
    sc = np.column_stack([h["logq"][s0:s0 + n], h["logq"][s0:s0 + n] ** 2, h["zq"][s0:s0 + n], h["zt"][s0:s0 + n],
                          h["zw"][s0:s0 + n]]) @ wb + w[s0:s0 + n]
    picks["後押し込み"] = [us[i] for i in np.argsort(-sc, kind="stable")]
    pr = None
    if rid in wf:
        pr = {int(u): p for u, p in wf[rid].items()}
    elif D["date"][g] >= "20261003":
        pr = {x["umaban"]: x["p3"] for x in ((rc.get("pred") or {}).get("horses") or []) if x.get("p3") is not None}
    if pr and D["date"][g] >= "20240101":
        ng = {x["umaban"] for x in ((rc.get("pred") or {}).get("horses") or []) if x.get("axis_ng")}
        hs = [u for u in sorted(pr, key=lambda u: (-pr[u], u)) if u in od]
        ax = [u for u in hs if u not in ng]
        if len(hs) >= 7 and len(ax) >= 2:
            picks["印"] = ax[:2] + [u for u in hs if u not in ax[:2]]
    for nm in list(picks):
        picks[nm + "(1番人気を外す)"] = [u for u in picks[nm] if u != fav]
    lv = lvl(CH[g])
    for nm, pk in picks.items():
        nr[(nm, lv)] += 1
        for vn, fn in V.items():
            bs = fn(pk)
            R[(nm, lv, vn)].append((D["year"][g], sum((pay.get(t) or {}).get(key(t, c), 0) for t, c in bs), len(bs)))
print("レース: " + " / ".join("{} {} {}R".format(k[0], k[1], v) for k, v in sorted(nr.items()) if "外す" not in k[0]), flush=True)


def roi(xs):
    s = sum(x[2] for x in xs)
    return 100 * sum(x[1] for x in xs) / (100 * s) if s else float("nan")


def boot(xs, k=2000):
    p = np.array([x[1] for x in xs], float); c = np.array([x[2] for x in xs], float)
    idx = rng.integers(0, len(p), (k, len(p)))
    v = p[idx].sum(1) / (100 * c[idx].sum(1)) * 100
    return np.percentile(v, [5, 95])


METHODS = ("後押し込み", "後押し込み(1番人気を外す)", "人気", "人気(1番人気を外す)", "印", "印(1番人気を外す)")
for nm in METHODS:
    xs0 = R[(nm, "高", "単勝 ◎")]
    if not xs0:
        continue
    yrs = sorted({x[0] for x in xs0})
    print("\n■ {}(荒れ度 高 {}R・{}〜{}年。1点100円)  回収率 [年ごと] 90%の幅 / 的中したレース / 荒れ度 中".format(nm, len(xs0), yrs[0], yrs[-1]))
    for vn in V:
        xs = R[(nm, "高", vn)]; xm = R[(nm, "中", vn)]
        lo, hi = boot(xs)
        print("  {:30s} {:3d}点 {:6.1f}% [{}] {:4.0f}〜{:4.0f}% / {:5.1%} / 中 {:6.1f}%".format(
            vn, xs[0][2], roi(xs), " ".join("{:4.0f}".format(roi([x for x in xs if x[0] == y])) for y in yrs), lo, hi,
            np.mean([x[1] > 0 for x in xs]), roi(xm)))

print("\n■ 2022〜2024年でいちばん良い広げ方を選び、2025〜2026年で確かめる(荒れ度 高。印は2024年で選ぶ)")
for nm in METHODS:
    cand = [(roi([x for x in R[(nm, "高", vn)] if x[0] <= "2024"]), vn) for vn in V if R[(nm, "高", vn)]]
    if not cand:
        continue
    cand.sort(reverse=True)
    for r0, vn in cand[:3]:
        print("  {:22s} {:30s} 選んだ期間 {:6.1f}% → 2025〜2026年 {:6.1f}%".format(
            nm, vn, r0, roi([x for x in R[(nm, "高", vn)] if x[0] >= "2025"])))
print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

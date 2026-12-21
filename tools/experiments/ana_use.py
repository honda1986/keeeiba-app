"""穴狙いはできるか(中央 2022〜2026年。後押しはその年を除いて作った式。払戻・人気・オッズは確定。2026-12-21)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/ana_use.py

これまでの穴狙い(荒れ度の高いレースの人気薄 59〜84%・荒れそうなレースで買い目を広げる 60〜80%・単勝馬単3連単 82〜85%・
推定オッズ 75%・押の20〜50倍 単勝 84〜93%)はどれも 100% に届いていない。ここでは、残っている形を先に決めて確かめる。
  まず中身: 人気の帯ごとの単勝・複勝の回収率(人気薄ほど買われすぎているか)と、今の後押しの買い目の配当の形
先に決めた候補(これ以外は数えない。中穴 = 単勝10倍より上〜20倍以下):
  1 単勝・複勝 濃い 中穴 / 2 単勝・複勝 両方(濃い かつ 1着の式も上1割) 中穴
  3 後押しの買い目のレース(1番人気の後押しが下2割・1番人気 2.0倍より上)で: x の単勝・複勝 / x→2番人気・2番人気→x の馬単(2点) /
    1番人気を外す 3連複 x-2番人気-3番人気 / ワイド x-3番人気
  4 1番人気がレーティング1位で 2.0倍以下(1番人気が買われすぎのレース。elo_use.py。2023〜2026年だけ)の 4〜6番人気 単勝・複勝
入れる決まり(「押」の使い方の実験と同じ): 合計で回収率 100%以上・どの年も 90%以上・大きい払戻3つを除いても 100%以上・300点以上。
  多くの候補を並べるので、1つだけ当てはまっても偶然のことがある。満たしても、まず記録だけ(発走前のオッズで確かめてから)"""
import os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
YS = ("2022", "2023", "2024", "2025", "2026")
K = 64
t0 = time.time()
races = T.load_races()
R, N, ELO = defaultdict(lambda: 1500.0), defaultdict(int), {}          # レーティング(elo_use.py と同じ)
for d, rc in sorted(races, key=lambda x: (x[0], x[1]["id"])):
    if rc.get("center") != "jra":
        continue
    hm = {h["umaban"]: h.get("horse_id") for h in rc.get("horses") or [] if h.get("horse_id")}
    for u, hid in hm.items():
        ELO[(rc["id"], int(u))] = (R[hid], N[hid])
    order = [hm[u] for u in (rc.get("result") or {}).get("order") or [] if u in hm]
    n = len(order)
    if n < 2:
        continue
    r = np.array([R[x] for x in order])
    E = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400)); np.fill_diagonal(E, 0)
    delta = K / (n - 1) * (np.triu(np.ones((n, n)), 1) - E).sum(axis=1)
    for i, x in enumerate(order):
        R[x] += delta[i]; N[x] += 1
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
D = TP.build(rows, races, log=lambda *a: None)
del rows, races
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h = D["H"]; sizes = D["sizes"]; odds = h["odds"]; U = h["u"].astype(int)
st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
m20 = odds <= 20
X2 = np.quantile(q[m20], 0.95); W9 = np.quantile(w[m20], 0.9); W2 = np.quantile(w[m20], 0.2)
print("中央 {}R ({:.0f}分)".format(len(sizes), (time.time() - t0) / 60), flush=True)

BETS = defaultdict(list)            # 候補 -> [(年, 払戻/100円)]
POP = defaultdict(list)             # 人気の帯 -> [(年, 単勝, 複勝)]
OSHI = []                           # 今の後押しの買い目 [(x のオッズ, 馬連の払戻, ワイドの払戻)]


def bet(name, y, pay):
    BETS[name].append((y, pay))


def key(*us):
    return "-".join(str(x) for x in sorted(us))


for g, (s0, n) in enumerate(zip(st, sizes)):
    y = D["year"][g]; rid = D["rid"][g]; res = D["info"][rid]["result"]; pay = res.get("payout") or {}
    tan, fuku, wide, umaren, umatan, trio = (pay.get(k) for k in ("単勝", "複勝", "ワイド", "馬連", "馬単", "3連複"))
    if not tan or not fuku:
        continue
    us = [int(x) for x in U[s0:s0 + n]]; od = odds[s0:s0 + n]
    O = dict(zip(us, od.tolist())); PW = dict(zip(us, w[s0:s0 + n].tolist())); PQ = dict(zip(us, q[s0:s0 + n].tolist()))
    pop = sorted(us, key=lambda u: (O[u], u)); fav, fav2, fav3 = pop[0], pop[1], pop[2]; PR = {u: i + 1 for i, u in enumerate(pop)}
    T_ = lambda u: tan.get(str(u), 0) / 100
    F_ = lambda u: fuku.get(str(u), 0) / 100
    for u in us:
        p = PR[u]
        POP["1番人気" if p == 1 else "2〜3番人気" if p <= 3 else "4〜6番人気" if p <= 6 else "7〜9番人気" if p <= 9 else "10番人気以下"].append(
            (y, T_(u), F_(u)))
    koi = {u for u in us if O[u] <= 50 and PQ[u] >= X2}
    both = {u for u in koi if PW[u] >= W9}
    # 1・2 中穴
    for nm, S in (("濃い", koi), ("両方", both)):
        for u in S:
            if 10 < O[u] <= 20:
                bet("単勝 {} 中穴".format(nm), y, T_(u)); bet("複勝 {} 中穴".format(nm), y, F_(u))
    # 3 後押しの買い目のレース
    if PW[fav] <= W2 and O[fav] > 2.0:
        for u in sorted(u for u in koi if O[u] <= 20 and u != fav):
            mate = fav2 if u != fav2 else fav3
            bet("後押しのレース x 単勝", y, T_(u)); bet("後押しのレース x 複勝", y, F_(u))
            if umaren and wide:
                OSHI.append((O[u], umaren.get(key(u, mate), 0), wide.get(key(u, mate), 0)))
            if umatan:
                bet("後押しのレース 馬単 x⇔2番人気(2点)", y, (umatan.get("{}-{}".format(u, mate), 0) + umatan.get("{}-{}".format(mate, u), 0)) / 200)
            third = fav3 if u != fav3 and mate != fav3 else pop[3]
            if trio:
                bet("後押しのレース 3連複 x-2番人気-3番人気", y, trio.get(key(u, mate, third), 0) / 100)
            if wide:
                bet("後押しのレース ワイド x-3番人気", y, wide.get(key(u, third), 0) / 100)
    # 4 1番人気が買われすぎのレース(2023年から)
    if y >= "2023" and O[fav] <= 2.0:
        ok = [u for u in us if ELO.get((rid, u), (0, 0))[1] >= 3]
        if len(ok) >= 5 and fav in ok and max(ok, key=lambda u: (ELO[(rid, u)][0], -u)) == fav:
            for u in pop[3:6]:
                bet("4〜6番人気 単勝(1番人気が買われすぎのレース)", y, T_(u)); bet("4〜6番人気 複勝(1番人気が買われすぎのレース)", y, F_(u))

print("\n■ 人気の帯ごと(全部の馬。人気薄ほど買われすぎているか)")
for k in ("1番人気", "2〜3番人気", "4〜6番人気", "7〜9番人気", "10番人気以下"):
    v = POP[k]; yy = np.array([a[0] for a in v]); tt = np.array([a[1] for a in v]); ff = np.array([a[2] for a in v])
    print("  {:8s} {:6d}頭 単勝 {:5.1f}% [{}] 複勝 {:5.1f}%".format(k, len(v), 100 * tt.mean(),
          " ".join("{:3.0f}".format(100 * tt[yy == y].mean()) for y in YS), 100 * ff.mean()))
o = np.array(OSHI)
hit_u = o[o[:, 1] > 0, 1]; hit_w = o[o[:, 2] > 0, 2]
print("\n■ 今の後押しの買い目(x × 2番人気 の馬連+ワイド) {}回: x の単勝オッズ 真ん中 {:.1f}倍 / 馬連が当たったとき 真ん中 {:.0f}円(最大 {:.0f}円) / "
      "ワイドが当たったとき 真ん中 {:.0f}円".format(len(o), np.median(o[:, 0]), np.median(hit_u), hit_u.max(), np.median(hit_w)))

print("\n{:44s} {:>6s} {:>6s} {:>7s} {:>9s}  {}".format("候補", "点数", "的中", "回収率", "大3除く", "  ".join(YS)))
passed = []
for nm in BETS:
    v = BETS[nm]; yy = np.array([a for a, _ in v]); pp = np.array([b for _, b in v]); nb = len(pp)
    roi = 100 * pp.mean(); ex = 100 * (pp.sum() - np.sort(pp)[-3:].sum()) / nb
    yr = [100 * pp[yy == y].mean() for y in YS if (yy == y).any()]
    good = roi >= 100 and min(yr) >= 90 and ex >= 100 and nb >= 300
    passed += [nm] if good else []
    print("{:44s} {:6d} {:5.1%} {:6.1f}% {:7.1f}%  {}{}".format(nm, nb, (pp > 0).mean(), roi, ex,
          " ".join("{:4.0f}".format(100 * pp[yy == y].mean()) if (yy == y).any() else "   -" for y in YS), "  ◎" if good else ""))
print("\n入れる決まりを満たした候補:", passed or "なし")
print("かかった時間 {:.0f}分".format((time.time() - t0) / 60))

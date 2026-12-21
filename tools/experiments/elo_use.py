"""勝負した相手の強さ(対戦のレーティング)を、予想の材料ではなく別の使い方で活かせるか(2026-12-21)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/elo_use.py

opp_rating.py で、モデル・後押しの式に足すと当たり方は良くなるが回収率は下がった(強い相手に勝ってきた馬はオッズでも人気になる)。
ここでは「レーティングとオッズの食い違い」「1番人気の中身の確かめ」「今の買い目のふるい」に使えるかを見る。
  - レーティングは opp_rating.py と同じ(多頭数の Elo、K=64。2022〜2023年の先着の当たり方で選んだ値)。そのレースより前の結果だけ。
    データが 2022-01 からなので、2022年はレーティングが育っていない。**数えるのは 2023〜2026年の4年**(先に決めた)
  - 勝つ見込み(レーティング) = 10^(R/400) をレースの中で割合にしたもの(まだ走っていない馬は 1500)。
    市場の見込み = 1/単勝オッズ をレースの中で割合にしたもの。比 = レーティングの見込み / 市場の見込み
  - 「数えられる馬」= レーティングに使った走りが3つ以上。順位はレースの中の数えられる馬どうし(5頭以上いるレースだけ)
  - 払戻・人気・オッズは確定(発走前のオッズでは変わることがある。2026-11-14 の割安ワイドの教訓)
先に決めた候補(これ以外は数えない):
  A 割安(比が大きい馬。数えられる馬・単勝50倍以下): 比1.5以上 / 比2.0以上 / 比2.0以上かつ押(濃いか薄い) × 単勝・複勝
  B レーティング1位の人気で分ける: 1番人気 単勝 / 2〜3番人気 単勝・複勝 / 4番人気以下(50倍以下) 単勝・複勝
  C 1番人気がレーティング4位以下のレース: レーティング1位(1番人気でない)の単勝・複勝
  D ふるい: 後押しの買い目(濃い〈20倍以下〉× 2番人気 の馬連+ワイド)を、x のレーティング順位 3位以内 / 4位以下 で分ける。
            1番人気に押の単勝を、1番人気のレーティング順位 1位 / 2位以下 で分ける
入れる決まり(買い方 A〜C): 4年の合計で回収率 100%以上・どの年も 90%以上・大きい払戻3つを除いても 100%以上・300点以上。
  ふるい D: 残す側が全体より5ポイント以上高く、4年のうち3年以上で全体より高いこと。
  多くの候補を並べるので、1つだけ当てはまっても偶然のことがある"""
import os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
YS = ("2023", "2024", "2025", "2026")
K = 64
t0 = time.time()
races = T.load_races()

# ---------------------------------------------------------------- レーティング(opp_rating.py と同じ作り方)
R, N, ELO = defaultdict(lambda: 1500.0), defaultdict(int), {}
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
print("レーティング {}頭ぶん ({:.0f}秒)".format(len(ELO), time.time() - t0), flush=True)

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
FAVD = defaultdict(list)            # 1番人気のレーティング順位 -> [(年, 3着内, 単勝払戻)]
RATIO = defaultdict(list)           # 比の帯 -> [(年, 単勝払戻, 複勝払戻)](数えられる馬・50倍以下)


def bet(name, y, pay):
    BETS[name].append((y, pay))


def key(*us):
    return "-".join(str(x) for x in sorted(us))


for g, (s0, n) in enumerate(zip(st, sizes)):
    y = D["year"][g]
    if y not in YS:
        continue
    rid = D["rid"][g]; res = D["info"][rid]["result"]; pay = res.get("payout") or {}
    tan, fuku, wide, umaren = (pay.get(k) for k in ("単勝", "複勝", "ワイド", "馬連"))
    if not tan or not fuku:
        continue
    us = [int(x) for x in U[s0:s0 + n]]; od = odds[s0:s0 + n]; pw = w[s0:s0 + n]; pq = q[s0:s0 + n]
    O = dict(zip(us, od.tolist())); PW = dict(zip(us, pw.tolist())); PQ = dict(zip(us, pq.tolist()))
    pop = sorted(us, key=lambda u: (O[u], u)); fav, fav2 = pop[0], pop[1]; PR = {u: i + 1 for i, u in enumerate(pop)}
    RN = {u: ELO.get((rid, u), (1500.0, 0)) for u in us}
    s_e = {u: 10 ** (RN[u][0] / 400) for u in us}; tot_e = sum(s_e.values())
    inv = {u: 1 / O[u] for u in us}; tot_m = sum(inv.values())
    ratio = {u: (s_e[u] / tot_e) / (inv[u] / tot_m) for u in us}
    ok = [u for u in us if RN[u][1] >= 3]
    er = {u: i + 1 for i, u in enumerate(sorted(ok, key=lambda u: (-RN[u][0], u)))} if len(ok) >= 5 else {}
    koi = {u for u in us if O[u] <= 50 and PQ[u] >= X2}
    mk = koi | {u for u in us if O[u] <= 50 and PW[u] >= W9}
    T_ = lambda u: tan.get(str(u), 0) / 100
    F_ = lambda u: fuku.get(str(u), 0) / 100
    top3 = set(int(x) for x in (res.get("order") or [])[:3])
    # A 割安
    for u in ok:
        if O[u] > 50:
            continue
        rb = "2.0以上" if ratio[u] >= 2 else "1.5〜2.0" if ratio[u] >= 1.5 else "1.0〜1.5" if ratio[u] >= 1 else \
             "0.67〜1.0" if ratio[u] >= 0.67 else "0.67未満"
        RATIO[rb].append((y, T_(u), F_(u)))
        if ratio[u] >= 1.5:
            bet("A 単勝 比1.5以上", y, T_(u)); bet("A 複勝 比1.5以上", y, F_(u))
        if ratio[u] >= 2.0:
            bet("A 単勝 比2.0以上", y, T_(u)); bet("A 複勝 比2.0以上", y, F_(u))
            if u in mk:
                bet("A 単勝 比2.0以上かつ押", y, T_(u)); bet("A 複勝 比2.0以上かつ押", y, F_(u))
    if not er:
        continue
    e1 = min(er, key=er.get)
    # B レーティング1位の人気で分ける
    if PR[e1] == 1:
        bet("B 単勝 レーティング1位が1番人気", y, T_(e1))
    elif PR[e1] <= 3:
        bet("B 単勝 レーティング1位が2〜3番人気", y, T_(e1)); bet("B 複勝 レーティング1位が2〜3番人気", y, F_(e1))
    elif O[e1] <= 50:
        bet("B 単勝 レーティング1位が4番人気以下", y, T_(e1)); bet("B 複勝 レーティング1位が4番人気以下", y, F_(e1))
    # C 1番人気がレーティング4位以下
    if fav in er:
        FAVD["1位" if er[fav] == 1 else "2〜3位" if er[fav] <= 3 else "4位以下"].append((y, fav in top3, T_(fav)))
        if er[fav] >= 4 and e1 != fav and O[e1] <= 50:
            bet("C 単勝 1番人気が4位以下のレースのレーティング1位", y, T_(e1)); bet("C 複勝 1番人気が4位以下のレースのレーティング1位", y, F_(e1))
    # D ふるい
    if wide and umaren and PW[fav] <= W2 and O[fav] > 2.0:
        for u in sorted(u for u in koi if O[u] <= 20 and u != fav):
            mate = fav2 if u != fav2 else pop[2]; k = key(u, mate)
            p = (umaren.get(k, 0) + wide.get(k, 0)) / 200
            bet("D 後押しの買い目 全部", y, p)
            if u in er:
                bet("D 後押しの買い目 x がレーティング3位以内" if er[u] <= 3 else "D 後押しの買い目 x がレーティング4位以下", y, p)
    if fav in mk and O[fav] <= 50 and fav in er:
        bet("D 1番人気に押の単勝 全部(数えられる1番人気)", y, T_(fav))
        bet("D 1番人気に押の単勝 1番人気がレーティング1位" if er[fav] == 1 else "D 1番人気に押の単勝 1番人気がレーティング2位以下", y, T_(fav))


def summ(v):
    yy = np.array([a for a, _ in v]); pp = np.array([b for _, b in v]); nb = len(pp)
    roi = 100 * pp.mean(); ex = 100 * (pp.sum() - np.sort(pp)[-3:].sum()) / nb
    yr = [100 * pp[yy == y].mean() if (yy == y).any() else float("nan") for y in YS]
    return nb, (pp > 0).mean(), roi, ex, yr


print("\n{:44s} {:>6s} {:>6s} {:>7s} {:>9s}  {}".format("候補", "点数", "的中", "回収率", "大3除く", "  ".join(YS)))
passed = []
for nm in sorted(BETS):
    nb, hit, roi, ex, yr = summ(BETS[nm])
    good = nm[0] in "ABC" and roi >= 100 and min(yr) >= 90 and ex >= 100 and nb >= 300
    passed += [nm] if good else []
    print("{:44s} {:6d} {:5.1%} {:6.1f}% {:7.1f}%  {}{}".format(nm, nb, hit, roi, ex, " ".join("{:4.0f}".format(x) for x in yr), "  ◎" if good else ""))
for whole, parts in (("D 後押しの買い目 全部", ("D 後押しの買い目 x がレーティング3位以内", "D 後押しの買い目 x がレーティング4位以下")),
                     ("D 1番人気に押の単勝 全部(数えられる1番人気)", ("D 1番人気に押の単勝 1番人気がレーティング1位", "D 1番人気に押の単勝 1番人気がレーティング2位以下"))):
    if whole not in BETS:
        continue
    _, _, r0, _, y0 = summ(BETS[whole])
    for p in parts:
        if p in BETS:
            _, _, r1, _, y1 = summ(BETS[p])
            if r1 >= r0 + 5 and sum(a > b for a, b in zip(y1, y0)) >= 3:
                passed.append(p + "(ふるい)")
print("\n入れる決まりを満たした候補:", passed or "なし")

print("\n■ 比の帯ごと(数えられる馬・単勝50倍以下。どれだけオッズとずれると効くか。先に決めた候補ではなく、中身を見るだけ)")
for rb in ("0.67未満", "0.67〜1.0", "1.0〜1.5", "1.5〜2.0", "2.0以上"):
    v = RATIO.get(rb) or []
    if v:
        yy = np.array([a[0] for a in v]); tt = np.array([a[1] for a in v]); ff = np.array([a[2] for a in v])
        print("  比 {:9s} {:6d}頭 単勝 {:6.1f}% [{}] 複勝 {:6.1f}%".format(rb, len(v), 100 * tt.mean(),
              " ".join("{:4.0f}".format(100 * tt[yy == y].mean()) for y in YS), 100 * ff.mean()))
print("\n■ 1番人気のレーティング順位ごと(1番人気の3着内率・単勝。中身を見るだけ)")
for k in ("1位", "2〜3位", "4位以下"):
    v = FAVD.get(k) or []
    if v:
        yy = np.array([a[0] for a in v]); t3 = np.array([a[1] for a in v], float); tt = np.array([a[2] for a in v])
        print("  {:6s} {:5d}R 3着内 {:5.1%} [{}] 単勝 {:6.1f}% [{}]".format(k, len(v), t3.mean(),
              " ".join("{:4.0%}".format(t3[yy == y].mean()) for y in YS), 100 * tt.mean(),
              " ".join("{:4.0f}".format(100 * tt[yy == y].mean()) for y in YS)))
print("かかった時間 {:.0f}分".format((time.time() - t0) / 60))

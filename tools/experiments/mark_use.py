"""「押」のマーク(濃い・薄い)をもっとうまく使えるか(中央 2022〜2026年。後押しはその年を除いて作った式。払戻・人気・オッズは確定)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/mark_use.py

マークはアプリと同じ: 濃い = 後押し(2頭とも3着内の式。push2)が上5%、薄い = 後押し(1着の式。push)が上1割で濃いでない、
単勝50倍以下の馬だけ(境目は単勝20倍以下の馬の中の分位。アプリの cuts と同じ作り方)。「両方」= 濃い かつ 1着の式も上1割。

先に決めた候補(これ以外は数えない)と、入れる決まり:
  単勝・複勝: 濃い / 薄い / 両方 / 濃いか薄い × 単勝 ≦20倍・20〜50倍
  2頭: 押同士 ワイド・馬連 / 押 × 1番人気 ワイド・馬連(全部のレース・1番人気の後押しが弱いレース)/ 押 × 2番人気 ワイド・馬連
  後押しの買い目(今: 1番人気の後押しが下2割・1番人気 2.0倍より上で、濃い〈20倍以下〉× 2番人気 の馬連+ワイド)と、x を広げたもの
    (薄いも・50倍まで)
  3連複: 押 × 1番人気 × 2番人気 / 押 × 押 × 1番人気
  レースで分ける: 1番人気の後押しが弱いレースの押の単勝・複勝 / 1番人気に押があるときの1番人気の単勝・複勝
  入れる決まり: 5年の合計で回収率 100%以上・どの年も 90%以上・大きい払戻3つを除いても 100%以上・300点以上。
  多くの候補を並べるので、1つだけ当てはまっても偶然のことがある(後押しの買い目の 3点 112% と比べる)"""
import os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
YS = ("2022", "2023", "2024", "2025", "2026")
t0 = time.time()
races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
D = TP.build(rows, races, log=lambda *a: None)
del rows, races
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h = D["H"]; sizes = D["sizes"]; odds = h["odds"]; U = h["u"].astype(int)
st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
m20 = odds <= 20
X2 = np.quantile(q[m20], 0.95); W9 = np.quantile(w[m20], 0.9); W2 = np.quantile(w[m20], 0.2)
print("中央 {}R・{}頭 ({:.0f}分)  境目 濃い push2≧{:.3f} 薄い push≧{:.3f} 弱い push≦{:.3f}".format(
    len(sizes), len(U), (time.time() - t0) / 60, X2, W9, W2), flush=True)

BETS = defaultdict(list)            # 候補 -> [(年, 払戻/100円)]


def bet(name, y, pay):
    BETS[name].append((y, pay))


def key(*us):
    return "-".join(str(x) for x in sorted(us))


for g, (s0, n) in enumerate(zip(st, sizes)):
    y = D["year"][g]; res = D["info"][D["rid"][g]]["result"]; pay = res.get("payout") or {}
    us = U[s0:s0 + n]; od = odds[s0:s0 + n]; pw = w[s0:s0 + n]; pq = q[s0:s0 + n]
    rank = np.argsort(od, kind="stable"); fav, fav2 = int(us[rank[0]]), int(us[rank[1]])
    O = dict(zip(us.tolist(), od.tolist())); PW = dict(zip(us.tolist(), pw.tolist())); PQ = dict(zip(us.tolist(), pq.tolist()))
    koi = {u for u in O if O[u] <= 50 and PQ[u] >= X2}
    usui = {u for u in O if O[u] <= 50 and PW[u] >= W9 and u not in koi}
    both = {u for u in koi if PW[u] >= W9}
    mk = koi | usui
    weak_fav = PW[fav] <= W2
    tan, fuku, wide, umaren, trio = (pay.get(k) for k in ("単勝", "複勝", "ワイド", "馬連", "3連複"))
    # 単勝・複勝
    for nm, S in (("濃い", koi), ("薄い", usui), ("両方", both), ("濃いか薄い", mk)):
        for u in S:
            band = "≦20倍" if O[u] <= 20 else "20〜50倍"
            if tan:
                bet("単勝 {} {}".format(nm, band), y, tan.get(str(u), 0) / 100)
            if fuku:
                bet("複勝 {} {}".format(nm, band), y, fuku.get(str(u), 0) / 100)
    if tan and fuku:
        if weak_fav:
            for u in mk - {fav}:
                bet("単勝 押(1番人気の後押しが弱いレース)", y, tan.get(str(u), 0) / 100)
                bet("複勝 押(1番人気の後押しが弱いレース)", y, fuku.get(str(u), 0) / 100)
        if fav in mk:
            bet("単勝 1番人気に押があるとき", y, tan.get(str(fav), 0) / 100)
            bet("複勝 1番人気に押があるとき", y, fuku.get(str(fav), 0) / 100)
    # 2頭
    if wide and umaren:
        ml = sorted(mk)
        for i in range(len(ml)):
            for j in range(i + 1, len(ml)):
                k = key(ml[i], ml[j])
                bet("ワイド 押×押", y, wide.get(k, 0) / 100); bet("馬連 押×押", y, umaren.get(k, 0) / 100)
        for u in mk - {fav}:
            k = key(u, fav)
            bet("ワイド 押×1番人気", y, wide.get(k, 0) / 100); bet("馬連 押×1番人気", y, umaren.get(k, 0) / 100)
            if weak_fav:
                bet("ワイド 押×1番人気(1番人気が弱い)", y, wide.get(k, 0) / 100); bet("馬連 押×1番人気(1番人気が弱い)", y, umaren.get(k, 0) / 100)
        for u in mk - {fav, fav2}:
            k = key(u, fav2)
            bet("ワイド 押×2番人気", y, wide.get(k, 0) / 100); bet("馬連 押×2番人気", y, umaren.get(k, 0) / 100)
        # 後押しの買い目(今)と広げたもの: 1番人気の後押しが下2割・1番人気 2.0倍より上。相手は2番人気(x が2番人気なら3番人気)
        if weak_fav and O[fav] > 2.0:
            for nm, S in (("今: 濃い≦20倍", {u for u in koi if O[u] <= 20}), ("薄いも≦20倍", {u for u in mk if O[u] <= 20}),
                          ("濃い≦50倍", koi), ("濃いか薄い≦50倍", mk)):
                for u in S - {fav}:
                    mate = fav2 if u != fav2 else int(us[rank[2]])
                    k = key(u, mate)
                    bet("後押しの買い目 {} 馬連+ワイド".format(nm), y, (umaren.get(k, 0) + wide.get(k, 0)) / 200)
    # 3連複
    if trio:
        for u in mk - {fav, fav2}:
            bet("3連複 押×1番人気×2番人気", y, trio.get(key(u, fav, fav2), 0) / 100)
        ml = sorted(mk - {fav})
        for i in range(len(ml)):
            for j in range(i + 1, len(ml)):
                bet("3連複 押×押×1番人気", y, trio.get(key(ml[i], ml[j], fav), 0) / 100)

print("\n{:40s} {:>6s} {:>6s} {:>7s} {:>9s}  {}".format("候補", "点数", "的中", "回収率", "大3除く", "  ".join(YS)))
ok = []
for nm, v in BETS.items():
    yy = np.array([a for a, _ in v]); pp = np.array([b for _, b in v]); nb = len(pp)
    roi = 100 * pp.mean(); ex = 100 * (pp.sum() - np.sort(pp)[-3:].sum()) / nb
    yr = [100 * pp[yy == y].mean() if (yy == y).any() else float("nan") for y in YS]
    good = roi >= 100 and min(yr) >= 90 and ex >= 100 and nb >= 300
    ok += [nm] if good else []
    print("{:40s} {:6d} {:5.1%} {:6.1f}% {:7.1f}%  {}{}".format(nm, nb, (pp > 0).mean(), roi, ex, " ".join("{:4.0f}".format(x) for x in yr), "  ◎" if good else ""))
print("\n入れる決まりを満たした候補:", ok or "なし")

# 後から見たもの(先に決めた候補ではない。満たした「1番人気に押があるとき」の中身を分けて見るだけ)
print("\n■ 後から: 1番人気に押があるときの中身(単勝・複勝)と、物差しの1番人気全部")
FAV = defaultdict(list)
for g, (s0, n) in enumerate(zip(st, sizes)):
    y = D["year"][g]; pay = D["info"][D["rid"][g]]["result"].get("payout") or {}
    tan, fuku = pay.get("単勝"), pay.get("複勝")
    if not tan or not fuku:
        continue
    us = U[s0:s0 + n]; od = odds[s0:s0 + n]; j = int(np.argmin(od)); u = int(us[j]); o = od[j]
    lv = "濃い" if q[s0 + j] >= X2 else "薄い" if w[s0 + j] >= W9 else "-"
    t, f = tan.get(str(u), 0) / 100, fuku.get(str(u), 0) / 100
    FAV["1番人気 全部"].append((y, t, f, o))
    if lv != "-":
        FAV["1番人気に押 " + lv].append((y, t, f, o))
        FAV["1番人気に押 " + ("2.0倍以下" if o <= 2.0 else "2.0倍より上")].append((y, t, f, o))
    if lv == "-" and w[s0 + j] <= W2:
        FAV["1番人気の後押しが弱い"].append((y, t, f, o))
for nm, v in FAV.items():
    yy = np.array([a[0] for a in v]); tt = np.array([a[1] for a in v]); ff = np.array([a[2] for a in v]); oo = np.array([a[3] for a in v])
    print("{:24s} {:6d}R 単勝 {:5.1%} {:6.1f}% [{}] 複勝 {:6.1f}% オッズ中央 {:.1f}".format(
        nm, len(tt), (tt > 0).mean(), 100 * tt.mean(), " ".join("{:4.0f}".format(100 * tt[yy == y].mean()) for y in YS), 100 * ff.mean(), np.median(oo)))
print("かかった時間 {:.0f}分".format((time.time() - t0) / 60))

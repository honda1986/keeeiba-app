"""後押し込みの馬のレーティングは、何を土台にすると強い順に並ぶか(中央 2022〜2026年。2026-12-22)
  KEIBA_CACHE=/path/to/cache.pkl EST=/path/to/est.npz RATE=/path/to/rate.npz python tools/experiments/horse_rating.py
  EST … pre_mate.py が作る、その年を除いて学んだモデルの3着内の確率(馬体重・馬場なし)
  RATE … この道具が作る馬ごとの表(1回目は2分ほど。2回目からは数秒)
レースの中の1着の見込み p を条件つきロジットで作り(その年を除いて重みを決める。材料が少ないので重みは縮めない)、
レーティング = 50 + 10 × log2(p ÷ そのレースの p の幾何平均)(平均的な馬が 50、10点ちがうと勝つ見込みが2倍)。
土台: オッズなし = モデルの3着内の確率(前日から出せる) / オッズあり = 単勝・3連複・ワイドのオッズ(keiba_push.win_probs と同じ BW)。
それぞれ 後押し(1着の式)を足す・足さない形を比べる。
見るもの: 1着馬の対数尤度(1レースあたり。0 に近いほど良い)、1位の馬の勝率・3着内率・単勝の回収率、レーティングの帯ごとの成績
結果(README「馬のレーティング」): 後押しを足すと、オッズありは5年とも、オッズなしは4年で少し良くなる(2022年は同じ)。アプリには「オッズなし + 後押し」を出す(RATE の重み)"""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_push as TP
YS = ("2022", "2023", "2024", "2025", "2026")


def table():
    """馬ごとの表を作って RATE に残す"""
    import train_model as T
    races = T.load_races(); rows = pickle.load(open(T.CACHE, "rb"))[1]
    D = TP.build(rows, races, log=lambda *a: None); del rows, races
    w = TP.loyo(D, log=lambda *a: None)[0]; h = D["H"]; U = h["u"].astype(int); sizes = D["sizes"]
    pos = np.full(len(U), 99); tan = np.zeros(len(U)); fuku = np.zeros(len(U)); j = 0
    for rid, n in zip(D["rid"], sizes):
        res = D["info"][rid]["result"]; pay = res.get("payout") or {}; o = {u: i + 1 for i, u in enumerate(res["order"])}
        for j in range(j, j + n):
            pos[j] = o.get(U[j], 99); tan[j] = (pay.get("単勝") or {}).get(str(U[j]), 0); fuku[j] = (pay.get("複勝") or {}).get(str(U[j]), 0)
        j += 1
    p3 = np.load(os.environ["EST"])["p3"]; assert len(p3) == len(U)
    np.savez(os.environ["RATE"], BW=D["BW"], w=w, win=h["win"], odds=h["odds"], sizes=sizes, hyear=D["hyear"], year=D["year"], pos=pos, tan=tan, fuku=fuku, p3=p3)


if not os.path.exists(os.environ["RATE"]):
    table()
d = np.load(os.environ["RATE"]); BW, w, win, odds, sizes, yr, ry, pos, tan, fuku, p3 = (d[k] for k in ("BW", "w", "win", "odds", "sizes", "hyear", "year", "pos", "tan", "fuku", "p3"))
st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); per = lambda v: np.repeat(v, sizes); W = win == 1
p3 = np.clip(np.round(p3 * 3 / per(np.add.reduceat(p3, st)), 3), 1e-3, 0.99)           # アプリの p3 と同じ(合計3・小数3桁)
lm = np.log(p3 / (1 - p3))
fit = lambda X, m, y: TP.fit_win(X[m], X[m][:, :0], win[m], sizes[y], full=True)


def loyo(X):
    """その年を除いて重みを決めた、レースの中の1着の見込み(log)"""
    s = np.zeros(len(w))
    for Y in YS:
        s[yr == Y] = X[yr == Y] @ fit(X, yr != Y, ry != Y)
    s -= per(np.maximum.reduceat(s, st))
    return s - per(np.log(np.add.reduceat(np.exp(s), st)))


FORMS = {"オッズなし 後押しなし": np.column_stack([lm, lm ** 2]), "オッズなし + 後押し": np.column_stack([lm, lm ** 2, w]),
         "オッズあり 後押しなし": BW, "オッズあり + 後押し": np.column_stack([BW, w]), "オッズあり + 後押し + モデル": np.column_stack([BW, w, lm])}
print("中央 {}R・{}頭".format(len(sizes), len(w))); LP = {}
for nm, X in FORMS.items():
    lp = LP[nm] = loyo(X); top = np.array([s0 + int(np.argmax(lp[s0:s0 + n])) for s0, n in zip(st, sizes)])
    print("{:16s} 対数尤度 {:.4f} | 1位 勝率 {:.1%} 3着内 {:.1%} 単勝 {:.1f}% 複勝 {:.1f}% | 年ごとの対数尤度 {} | 全部の年の重み {}".format(nm, lp[W].mean(), (pos[top] == 1).mean(),
          (pos[top] <= 3).mean(), tan[top].mean(), fuku[top].mean(), " ".join("{:.4f}".format(lp[W & (yr == Y)].mean()) for Y in YS),
          " ".join("{:.4f}".format(v) for v in fit(X, yr != "", ry != ""))))
R = {}
for nm in ("オッズなし 後押しなし", "オッズなし + 後押し", "オッズあり + 後押し"):
    lp = LP[nm]; r = R[nm] = 50 + 10 * (lp - per(np.add.reduceat(lp, st) / sizes)) / np.log(2)
    print("\n■ {}(1・5・50・95・99% = {}、レースの1位の 5・50・95% = {})".format(nm, np.percentile(r, (1, 5, 50, 95, 99)).round(), np.percentile(np.maximum.reduceat(r, st), (5, 50, 95)).round()))
    for a, b in ((90, 999), (80, 90), (70, 80), (60, 70), (50, 60), (40, 50), (-999, 40)):
        m = (r >= a) & (r < b)
        print("  {:>3s}〜{:3s} {:6d}頭 勝率 {:5.1%}(見込み {:5.1%}) 3着内 {:5.1%} 単勝 {:5.1f}% 複勝 {:5.1f}%".format(str(a) if a > 0 else "", str(b) if b < 999 else "",
              m.sum(), (pos[m] == 1).mean(), np.exp(lp[m]).mean(), (pos[m] <= 3).mean(), tan[m].mean(), fuku[m].mean()))
r = R["オッズなし + 後押し"]; s = np.array([np.sort(r[a:a + n])[::-1][:2] for a, n in zip(st, sizes)]); top = np.array([a + int(np.argmax(r[a:a + n])) for a, n in zip(st, sizes)])
print("\n■ オッズなし + 後押し: 1位と2位の差ごとの、1位の馬の成績")
for a, b in ((0, 3), (3, 6), (6, 10), (10, 15), (15, 99)):
    m = (s[:, 0] - s[:, 1] >= a) & (s[:, 0] - s[:, 1] < b); t = top[m]
    print("  {}〜{}点 {}R 勝率 {:.1%} 3着内 {:.1%} 単勝 {:.1f}% 複勝 {:.1f}%".format(a, b if b < 99 else "", m.sum(), (pos[t] == 1).mean(), (pos[t] <= 3).mean(), tan[t].mean(), fuku[t].mean()))
fav = np.array([a + int(np.argmin(odds[a:a + n])) for a, n in zip(st, sizes)])
print("\n■ 1番人気と比べる(確定オッズ)")
for nm, t in (("1番人気", fav), ("レーティング1位", top), ("1位 = 1番人気", top[top == fav]), ("1位が1番人気でない: 1位", top[top != fav]), ("1位が1番人気でない: 1番人気", fav[top != fav])):
    print("  {:20s} {}R 勝率 {:.1%} 3着内 {:.1%} 単勝 {:.1f}% 複勝 {:.1f}%".format(nm, len(t), (pos[t] == 1).mean(), (pos[t] <= 3).mean(), tan[t].mean(), fuku[t].mean()))
d = fit(FORMS["オッズなし + 後押し"], yr != "", ry != "")[2] * w * 10 / np.log(2); d -= per(np.add.reduceat(d, st) / sizes)
print("\n後押しの分の点数(レースの平均との差): " + " ".join("{}% {:+.1f}".format(q, np.percentile(d, q)) for q in (1, 5, 25, 50, 75, 95, 99)))

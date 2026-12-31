"""「馬券内には隣か2つ隣の馬番がよく来る」を確かめる(中央 2022〜2026年。2026-12-31)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/tonari.py      … 約1分半(ほとんどが材料の読み込み)
でたらめ = 走った馬番の中から3頭を同じ確率で選んだとき。オッズの見込み = 3連複の確定オッズから出した「2頭とも3着内」の確率(train_push の pt)を、レースごとに3組にそろえたもの。
幅はレースを引き直した 5〜95%。ワイドは確定の払戻。結果は README「隣か2つ隣の馬番」"""
import os, pickle, sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path[:0] = [os.path.join(HERE, ".."), ROOT]; os.chdir(ROOT)
import train_model as T, train_push as TP


@lru_cache(None)
def chance(us):
    """(隣がいる, 2つ隣がいる, どちらかがいる) の割合"""
    a = np.array(list(combinations(us, 3))); d = np.c_[a[:, 1] - a[:, 0], a[:, 2] - a[:, 1], a[:, 2] - a[:, 0]]
    return (d == 1).any(1).mean(), (d == 2).any(1).mean(), (d <= 2).any(1).mean()


def main():
    rows = pickle.load(open(T.CACHE, "rb"))[1]; D = TP.build(rows, T.load_races(), log=lambda *a: None); del rows
    h, p, sz = D["H"], D["P"], np.array(D["sizes"]); st = np.r_[0, np.cumsum(sz)[:-1]]; u = h["u"].astype(int); od = h["odds"]; N = len(sz); Y = np.array([int(y) for y in D["year"]]); R, G = [], defaultdict(list)
    for g, r in enumerate(D["rid"]):
        us = tuple(sorted(u[st[g]:st[g] + sz[g]].tolist())); top = [int(x) for x in D["info"][r]["result"]["order"][:3]]
        if len(top) == 3 and set(top) <= set(us):
            d = [abs(a - b) for a, b in combinations(top, 2)]; R.append((sz[g], Y[g], 1 in d, 2 in d, min(d) <= 2) + chance(us)); G[D["date"][g], D["info"][r]["venue"]].append((min(d) <= 2, R[-1][7]))
    R = np.array(R, float); print("■ 3着内に 隣・2つ隣・どちらか がいたレース(実際 / でたらめ)")
    for nm, A in [("全部", R)] + [(str(y), R[R[:, 1] == y]) for y in range(2022, 2027)] + [(f"{a}〜{b}頭", R[(R[:, 0] >= a) & (R[:, 0] <= b)]) for a, b in ((5, 9), (10, 12), (13, 15), (16, 16), (17, 18))]:
        print(f"  {nm:8s}{len(A):6d}R " + " | ".join(f"{A[:, i].mean():.1%} / {A[:, i + 3].mean():.1%} (z{(A[:, i].sum() - A[:, i + 3].sum()) / np.sqrt((A[:, i + 3] * (1 - A[:, i + 3])).sum()):+.1f})" for i in (2, 3, 4)))
    rg = np.random.default_rng(0); print("  312R だけ見たときの どちらか の幅", np.quantile([R[rg.integers(0, len(R), 312), 4].mean() for _ in range(4000)], [.05, .95]).round(3))
    E = [v for v in G.values() if len(v) >= 10]; print(f"  1日の場ごと(10R以上)の {len(E)}日のうち、全レースで該当した日 {sum(all(a for a, _ in v) for v in E)}日 / でたらめ {sum(np.prod([b for _, b in v]) for v in E):.1f}日")
    ia, ib = p["ia"], p["ib"]; gap = np.abs(u[ia] - u[ib]); y = np.array(p["y"], float); pay = np.nan_to_num(np.array(p["pay"], float)) * 100; pt = np.array(p["pt"], float); rp = np.repeat(np.arange(N), D["psz"]); py = Y[rp]
    kap = lambda e: e * (np.bincount(rp, y, N) / np.bincount(rp, e, N))[rp]; e0, e1 = kap(1 / (sz * (sz - 1.))[rp]), kap(pt); W = rg.multinomial(N, np.ones(N) / N, size=400).astype(float)

    def boot(m, a, b):
        a, b = np.bincount(rp[m], a[m], N), np.bincount(rp[m], b[m], N); r = (W @ a) / (W @ b); return a.sum() / b.sum(), np.quantile(r, .05), np.quantile(r, .95)
    one = np.ones(len(y)); print("■ 番号の差ごと: 2頭とも3着内に来た数 ÷ 見込み(でたらめ・オッズ)と、ワイドを全部買った回収率")
    for nm, m in [(str(k), gap == k) for k in range(1, 9)] + [("9以上", gap >= 9), ("2以下", gap <= 2), ("3以上", gap >= 3)]:
        print(f"  差{nm:4s}{m.sum():7d}組 でたらめ比 %.3f(%.3f〜%.3f) オッズ比 %.3f(%.3f〜%.3f) ワイド %.1f%%(%.0f〜%.0f)" % (boot(m, y, e0) + boot(m, y, e1) + boot(m, pay, one)), " ".join("%3.0f" % pay[m & (py == k)].mean() for k in range(2022, 2027)))
    rk = np.zeros(len(u), int); hon = np.zeros(len(u), bool)
    for g, r in enumerate(D["rid"]):
        s = slice(st[g], st[g] + sz[g]); rk[np.arange(st[g], st[g] + sz[g])[np.lexsort((u[s], od[s]))]] = np.arange(1, sz[g] + 1); hon[s] = u[s] == ((D["info"][r].get("pred") or {}).get("honmei") or -1)
    lo, hi = np.minimum(rk[ia], rk[ib]), np.maximum(rk[ia], rk[ib]); print("■ ワイドの回収率(隣 / 2つ隣 / ほか)")
    for nm, z in (("1番人気 ×", lo == 1), ("アプリの◎ ×", hon[ia] | hon[ib]), ("1〜5番人気どうし", hi <= 5), ("1〜8番人気どうし", hi <= 8)):
        print(f"  {nm:12s}" + " / ".join("%.1f%%(%.0f〜%.0f)" % boot(z & m, pay, one) for m in (gap == 1, gap == 2, gap >= 3)))


if __name__ == "__main__":
    main()

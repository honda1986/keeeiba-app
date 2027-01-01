"""「この馬は単勝が何倍以上なら買い」という線は役に立つか(2027-01-01。利用者の質問)。中央 2022〜2026年・確定オッズ・式はどれもその年を除いて作る。
  python tools/experiments/buy_line.py DIR        # DIR = top8.py join まで済んだ場所(sc.npz・top8.npz・pay.pkl)
線 = 1 ÷ オッズを使わない1着の確率(3着以内・1着以内のモデル + 後押し2つ + 狙い目の条件つきロジット)× 余裕 c。前日に出せる。
決まり(先に決めた): 余裕 c(1・1.2・1.5)× 馬の範囲(全部・押・狙)の9通りのうち、2022〜2024年の単勝の回収率がいちばん高い(300頭以上)ものを1つ選び、
2025・2026年でも合計100%以上で、線より下の同じ範囲の馬より良ければ「何倍以上」を出す。あわせて、オッズの帯ごとの成績(上限・下限が要るか)も見る"""
import os, pickle, sys
import numpy as np
S = sys.argv[1]; z = np.load(S + "/sc.npz"); t = np.load(S + "/top8.npz"); X, M, O, I, U = z["X"], z["M"], z["O"], z["I"], z["U"]; PG = t["PG"]; yr = np.array([d[:4] for d in z["date"]]); R, N = M.shape
pay = pickle.load(open(S + "/pay.pkl", "rb")); rid = z["rid"]; P = lambda g: pay[g] if isinstance(pay, list) else pay[str(rid[g])]
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); L3, L1 = lg(PG[..., 2]), lg(PG[..., 0]); F = np.stack([L3, L3 ** 2 / 10, L1, X[..., 5], X[..., 6], X[..., 7]], -1); F[~M] = 0
win = I[:, 0]; has = win >= 0; Y = np.zeros((R, N)); Y[np.flatnonzero(has), win[has]] = 1; run = M & np.isfinite(O) & (O > 1)


def soft(k, w):
    s = F[k] @ w; s[~run[k]] = -1e9; s -= s.max(1, keepdims=True); e = np.exp(s); return e / e.sum(1, keepdims=True)


def fit(k):
    w = np.zeros(F.shape[-1]); k = k & has & run[np.arange(R), np.maximum(win, 0)]; f, y = F[k], Y[k]
    for _ in range(25):
        p = soft(k, w); m = np.einsum("gi,gij->gj", p, f); g = np.einsum("gi,gij->j", y - p, f) - w; H = np.einsum("gi,gij,gik->jk", p, f, f) - m.T @ m + np.eye(len(w)); d = np.linalg.solve(H, g); w += d
        if abs(d).max() < 1e-7: break
    return w


p = np.zeros((R, N))
for y in sorted(set(yr)):
    k = yr == y; p[k] = soft(k, fit(~k))
line = 1 / np.clip(p, 1e-4, 1); pop = np.argsort(np.argsort(np.where(run, O, 1e9), 1), 1) + 1; u20 = run & (O <= 20)
cx, cw, hi, lo = np.quantile(X[..., 6][u20], .95), np.quantile(X[..., 5][u20], .9), np.quantile(X[..., 7][u20], .9), np.quantile(X[..., 7][u20], .2)
osu, nerai, weak = run & ((X[..., 6] >= cx) | (X[..., 5] >= cw)), run & (X[..., 7] >= hi), run & (X[..., 7] <= lo)
ret = np.where(Y > 0, O, 0) * 100; Yr = yr[:, None]; A, B = np.isin(Yr, ("2022", "2023", "2024")), np.isin(Yr, ("2025", "2026"))
f = lambda k: f"{k.sum():6d}頭 勝率{100 * Y[k].mean():5.1f}% 回収率{ret[k].mean():6.1f}%" if k.sum() else "     0頭"
ys = lambda k: "・".join(f"{ret[k & (Yr == y)].mean():.0f}" for y in sorted(set(yr)) if (k & (Yr == y)).any())
if __name__ == "__main__":
    k = run & (O <= 50); print("見込みと実際の勝率:", " / ".join(f"{a:.0%}〜 {p[q].mean():.1%}・{Y[q].mean():.1%}" for a, b in [(0, .03), (.03, .06), (.06, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1)] for q in [run & (p >= a) & (p < b)]))
    print("■ いまのオッズ ÷ 線(50倍以下)")
    for nm, g in (("全部", k), ("押", k & osu), ("狙", k & nerai)):
        for a, b in [(0, .5), (.5, .75), (.75, 1), (1, 1.2), (1.2, 1.5), (1.5, 2), (2, 99)]:
            q = g & (O / line >= a) & (O / line < b); print(nm, f"{a}〜{b}", f(q), ys(q))
    print("■ 決まり"); best = []
    for nm, g in (("全部", k), ("押", k & osu), ("狙", k & nerai)):
        for c in (1, 1.2, 1.5):
            q = g & (O >= line * c); v = g & ~q; best.append((ret[q & A].mean() if (q & A).sum() >= 300 else 0, nm, c)); print(nm, c, "前", f(q & A), "後", f(q & B), "| 線より下 前", f(v & A), "後", f(v & B))
    print("選ばれた", max(best))
    print("■ オッズの帯(単勝)")
    for nm, g in (("全部", run), ("押(濃)", run & (X[..., 6] >= cx)), ("押(薄)", osu & ~(X[..., 6] >= cx)), ("狙", nerai), ("弱", weak)):
        for a, b in [(1, 2), (2, 3), (3, 5), (5, 7), (7, 10), (10, 15), (15, 20), (20, 30), (30, 50), (50, 999)]:
            q = g & (O > a) & (O <= b); print(nm, f"{a}〜{b}倍", f(q), ys(q))

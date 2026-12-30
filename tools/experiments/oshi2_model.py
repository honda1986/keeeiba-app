"""後押しの買い目(oshi2)を、モデルの3着内の確率で絞ったら良くなるか(中央 2022〜2026年)。
  KEIBA_CACHE=/path/to/cache.pkl PRED=/path/to/pred.npy python tools/experiments/oshi2_model.py
  PRED … fresh_years.py(YEARS=2022,...,2026)の3着内の確率(その年を除いて学んだモデル)。
  後押しも、その年を除いて作った式(tools/train_push.py の loyo)。人気・払戻は確定。
  買い目は今と同じ(1番人気の後押しが弱い・1番人気 2.0倍より上のレースで、後押しの馬 x × 2番人気 の馬連とワイド)。
  先に決めた分け方だけを見る(良く見える分け方を探さない):
    1. x のモデルの確率(レースの中の順位・確率の高さ)
    2. 1番人気のモデルの確率(モデルも1番人気を低く見ているか)
    3. 2番人気(相手)のモデルの確率
    4. x のモデルの確率と、単勝オッズから見た3着内の見込みの差(モデルが市場より高く見ているか)"""
import os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
import keiba_logic as L
YS = ("2022", "2023", "2024", "2025", "2026")
t0 = time.time()
races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
p3 = np.load(os.environ["PRED"])
by = defaultdict(list)
for i, r in enumerate(rows):
    if not np.isnan(p3[i]):
        by[r["rid"]].append(i)
P3 = {}                                 # (rid, 馬番) -> 3着内の確率(レースで合計3にそろえる。予想と同じ)
for rid, ix in by.items():
    tot = p3[ix].sum(); want = min(3, len(ix))
    for i in ix:
        P3[(rid, rows[i]["u"])] = min(0.99, p3[i] * want / tot)
D = TP.build(rows, races, log=lambda *a: None)
del rows, races
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h = D["H"]; sizes = D["sizes"]; m20 = h["odds"] <= 20
fcut, xcut = float(np.quantile(w[m20], float(L.OSHI2["fav_q"]))), float(np.quantile(q[m20], float(L.OSHI2["x_q"])))
X = []
st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
for g, (s0, n) in enumerate(zip(st, sizes)):
    rid = D["rid"][g]
    us = h["u"][s0:s0 + n].astype(int); od = {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}
    pw = {int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}; p2 = {int(u): float(v) for u, v in zip(us, q[s0:s0 + n])}
    pm = {u: P3.get((rid, u)) for u in od}
    if any(v is None for v in pm.values()):
        continue
    rank = {u: k + 1 for k, u in enumerate(sorted(pm, key=lambda u: -pm[u]))}
    inv = {u: 1 / o for u, o in od.items()}; s = sum(inv.values())
    pay = D["info"][rid]["result"].get("payout") or {}
    for pk in L.oshi2_picks(pw, p2, od, fcut, xcut, margin=1):
        key = "-".join(str(x) for x in sorted((pk["u"], pk["mate"])))
        x, f, m = pk["u"], pk["fav"], pk["mate"]
        X.append(dict(y=D["year"][g], uma=(pay.get("馬連") or {}).get(key, 0), wide=(pay.get("ワイド") or {}).get(key, 0),
                      px=pm[x], rx=rank[x], pf=pm[f], rf=rank[f], pmt=pm[m],
                      # 単勝オッズから見た勝つ見込みに対する、モデルの3着内の確率の高さ(レースの中の順位どうしの差)
                      dx=rank[x] - sorted(od, key=lambda u: od[u]).index(x) - 1,
                      nx=sorted(od, key=lambda u: od[u]).index(x) + 1, ox=od[x], n=len(od)))
print("後押しの買い目 {}頭(モデルの確率あり) ({:.0f}分)".format(len(X), (time.time() - t0) / 60), flush=True)


def show(name, sel):
    if not sel:
        print("  {:34s} 0頭".format(name)); return
    y = np.array([x["y"] for x in sel])
    out = []
    for k in ("uma", "wide"):
        r = np.array([x[k] for x in sel], float); top = np.sort(r)[-3:].sum()
        out.append("{} {:5.1f}%(除3 {:5.1f}%)[{}]".format("馬連" if k == "uma" else "ワイド", r.mean(), (r.sum() - top) / len(r),
                   " ".join("{:3.0f}".format(r[y == yy].mean()) if (y == yy).any() else "  -" for yy in YS)))
    print("  {:34s} {:5d}頭 | {} | {}".format(name, len(sel), out[0], out[1]))


def thirds(name, key):
    v = np.array([x[key] for x in X]); a, b = np.quantile(v, [1 / 3, 2 / 3])
    print("\n■ {}(3つに分ける。境目 {:.2f}・{:.2f})".format(name, a, b))
    show("低い", [x for x in X if x[key] <= a])
    show("中", [x for x in X if a < x[key] <= b])
    show("高い", [x for x in X if x[key] > b])


print("\n■ 全部(今の買い方)  [ ] は 2022〜2026年の回収率")
show("全部", X)
thirds("1. x のモデルの3着内の確率", "px")
print("\n■ 1. x のモデルの確率の順位(レースの中)")
for lo, hi in ((1, 3), (4, 6), (7, 99)):
    show("{}〜{}位".format(lo, hi if hi < 99 else ""), [x for x in X if lo <= x["rx"] <= hi])
thirds("2. 1番人気のモデルの3着内の確率", "pf")
print("\n■ 2. 1番人気のモデルの確率の順位")
show("1位(モデルも1番手)", [x for x in X if x["rf"] == 1])
show("2〜3位", [x for x in X if 2 <= x["rf"] <= 3])
show("4位以下", [x for x in X if x["rf"] >= 4])
thirds("3. 2番人気(相手)のモデルの3着内の確率", "pmt")
print("\n■ 4. x のモデルの順位 − 単勝の人気(マイナス = モデルが人気より上に見る)")
show("モデルが人気より2つ以上上", [x for x in X if x["dx"] <= -2])
show("ほぼ同じ(±1)", [x for x in X if -1 <= x["dx"] <= 1])
show("モデルが人気より2つ以上下", [x for x in X if x["dx"] >= 2])
print("\n■ 5. x のモデルの順位を1つずつ")
for k in range(1, 11):
    show("{}位".format(k), [x for x in X if x["rx"] == k])
show("11位〜", [x for x in X if x["rx"] >= 11])
print("\n■ 6. x の人気で分けて、その中でモデルの順位 4〜6位 とそれ以外(人気のせいでないか)")
for lo, hi in ((1, 3), (4, 5), (6, 7), (8, 99)):
    sel = [x for x in X if lo <= x["nx"] <= hi]
    show("{}〜{}番人気 全部".format(lo, hi if hi < 99 else ""), sel)
    show("  うち モデル4〜6位", [x for x in sel if 4 <= x["rx"] <= 6])
    show("  うち それ以外", [x for x in sel if not 4 <= x["rx"] <= 6])
print("\n■ 7. 頭数で分けて(4〜6位の意味が頭数で変わらないか)")
for lo, hi in ((5, 12), (13, 15), (16, 18)):
    sel = [x for x in X if lo <= x["n"] <= hi]
    show("{}〜{}頭 モデル4〜6位".format(lo, hi), [x for x in sel if 4 <= x["rx"] <= 6])
    show("{}〜{}頭 それ以外".format(lo, hi), [x for x in sel if not 4 <= x["rx"] <= 6])
def boot(name, cond):
    """cond に当たる組とそれ以外の回収率の差の幅(買い目を引き直す 5,000回)"""
    rng = np.random.default_rng(1)
    A = np.array([[x["uma"], x["wide"], cond(x)] for x in X], float)
    print("  " + name)
    for k, nm in ((0, "馬連"), (1, "ワイド")):
        d = []
        for _ in range(5000):
            s = A[rng.integers(0, len(A), len(A))]
            d.append(s[s[:, 2] == 1, k].mean() - s[s[:, 2] == 0, k].mean())
        d = np.array(d)
        print("    {} 差 {:+.1f}ポイント 95%の幅 {:+.1f}〜{:+.1f} 差が0以下になる割合 {:.1%}".format(
            nm, A[A[:, 2] == 1, k].mean() - A[A[:, 2] == 0, k].mean(), *np.quantile(d, [0.025, 0.975]), (d <= 0).mean()))


print("\n■ 8. 良く見えた分け方とそれ以外の差の幅")
boot("x のモデルの順位 4〜6位", lambda x: 4 <= x["rx"] <= 6)
boot("1番人気がモデルでも1位", lambda x: x["rf"] == 1)
print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

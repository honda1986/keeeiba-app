"""後押しの買い目の相手(と軸)を、オッズを見ずに前日の材料だけで決められるか(中央 2022〜2026年。2026-12-22)
  KEIBA_CACHE=/path/to/cache.pkl EST=/path/to/est.npz python tools/experiments/pre_mate.py
  EST … 推定の売れ方と3着内の確率を残しておくファイル(無ければ作る。10分ほど)

今の後押しの買い目は「1番人気が弱い・2.0倍より上」「x は単勝20倍以下」「相手は2番人気」と、3か所でオッズを使うので、発走の直前まで替わる。
後押し(1着の式・2頭とも3着内の式)そのものはオッズを使わない(馬体重・増減だけ当日。前日の形では無いものとして出す)ので、残りをオッズなしで決めたらどうなるかを見る。
前日に決まるもの(どれも、その年を除いて学ぶ。当日の馬体重・人気・オッズは使わない):
  推定オッズ … 前日の材料から単勝の売れ方を当てる LightGBM(est_odds.py と同じ)。0.8 ÷ 推定の売れ方
  モデル … 前日の材料から3着内を当てる LightGBM(アプリのモデルと同じ作り)
決め方(結果を見る前に決めた):
  軸とレース: 「確定」= 今と同じ(確定オッズ) / 「前日」= 同じ決まりを推定オッズで(推定1番人気の後押しが下2割・推定 2.0倍より上・x は推定20倍以下)
  相手: 今(確定の2番人気。x が2番人気なら3番人気) / 推定2番人気(同じ決まりを推定オッズで) / モデルの上(x を除いて3着内の確率がいちばん高い馬) /
        モデルの上で推定1番人気を除いたもの / 相手2頭(推定2番人気 と、モデルの上で推定1番人気を除いたもの。同じなら1頭)
  買い目は 馬連とワイドを1点ずつ
入れる決まり(穴狙い・「押」の使い方の実験と同じ): 馬連+ワイドの合計で 5年の回収率 100%以上・どの年も 90%以上・大きい払戻3つを除いても 100%以上・300点以上。
  今の買い目から替えるのは、さらに今より下がらないときだけ。確定オッズで選ぶ形は、発走前には分からない確定の人気を使うぶん甘めに出る。
  「前日」で全部決める形は、選んだとおりに買えるので甘くならない
結果(README「相手を、事前に決められるか」): 相手を事前に決めると 81〜104%(今 118%)で、どれも決まりを満たさない。替えない"""
import os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
import keiba_model as M
YS = ("2022", "2023", "2024", "2025", "2026")
DAY = ("weight", "wdiff", "baba")          # 当日にならないと分からない材料(馬体重・増減・馬場。レースの中で比べた値も外す)
t0 = time.time()
races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
D = TP.build(rows, races, log=lambda *a: None)
del races
w, q, bw_, bp_ = TP.loyo(D, log=lambda *a: None)
h = D["H"]; sizes = D["sizes"]; odds = h["odds"]; U = h["u"].astype(int); yr = np.array(D["hyear"])
st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
print("中央 {}R・{}頭 ({:.0f}分)".format(len(sizes), len(U), (time.time() - t0) / 60), flush=True)

EST = os.environ.get("EST", "")
if EST and os.path.exists(EST):
    z = np.load(EST); est, p3 = z["est"], z["p3"]
    assert len(est) == len(U)
else:
    import lightgbm as lgb
    by = {(r["rid"], r["u"]): r for r in rows if r["f"].get("center") == 0}
    rs = [by[(D["rid"][g], int(u))] for g, (s0, n) in enumerate(zip(st, sizes)) for u in U[s0:s0 + n]]
    feats = sorted(k for k in {k for r in rs for k in r["f"]} if k not in DAY and not k.startswith(tuple(d + "_d" for d in DAY) + tuple(d + "_rank" for d in DAY)))
    print("材料", len(feats), "個", flush=True)
    X = np.array([[M._num(r["f"].get(k)) for k in feats] for r in rs], dtype=np.float32)
    top3 = np.array([r["y"] for r in rs]); inv = 1 / odds
    tgt = np.log(inv / np.repeat(np.add.reduceat(inv, st), sizes) * np.repeat(sizes, sizes))
    cat = [feats.index(k) for k in ("venue", "style") if k in feats]
    base = {"min_data_in_leaf": 80, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1}
    P = {"est": dict(base, objective="regression", learning_rate=0.05, num_leaves=63), "p3": dict(base, objective="binary", learning_rate=0.03, num_leaves=31)}
    out = {"est": np.zeros(len(U)), "p3": np.zeros(len(U))}
    for Y in YS:
        te = yr == Y; trd = np.where(~te)[0]; c = trd[int(len(trd) * 0.9)]; ix = np.arange(len(U))
        a, b = ~te & (ix < c), ~te & (ix >= c)
        for k, yy in (("est", tgt), ("p3", top3)):
            for sd in (1, 2):
                prm = dict(P[k], seed=sd)
                m = lgb.train(prm, lgb.Dataset(X[a], yy[a], categorical_feature=cat), 3000,
                              valid_sets=[lgb.Dataset(X[b], yy[b], categorical_feature=cat)], callbacks=[lgb.early_stopping(100, verbose=False)])
                out[k][te] += lgb.train(prm, lgb.Dataset(X[~te], yy[~te], categorical_feature=cat), int(m.best_iteration * 1.1)).predict(X[te]) / 2
        print("  {}年を除いて学んだ ({:.0f}分)".format(Y, (time.time() - t0) / 60), flush=True)
    est, p3 = out["est"], out["p3"]
    if EST:
        np.savez(EST, est=est, p3=p3)
del rows
m20 = odds <= 20
X2 = np.quantile(q[m20], 0.95); W2 = np.quantile(w[m20], 0.2)
# 前日の後押し: 式の材料のうち馬体重・増減だけは当日に出るので、無いもの(= 平均)として引く。重みは後押し = 材料 × 重み から年ごとに解く
w0, q0 = w.copy(), q.copy(); ji = [D["names"].index(k) for k in DAY if k in D["names"]]
for Y in YS:
    m = yr == Y; Zy = np.asarray(D["Z"][m], float)
    for v, v0 in ((w, w0), (q, q0)):
        b = np.linalg.lstsq(Zy, v[m], rcond=None)[0]
        assert np.abs(Zy @ b - v[m]).max() < 1e-6
        v0[m] = v[m] - Zy[:, ji] @ b[ji]
hi, hi0 = m20 & (q >= X2), m20 & (q0 >= X2)          # 濃い「押」(単勝20倍以下)が、馬体重の有る無しで替わる数
wk = [(w[s0 + j] <= W2, w0[s0 + j] <= W2) for s0, n in zip(st, sizes) for j in [int(np.argmin(odds[s0:s0 + n]))]]
print("馬体重なしの後押し: 濃い馬 あり {}頭・なし {}頭・両方 {}頭 / 1番人気が弱い あり {}R・なし {}R・両方 {}R / 後押しの相関 {:.3f}・{:.3f}".format(
    hi.sum(), hi0.sum(), (hi & hi0).sum(), sum(a for a, _ in wk), sum(b for _, b in wk), sum(a and b for a, b in wk),
    np.corrcoef(q, q0)[0, 1], np.corrcoef(w, w0)[0, 1]))
B = defaultdict(list); same = defaultdict(list); NR = defaultdict(set)


def key(a, b):
    return "{}-{}".format(*sorted((a, b)))


for g, (s0, n) in enumerate(zip(st, sizes)):
    pay = D["info"][D["rid"][g]]["result"].get("payout") or {}; uma, wide = pay.get("馬連"), pay.get("ワイド")
    if not uma or not wide:
        continue
    y = D["year"][g]; sl = slice(s0, s0 + n); us = [int(u) for u in U[sl]]
    O = dict(zip(us, odds[sl].tolist())); e = np.exp(est[sl] - est[sl].max()); e = e / e.sum()
    EO = dict(zip(us, (0.8 / e).tolist())); PW = dict(zip(us, w[sl].tolist())); PQ = dict(zip(us, q[sl].tolist()))
    PW0 = dict(zip(us, w0[sl].tolist())); PQ0 = dict(zip(us, q0[sl].tolist())); P3 = dict(zip(us, p3[sl].tolist()))
    pf, pe = (sorted(us, key=lambda u: (o[u], u)) for o in (O, EO)); mo = sorted(us, key=lambda u: (-P3[u], u))
    same["推定1番人気 = 確定の1番人気"].append(pe[0] == pf[0]); same["推定2番人気 = 確定の2番人気"].append(pe[1] == pf[1])
    ax = {}
    for nm, pop, o, a, b in (("確定", pf, O, PW, PQ), ("前日", pe, EO, PW0, PQ0)):
        fav = pop[0]
        ax[nm] = [u for u in us if u != fav and o[u] <= 20 and b[u] >= X2] if a[fav] <= W2 and o[fav] > 2.0 else []
    for nm, xs in ax.items():
        for x in xs:
            NR[nm].add((g, x))
            rest = lambda r: [v for v in r if v != x]
            e2, m1, mx = rest(pe)[1], rest(mo)[0], [v for v in rest(mo) if v != pe[0]][0]
            for c, ms in (("今(確定の2番人気)", [rest(pf)[1]]), ("推定2番人気", [e2]), ("モデルの上", [m1]), ("モデルの上(推定1番人気を除く)", [mx]),
                          ("相手2頭(推定2番人気・モデル)", list(dict.fromkeys([e2, mx])))):
                for v in ms:
                    k = key(x, v); B[(nm, c)].append((y, uma.get(k, 0), wide.get(k, 0), v == rest(pf)[1]))

print("\n推定オッズの当たり方: " + " / ".join("{} {:.0%}".format(k, np.mean(v)) for k, v in same.items())
      + " / 軸の馬 確定 {}頭・前日 {}頭・両方 {}頭".format(len(NR["確定"]), len(NR["前日"]), len(NR["確定"] & NR["前日"])))
print("\n{:4s} {:26s} {:>5s} {:>6s} {:>16s} {:>16s} {:>12s} {:>6s}  {}".format("軸", "相手", "組", "2人気", "馬連(的中)", "ワイド(的中)", "合計 ±2σ", "大3除", " ".join(YS)))
for (ax, c), v in B.items():
    yy = np.array([a[0] for a in v]); a = np.array([z[1] for z in v], float); b = np.array([z[2] for z in v], float); t = (a + b) / 2
    al = np.sort(np.concatenate([a, b]))[::-1]; ex = (al.sum() - al[:3].sum()) / len(al)
    ys = [t[yy == y].mean() for y in YS]
    ok = t.mean() >= 100 and min(ys) >= 90 and ex >= 100
    print("{:4s} {:26s} {:5d} {:6.0%} {:8.1f}%({:4.1%}) {:8.1f}%({:4.1%}) {:6.1f}% ±{:<3.0f} {:5.1f}%  {}{}".format(ax, c, len(v), np.mean([z[3] for z in v]),
          a.mean(), (a > 0).mean(), b.mean(), (b > 0).mean(), t.mean(), 2 * t.std() / len(t) ** .5, ex, " ".join("{:4.0f}".format(x) for x in ys), "  ◎" if ok else ""))
print("かかった時間 {:.0f}分".format((time.time() - t0) / 60))

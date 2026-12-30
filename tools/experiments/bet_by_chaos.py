"""堅いレースは ワイド・馬連・3連複、荒れそうなレースは 単勝・馬単・3連単 で買ったら(2026-12-17。中央)
  KEIBA_CACHE=/tmp/keiba_dataset.pkl python tools/experiments/bet_by_chaos.py
  堅い・荒れそう = アプリの荒れ度(1番人気が3着に来ない確率。後押しも使う式 chaos_push。低 < 40% ≤ 中 < 55% ≤ 高。keiba_final.chaos_level)。
     荒れ度の式も、材料の後押しも、その年を除いて作ったもの(tools/train_push.py の chaos_fit の段ごとの成績と同じ)。オッズ・払戻は確定
  馬の選び方(どの券種も1点):
     印      … ◎○▲ = 月ごとの確率(keiba/model_wf.json.gz。その月より前だけで学んだモデル)の上から。◎○は軸不可の馬を除く
                (tools/experiments/bet_mix.py と同じ)。月ごとの確率が無いレース(2026-10 から)は予想の p3(発走前に出したもの)。2024年〜
     人気    … 確定オッズの 1・2・3番人気。2022年〜
     後押し込み … 後押しの式の1着の強さ(オッズの土台 + 後押し。後押しはその年を除いて作った式)の上から。2022年〜
     荒れそうなレースは「1番人気を外した」上から3頭も見る(1番人気が来ないと見たレースなので)
  券種: 単勝 ◎ / 馬単 ◎→○ / 3連単 ◎→○→▲ / ワイド ◎-○ / 馬連 ◎-○ / 3連複 ◎-○-▲
  買い方: 「分ける」= 堅い(荒れ度 低)は ワイド・馬連・3連複 の3点、荒れそう(高)は 単勝・馬単・3連単 の3点、中は買わない。
          物差しに、逆(堅いで単勝・馬単・3連単、荒れそうでワイド・馬連・3連複)と、どのレースも同じ3点"""
import gc, gzip, json, os, pickle, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
import keiba_final as F
TYPES = ("単勝", "馬単", "3連単", "ワイド", "馬連", "3連複")
HARD, SOFT = ("ワイド", "馬連", "3連複"), ("単勝", "馬単", "3連単")
LV = ("低", "中", "高")
rng = np.random.default_rng(1)
t0 = time.time()

races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
D = TP.build(rows, races, log=lambda *a: None)
del rows; gc.collect()
w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
h, sizes = D["H"], D["sizes"]; st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
print("レース {} ({:.0f}秒)".format(len(sizes), time.time() - t0), flush=True)

# ---------------------------------------------------------------- 荒れ度(その年を除いて作った式。train_push.chaos_fit と同じ)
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
for L_ in LV:
    m = np.array([lvl(p) == L_ for p in cv])
    print("  荒れ度 {}: {}R・1番人気が3着に来なかった {:.1%}(見込み {:.1%})".format(L_, m.sum(), Y[m].mean(), cv[m].mean()))

# ---------------------------------------------------------------- 馬の選び方
wf = json.load(gzip.open(os.path.join(HERE, "..", "..", "keiba", "model_wf.json.gz")))["probs"]
wb = D["win_base"]
key = lambda typ, c: "-".join(str(x) for x in (c if typ in ("馬単", "3連単") else sorted(c)))
recs = []          # (年, 荒れ度, 選び方, 券種, 払戻, rid)
P1 = {}            # rid -> ◎の3着内の確率(印)
for g, (s0, n) in enumerate(zip(st, sizes)):
    if g not in CH:
        continue
    rid = D["rid"][g]; rc = D["info"][rid]; res = rc["result"]; pay = res.get("payout") or {}
    if not all(pay.get(k) for k in TYPES):
        continue
    od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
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
        if len(hs) >= 5 and len(ax) >= 2:
            picks["印"] = ax[:2] + [u for u in hs if u not in ax[:2]]
            P1[rid] = pr[ax[0]]
    lv = lvl(CH[g])
    for nm, pk in list(picks.items()):
        picks[nm + "(1番人気を外す)"] = [u for u in pk if u != fav]
    for nm, pk in picks.items():
        a, b, c = pk[:3]
        for typ, combo in (("単勝", (a,)), ("馬単", (a, b)), ("3連単", (a, b, c)), ("ワイド", (a, b)), ("馬連", (a, b)), ("3連複", (a, b, c))):
            recs.append((D["year"][g], lv, nm, typ, (pay.get(typ) or {}).get(key(typ, combo), 0), rid))
print("記録 {} ({:.0f}秒)".format(len(recs), time.time() - t0), flush=True)
A = defaultdict(list)
for yr, lv, nm, typ, v, rid in recs:
    A[(nm, lv, typ)].append((yr, v, rid))


def roi(xs):
    return 100 * sum(v for _, v, _ in xs) / (100 * len(xs)) if xs else float("nan")


def boot(vals, k=2000):
    v = np.array(vals, float)
    if not len(v):
        return (float("nan"), float("nan"))
    bs = v[rng.integers(0, len(v), (k, len(v)))].mean(1)
    return tuple(np.percentile(bs, [5, 95]))


METHODS = ("印", "人気", "後押し込み")
for nm in METHODS:
    yrs = sorted({yr for (m, _, _), xs in A.items() if m == nm for yr, _, _ in xs})
    print("\n■ {}(1点100円。{}〜{}年。回収率・( ) は的中率)".format(nm, yrs[0], yrs[-1]))
    print("  {:6s} {}".format("", "".join("{:>22s}".format("荒れ度 " + L_ + "({}R)".format(len(A[(nm, L_, '単勝')]))) for L_ in LV)))
    for typ in TYPES:
        print("  {:6s} {}".format(typ, "".join("{:>14.1f}%({:5.1%})".format(roi(A[(nm, L_, typ)]), np.mean([v > 0 for _, v, _ in A[(nm, L_, typ)]]))
                                              for L_ in LV)))
    xn = nm + "(1番人気を外す)"
    print("  荒れ度 高で1番人気を外すと: " + " / ".join("{} {:.1f}%({:.1%})".format(typ, roi(A[(xn, '高', typ)]), np.mean([v > 0 for _, v, _ in A[(xn, '高', typ)]]))
                                              for typ in TYPES))

print("\n■ 買い方ごと(3点/レース。荒れ度 中は買わない。回収率 [年ごと] 90%の幅・レース数・どれか当たったレースの割合)")
for nm in METHODS:
    for lab, plan in (("分ける(堅い=ワイド・馬連・3連複 / 荒れそう=単勝・馬単・3連単)", {"低": HARD, "高": SOFT}),
                      ("分ける・荒れそうは1番人気を外す", {"低": HARD, "高": SOFT, "_x": 1}),
                      ("逆(堅い=単勝・馬単・3連単 / 荒れそう=ワイド・馬連・3連複)", {"低": SOFT, "高": HARD}),
                      ("堅い・荒れそうとも ワイド・馬連・3連複", {"低": HARD, "高": HARD}),
                      ("堅い・荒れそうとも 単勝・馬単・3連単", {"低": SOFT, "高": SOFT}),
                      ("堅いだけ ワイド・馬連・3連複", {"低": HARD}),
                      ("荒れそうだけ 単勝・馬単・3連単", {"高": SOFT})):
        per = defaultdict(lambda: [0, 0])          # rid -> [払戻, 点数]
        yr_of = {}
        for L_ in ("低", "高"):
            if L_ not in plan:
                continue
            src = nm + "(1番人気を外す)" if plan.get("_x") and L_ == "高" else nm
            for typ in plan[L_]:
                for yr, v, rid in A[(src, L_, typ)]:
                    per[rid][0] += v; per[rid][1] += 1; yr_of[rid] = yr
        if not per:
            continue
        yrs = sorted(set(yr_of.values()))
        tot = sum(x[0] for x in per.values()) / sum(x[1] for x in per.values())
        ys = [sum(per[r][0] for r in per if yr_of[r] == y) / sum(per[r][1] for r in per if yr_of[r] == y) for y in yrs]
        lo, hi = boot([per[r][0] / per[r][1] for r in per])
        hitr = np.mean([per[r][0] > 0 for r in per])
        print("  {:6s} {:52s} {:6.1f}% [{}] 幅 {:.0f}〜{:.0f}% {}R 当たり {:.1%}".format(
            nm, lab, tot, " ".join("{:.0f}".format(v) for v in ys), lo, hi, len(per), hitr))
# ---------------------------------------------------------------- 結果を見てから足した確かめ: アプリのモデルの買い目の条件(◎80%以上)のレースだけ
print("\n■ 印・◎の3着内の確率 80%以上のレースだけ(アプリのモデルの買い目 3連複◎○▲ の条件。結果を見てから足した)")
for L_ in LV:
    xs = {typ: [x for x in A[("印", L_, typ)] if P1.get(x[2], 0) >= .8] for typ in TYPES}
    yrs = sorted({x[0] for x in xs["単勝"]})
    print("  荒れ度 {} {}R: ".format(L_, len(xs["単勝"])) + " / ".join("{} {:.1f}%({:.1%}) [{}]".format(
        typ, roi(xs[typ]), np.mean([v > 0 for _, v, _ in xs[typ]]) if xs[typ] else 0,
        " ".join("{:.0f}".format(roi([x for x in xs[typ] if x[0] == y])) for y in yrs)) for typ in TYPES))
# ---------------------------------------------------------------- 結果を見てから足した確かめ: 後押しの買い目(1番人気の後押しが弱いレースの x × 2番人気)を単勝・馬単にしたら
import keiba_logic as KL
m20 = h["odds"] <= 20
fcut = float(np.quantile(w[m20], float(KL.OSHI2["fav_q"]))); xcut = float(np.quantile(q[m20], float(KL.OSHI2["x_q"])))
OB = defaultdict(list); lvc = defaultdict(int)
for g, (s0, n) in enumerate(zip(st, sizes)):
    us = h["u"][s0:s0 + n].astype(int); od = {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}
    pw = {int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}; p2 = {int(u): float(v) for u, v in zip(us, q[s0:s0 + n])}
    pks = KL.oshi2_picks(pw, p2, od, fcut, xcut, margin=1)
    if not pks:
        continue
    pay = D["info"][D["rid"][g]]["result"].get("payout") or {}
    lv = lvl(CH[g]) if g in CH else "-"
    for pk in pks:
        lvc[lv] += 1
        x, mt, fv = pk["u"], pk["mate"], pk["fav"]
        for typ, combo in (("馬連 x-2番人気(今)", ("馬連", (x, mt))), ("ワイド x-2番人気(今)", ("ワイド", (x, mt))), ("単勝 x", ("単勝", (x,))),
                           ("馬単 x→2番人気", ("馬単", (x, mt))), ("馬単 2番人気→x", ("馬単", (mt, x))), ("3連単 x→2番人気→1番人気", ("3連単", (x, mt, fv)))):
            OB[(lv, typ)].append((D["year"][g], (pay.get(combo[0]) or {}).get(key(*combo), 0)))
print("\n■ 後押しの買い目の x(1番人気の後押しが弱いレース。その年を除いて作った式・確定オッズ。結果を見てから足した)")
print("  x の数 荒れ度ごと: " + " / ".join("{} {}".format(k, lvc[k]) for k in ("低", "中", "高", "-") if lvc[k]))
for typ in ("馬連 x-2番人気(今)", "ワイド x-2番人気(今)", "単勝 x", "馬単 x→2番人気", "馬単 2番人気→x", "3連単 x→2番人気→1番人気"):
    xs = [v for k_, l in OB.items() if k_[1] == typ for v in l]
    yrs = sorted({y for y, _ in xs})
    print("  {:22s} {}点 {:.1f}%(的中 {:.1%}) [{}] / 荒れ度 高 {}点 {:.1f}%".format(
        typ, len(xs), np.mean([v for _, v in xs]), np.mean([v > 0 for _, v in xs]),
        " ".join("{:.0f}".format(np.mean([v for y, v in xs if y == yy])) for yy in yrs),
        len(OB[("高", typ)]), np.mean([v for _, v in OB[("高", typ)]]) if OB[("高", typ)] else float("nan")))
print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

"""まだ確かめていない2つ: 枠連と、障害レース(中央 2022〜2026年。払戻・人気は確定)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/waku_jump.py
  1. 枠連と馬連: 人気の順で決めた2頭(1〜5番人気)を、馬連で買う / その2頭の枠の枠連で買う(枠連が売られたレース)
  2. 後押しの買い目(oshi2: 後押しの馬 x × 2番人気)の馬連を、同じ2頭の枠の枠連に替える / 両方買う
  3. 障害レース(モデルもアプリも対象外にしている)を人気の順で買う。同じ買い方の平地と並べる"""
import glob, json, os, sys, time
from collections import defaultdict
from itertools import combinations
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, R)
YS = ("2022", "2023", "2024", "2025", "2026")
t0 = time.time()


def load():
    out = []
    for f in sorted(glob.glob(R + "/keiba/days/20*.json")):
        d = os.path.basename(f)[:8]
        for rid, r in (json.load(open(f, encoding="utf-8")).get("races") or {}).items():
            res = r.get("result") or {}
            if r.get("center") != "jra" or not res.get("payout") or len(res.get("order") or []) < 3:
                continue
            nk = {int(u): k for u, k in (res.get("ninki") or {}).items() if k}
            if len(nk) < 5:
                continue
            rank = {k: u for u, k in nk.items()}
            waku = {h["umaban"]: h.get("waku") for h in r.get("horses") or []}
            out.append(dict(y=d[:4], rid=rid, n=len(nk), rank=rank, waku=waku, pay=res["payout"], order=res["order"],
                            jump=r.get("surface") == "障"))
    return out


def show(name, recs):
    """recs = [(年, 払戻)]。100円あたり"""
    if not recs:
        print("  {:34s}     0".format(name)); return
    y = np.array([r[0] for r in recs]); p = np.array([r[1] for r in recs], float)
    top = np.sort(p)[-3:].sum()
    print("  {:34s} {:6d}点 的中 {:5.1%} 回収率 {:5.1f}%(除3 {:5.1f}%)[{}]".format(
        name, len(p), (p > 0).mean(), p.mean(), (p.sum() - top) / len(p),
        " ".join("{:3.0f}".format(p[y == yy].mean()) if (y == yy).any() else "  -" for yy in YS)))


races = load()
print("レース {}(平地 {}・障害 {}) ({:.0f}秒)".format(len(races), sum(not r["jump"] for r in races), sum(r["jump"] for r in races), time.time() - t0))
key2 = lambda a, b: "{}-{}".format(*sorted((a, b)))

# ---------------------------------------------------------------- 1. 枠連と馬連(平地)
print("\n■ 1. 人気の順の2頭を、馬連 / その2頭の枠の枠連 で買う(平地・枠連が売られたレース)  [ ] は 2022〜2026年")
flat = [r for r in races if not r["jump"] and r["pay"].get("枠連")]
for a, b in ((1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4), (1, 5), (4, 5)):
    um, wk, wk_same, wk_diff = [], [], [], []
    for r in flat:
        ua, ub = r["rank"].get(a), r["rank"].get(b)
        wa, wb = r["waku"].get(ua), r["waku"].get(ub)
        if not ua or not ub or not wa or not wb:
            continue
        um.append((r["y"], r["pay"].get("馬連", {}).get(key2(ua, ub), 0)))
        w = r["pay"]["枠連"].get(key2(wa, wb), 0)
        wk.append((r["y"], w))
        (wk_same if wa == wb else wk_diff).append((r["y"], w))
    print(" {}-{}番人気".format(a, b))
    show("馬連", um)
    show("枠連", wk)
    show("枠連(2頭が別の枠)", wk_diff)
    show("枠連(2頭が同じ枠 = ゾロ目)", wk_same)

# ---------------------------------------------------------------- 3. 障害
print("\n■ 3. 障害レースを人気の順で買う(左が障害、右の [平地] は同じ買い方の平地の全体の回収率)")
jump = [r for r in races if r["jump"]]
flat_all = [r for r in races if not r["jump"]]


def bets(rs, kind, ks):
    out = []
    for r in rs:
        us = [r["rank"].get(k) for k in ks]
        if not all(us):
            continue
        pay = r["pay"].get(kind) or {}
        if kind in ("単勝", "複勝"):
            out.append((r["y"], pay.get(str(us[0]), 0)))
        elif kind in ("馬連", "ワイド"):
            out.append((r["y"], pay.get(key2(*us), 0)))
        elif kind == "3連複":
            out.append((r["y"], pay.get("-".join(str(x) for x in sorted(us)), 0)))
    return out


for kind, combos in (("単勝", [(k,) for k in range(1, 6)]), ("複勝", [(k,) for k in range(1, 6)]),
                     ("馬連", [(1, 2), (1, 3), (2, 3)]), ("ワイド", [(1, 2), (1, 3), (2, 3)]), ("3連複", [(1, 2, 3)])):
    for ks in combos:
        j = bets(jump, kind, ks); fl = bets(flat_all, kind, ks)
        fm = np.mean([p for _, p in fl]) if fl else float("nan")
        show("{} {}番人気 [平地 {:.0f}%]".format(kind, "-".join(map(str, ks)), fm), j)
print("\nかかった時間 {:.0f}秒".format(time.time() - t0))

# ---------------------------------------------------------------- 2. 後押しの買い目の馬連を枠連に
if os.environ.get("KEIBA_CACHE"):
    import pickle
    import train_model as T
    import train_push as TP
    import keiba_logic as L
    races2 = T.load_races()
    norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
    D = TP.build(rows, races2, log=lambda *a: None)
    del rows, races2
    w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
    h = D["H"]; sizes = D["sizes"]; m20 = h["odds"] <= 20
    fcut, xcut = float(np.quantile(w[m20], float(L.OSHI2["fav_q"]))), float(np.quantile(q[m20], float(L.OSHI2["x_q"])))
    st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    U, W, WS, WD, B2, HIT, MX = [], [], [], [], [], [], []
    for g, (s0, n) in enumerate(zip(st, sizes)):
        rc = D["info"][D["rid"][g]]
        us = h["u"][s0:s0 + n].astype(int); od = {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}
        pw = {int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}; p2 = {int(u): float(v) for u, v in zip(us, q[s0:s0 + n])}
        pay = rc["result"].get("payout") or {}
        waku = {hh["umaban"]: hh.get("waku") for hh in rc["horses"]}
        for pk in L.oshi2_picks(pw, p2, od, fcut, xcut, margin=1):
            x, m = pk["u"], pk["mate"]
            um = (pay.get("馬連") or {}).get(key2(x, m), 0)
            yr = D["year"][g]
            U.append((yr, um))
            if not pay.get("枠連") or not waku.get(x) or not waku.get(m):
                continue
            wk = pay["枠連"].get(key2(waku[x], waku[m]), 0)
            W.append((yr, wk)); (WS if waku[x] == waku[m] else WD).append((yr, wk))
            B2.append((yr, (um + wk) / 2))
            if um:
                HIT.append((um, wk))
            # 同じ組を高い方の券種で買う(買う時点で枠連 ≥ 馬連 なら枠連)の下限: 馬連が当たったときは高い方、
            # ほかの馬で枠連だけ当たったときは(枠連を選んだかが分からないので)0 と数える
            MX.append((yr, max(um, wk) if um else 0))
    print("\n■ 2. 後押しの買い目(oshi2)の馬連を、同じ2頭の枠の枠連に替える({:.0f}分)".format((time.time() - t0) / 60))
    show("馬連(今)", U)
    show("枠連に替える(枠連が売られたレース)", W)
    show("  2頭が別の枠", WD)
    show("  2頭が同じ枠(ゾロ目)", WS)
    show("馬連と枠連を半分ずつ", B2)
    show("高い方の券種で買う(下限)", MX)
    hh = np.array(HIT, float)
    if len(hh):
        print("  馬連が当たった {}回のうち、枠連の方が高い {}回・同じ {}回。高い方との差の合計 {:.0f}円(1点100円)".format(
            len(hh), int((hh[:, 1] > hh[:, 0]).sum()), int((hh[:, 1] == hh[:, 0]).sum()), (np.maximum(hh[:, 0], hh[:, 1]) - hh[:, 0]).sum()))
    print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

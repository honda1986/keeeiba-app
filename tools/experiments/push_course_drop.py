"""後押しの式に3つの材料を足すと良くなるか(2026-12-08。tools/experiments/note_ideas.py の続き)
  KEIBA_CACHE=/tmp/keiba_dataset.pkl python tools/experiments/push_course_drop.py
  足す材料(結果を見る前に決めた。前の5走 = keiba_model.horse_feats と同じ、障害を除いた馬柱の5走):
    course_top3 … 今回と同じ場・芝ダ・距離の前の走りで3着内に来た数
    course_miss … 同じコースの前の走りで3着内が1回も無ければ、その走った数(あれば 0)
    drop_last   … 前走でコーナーの間にいちばん大きく下げた数 ÷ 頭数(下げていなければ 0。通過順が2つ以上無ければ無し)
  比べるもの(どれも、その年を除いて作った式で):
    1. 1着の式・2頭とも3着内の式の対数尤度(年ごと)。材料を足すと、その年を除いて作った式で当たり方が良くなるか
    2. 後押しの買い目(1番人気が弱いレースの x × 2番人気 の馬連・ワイド・足したワイド。3点の合計)の回収率(年ごと)
    3. 単勝(20倍以下・後押しが上5%)、期待値ワイドを後押しの式で絞ったもの
  入れる決まり(先に決めた): 1 の2つの式とも5年の合計で良くなり、2 の3点の合計が下がらないこと"""
import gc, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
NEW = ("course_top3", "course_miss", "drop_last")
t0 = time.time()


def new_feats(h, race):
    past = [r for r in (h.get("past") or []) if r.get("surface") != "障"][:5]
    same = [r for r in past if r.get("venue") == race.get("venue") and r.get("surface") == race.get("surface")
            and r.get("dist") == race.get("dist")]
    t3 = sum(1 for r in same if r.get("rank") and r["rank"] <= 3)
    f = {"course_top3": t3, "course_miss": len(same) if not t3 else 0, "drop_last": None}
    if past:
        ps, n = past[0].get("pass") or [], past[0].get("n") or 0
        if len(ps) >= 2 and n >= 2:
            f["drop_last"] = max(0, max(ps[i + 1] - ps[i] for i in range(len(ps) - 1))) / n
    return f


def ll(D, names_keep):
    """その年を除いて作った式の対数尤度(年ごと)。1着の式(条件つきロジット)・2頭とも3着内の式"""
    h, p = D["H"], D["P"]
    Z = D["Z"][:, names_keep]
    ZP = Z[p["ia"]] + Z[p["ib"]]
    kw, kb = D["BW"].shape[1], D["BP"].shape[1]
    out = {}
    for yy in sorted(set(D["year"])):
        te = D["hyear"] == yy; tp_ = D["pyear"] == yy
        bw = TP.fit_win(D["BW"][~te], Z[~te], h["win"][~te], D["sizes"][D["year"] != yy], full=True)
        bp = TP.fit_pair(D["BP"][~tp_], ZP[~tp_], p["y"][~tp_], full=True)
        s = D["BW"][te] @ bw[:kw] + Z[te] @ bw[kw:]
        sz = D["sizes"][D["year"] == yy]; st = np.concatenate([[0], np.cumsum(sz)[:-1]])
        s = s - np.repeat(np.maximum.reduceat(s, st), sz)
        lse = np.log(np.add.reduceat(np.exp(s), st))
        lw = float((s * h["win"][te]).sum() - lse.sum())
        z = D["BP"][tp_] @ bp[:kb] + ZP[tp_] @ bp[kb:]
        pr = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9); y = p["y"][tp_]
        lp = float((y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum())
        out[yy] = (lw, lp)
    return out


races = T.load_races()
norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
hs = {}
for d, rc in races:
    if rc.get("center") == "jra":
        for h in rc["horses"]:
            hs[(rc["id"], h["umaban"])] = new_feats(h, rc)
n_add = 0
for r in rows:
    v = hs.get((r["rid"], r["u"]))
    if v is not None and r["f"].get("center") == 0:
        r["f"].update(v); n_add += 1
del hs; gc.collect()
print("材料を足した馬 {} ({:.0f}秒)".format(n_add, time.time() - t0), flush=True)

D = TP.build(rows, races)
del rows; gc.collect()
names = D["names"]
base = np.array([nm not in NEW for nm in names])
print("足した材料:", [nm for nm in names if nm in NEW], flush=True)

res = {}
for lab, keep in (("今の式", base), ("3つ足した式", np.ones(len(names), bool))):
    print("\n■ {}(評価値 {}個)".format(lab, keep.sum()), flush=True)
    L_ = ll(D, keep)
    D2 = dict(D); D2["Z"] = D["Z"][:, keep]; D2["names"] = [nm for nm, k in zip(names, keep) if k]
    w, q, bw, bp = TP.loyo(D2, log=lambda *a: None)
    cuts, st = TP.stats(D2, w, q)
    res[lab] = (L_, st, dict(zip(D2["names"], zip(bw, bp))), w, q, cuts, D2["pp_loyo"])
    del D2; gc.collect()

print("\n■ 対数尤度の差(3つ足した式 - 今の式。その年を除いて作った式。大きいほど良い)")
a, b = res["今の式"][0], res["3つ足した式"][0]
for yy in sorted(a):
    print("  {}  1着の式 {:+.1f}  2頭とも3着内の式 {:+.1f}".format(yy, b[yy][0] - a[yy][0], b[yy][1] - a[yy][1]))
print("  合計  1着の式 {:+.1f}  2頭とも3着内の式 {:+.1f}".format(sum(b[y][0] - a[y][0] for y in a), sum(b[y][1] - a[y][1] for y in a)))
print("\n■ 3つ足した式の重み(全部の年で作った。1着の式 / 2頭とも3着内の式。レースの中でそろえた値1つあたり)")
for nm in NEW:
    if nm in res["3つ足した式"][2]:
        print("  {:12s} {:+.4f} / {:+.4f}".format(nm, *res["3つ足した式"][2][nm]))
print("\n■ 後押しの買い目(その年を除いて作った式・確定オッズ)")
for lab in res:
    o = res[lab][1]["oshi2"]
    print("  {}: x {}頭 {} / 馬連 {:.1f}% {} / ワイド {:.1f}% {} / 足したワイド {}点 {:.1f}% {} / 3点 {}点 {:.1f}% どれかが当たる {:.1%}".format(
        lab, o["n"], o["yn"], o["uma"]["roi"], o["uma"]["yr"], o["wide"]["roi"], o["wide"]["yr"], o["wide2"]["n"], o["wide2"]["roi"],
        o["wide2"]["yr"], o["all3"]["pts"], o["all3"]["roi"], o["all3"]["x_hit"]))
    y3 = [round((o["uma"]["yr"][i] * o["yn"][i] + o["wide"]["yr"][i] * o["yn"][i] + o["wide2"]["yr"][i] * o["wide2"]["yn"][i])
                / max(2 * o["yn"][i] + o["wide2"]["yn"][i], 1), 1) for i in range(len(o["yn"]))]
    print("      3点の年ごと {}".format(y3))
    t = res[lab][1]["win_top"]["top5"]
    print("      単勝(20倍以下・後押し上5%) {}頭 {:.1f}% {}".format(t["n"], t["roi"], t["yr"]))
    e = res[lab][1].get("evw_push")
    if e:
        print("      期待値ワイド 残る {}点 {}% {}".format(e["in"]["n"], e["in"]["roi"], e["in"]["yr"]))
# ---------------------------------------------------------------- 足す相手だけ3つ足した式で選んだら(2026-12-08 に足した確かめ。結果を見てから)
# x・2番人気との馬連とワイドは今の式のまま(x は同じ)。足す相手を選ぶ組の確率だけ、3つ足した式(その年を除いて作った)のものにする
import keiba_logic as L
h, p = D["H"], D["P"]; sizes = D["sizes"]; st0 = np.concatenate([[0], np.cumsum(sizes)[:-1]])
pst = np.concatenate([[0], np.cumsum(D["psz"])[:-1]])
w0, q0, cuts0 = res["今の式"][3], res["今の式"][4], res["今の式"][5]
pps = {lab: res[lab][6] for lab in res}
fcut, xcut = cuts0["win_top"][L.OSHI2["fav_q"]], cuts0["pair_top"][L.OSHI2["x_q"]]
ys = sorted(set(D["year"]))
agg = {lab: {y: [0, 0, 0.0] for y in ys} for lab in pps}
diff = [0, 0, 0, 0.0, 0.0, 0]      # 相手が違う点数・今の式だけ当たり・3つ足した式だけ当たり・今の式の払戻・3つ足した式の払戻・両方当たり
for g, (s0, n) in enumerate(zip(st0, sizes)):
    us = h["u"][s0:s0 + n].astype(int); od = {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}
    pw = {int(u): float(v) for u, v in zip(us, w0[s0:s0 + n])}; p2 = {int(u): float(v) for u, v in zip(us, q0[s0:s0 + n])}
    if not L.oshi2_picks(pw, p2, od, fcut, xcut, margin=1):
        continue
    pay = (D["info"][D["rid"][g]]["result"].get("payout") or {}).get("ワイド") or {}
    got = {}
    for lab, pp in pps.items():
        rp = {}
        for j in range(pst[g], pst[g] + D["psz"][g]):
            a, b = int(h["u"][p["ia"][j]]), int(h["u"][p["ib"][j]])
            rp["{}-{}".format(min(a, b), max(a, b))] = float(pp[j])
        got[lab] = {pk["u"]: pk["mate2"] for pk in L.oshi2_picks(pw, p2, od, fcut, xcut, rp, margin=1)}
        for u, m2 in got[lab].items():
            if m2 is None:
                continue
            v = pay.get("-".join(str(x) for x in sorted((u, m2))), 0)
            t = agg[lab][D["year"][g]]; t[0] += 1; t[1] += v > 0; t[2] += v
    for u, m0 in got["今の式"].items():
        m1 = got["3つ足した式"].get(u)
        if m0 is None or m1 is None or m0 == m1:
            continue
        v0 = pay.get("-".join(str(x) for x in sorted((u, m0))), 0); v1 = pay.get("-".join(str(x) for x in sorted((u, m1))), 0)
        diff[0] += 1; diff[1] += v0 > 0 and not v1; diff[2] += v1 > 0 and not v0; diff[3] += v0; diff[4] += v1; diff[5] += v0 > 0 and v1 > 0
print("\n■ 足す相手だけ3つ足した式で選んだら(x・2番人気との馬連とワイドは今の式のまま。その年を除いて作った式・確定オッズ)")
for lab in pps:
    a = agg[lab]; nn = sum(t[0] for t in a.values())
    print("  足す相手を{}で: {}点 的中{:.1%} 回収率{:.1f}% 年ごと {}".format(
        lab, nn, sum(t[1] for t in a.values()) / nn, sum(t[2] for t in a.values()) / nn,
        [round(a[y][2] / max(a[y][0], 1), 1) for y in ys]))
print("  相手が違う {}点: 今の式だけ当たり {}・3つ足した式だけ当たり {}・両方 {} / 回収率 今の式 {:.1f}% → 3つ足した式 {:.1f}%".format(
    diff[0], diff[1], diff[2], diff[5], diff[3] / max(diff[0], 1), diff[4] / max(diff[0], 1)))
print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

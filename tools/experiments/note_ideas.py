"""note の shoma 競馬コラム(https://note.com/win_horse_logic/m/m4d564f7ce128 の第1〜12回)に出てくる考えのうち、
馬柱(前の走りの 着順・着差・通過順・上がり3F・タイム・距離・馬場・クラス)だけで確かめられるものを確かめる(中央 2022〜2026年)
  python tools/experiments/note_ideas.py
  分け方と、コラムから読める向き(+ = 市場が低く見ている = 買い / - = 市場が高く見ている = 疑う)は、結果を見る前に決めた。
  前走 = 馬柱のいちばん新しい走り(中央・芝ダ・8頭以上・180日以内)。位置 = (通過順 - 1) / (頭数 - 1)。0 が先頭。
    A1 前走6着以下・着差0.5秒以内 (第3回 着順より中身)                          向き +
    A2 前走6着以下・着差1.0秒超(物差し)
    B1 前走 重・不良で6着以下 → 今回 良・同じ芝ダ (第3回 条件が戻る)             向き +
    C1 前走 距離が200m以上違って6着以下 → 今回 3着内がある距離(±100m・同じ芝ダ)に戻る (第3回・第10回)  向き +
    D1 同じ場・芝ダ・距離で3着内2回以上・単勝5倍以下 (第10回 人気馬の得意条件)       向き -
    D2 同じ・単勝5倍超                                                            向き +
    E1 初ダート(前の走り2回以上がすべて芝)・E2 初芝 (第10回 未経験は苦手ではない)    向きなし
    F0 1番人気ぜんぶ(物差し)と、次のどれかがある1番人気 (第2回 怪しい1番人気)          向き -
       F1 前走 0.5秒以上の差で勝った / F2 うしろから行く(最初のコーナーの位置の平均 0.5 以上)/
       F3 初めての条件(初めての芝ダ・初めての距離帯 ±200m・クラスが上がった・120日以上の休み)/ F4 出遅れが2回以上(前の5走)
    G1 勝ち切れない(前の中央4〜5走で 1着0回・3着内3回以上) (第5回)  単勝は向き -、複勝は向き +
    H1 前走 ハイペースを先行して6着以下(前走で最初のコーナーの位置 0.25 以下、前半(タイム - 上がり3F)が
       同じ場・芝ダ・距離・良/道悪の先行馬のうち速いほう 1/4) (第1回・第3回・第12回)    向き +
    H2 前走 ゆっくりのペースを先行して6着以下(前半が遅いほう半分)(物差し)                 向き - (本当に弱い)
    I1 逃げ馬(前の中央2〜5走の半分以上で最初のコーナー1番手)が1頭だけ (第8回)            向き +
    I2 逃げ馬が2頭以上のレースの逃げ馬 (第8回 譲れない馬どうしの競り合い)                 向き -
    I3 逃げ馬が2頭以上のレースの差し・追込(最初のコーナーの位置の平均 0.6 以上)              向き +
    J1 距離短縮(200m以上)・前走 4コーナー 0.3 以内で4着以下 (第10回「最後の200mを消す」は当てにならない)  向き -
    J2 距離延長(200m以上)・前走 最初のコーナー 0.6 以上で4着以下 (第10回 追走が楽になる)                  向き +
    K  その日の同じ場・芝ダの、前に終わったレース(2つ以上)の3着内の馬の4コーナーの位置 (第9回 トラックバイアス)。
       前残りの日(下 1/3)・ふつう・差しの日(上 1/3)ごとの、先行馬(位置の平均 0.25 以下)と差し・追込(0.6 以上)。
       前残りの日の先行馬は 向き +、差しの日の差し馬は 向き +(発走前に分かることだけを使う)
       前のレースの通過順は、その馬たちの次の馬柱から集める(次を走っていない馬は分からない)
    L1 前走 出遅れ(furi_check.py の F1)で、前の5走にもう1回ある (第11回 繰り返す)              向き -
    L2 前走 出遅れで、前の5走にほかに無い (第11回 一度きり)                                     向き +
    M1 前走 下がって盛り返した(furi_check.py の F2 ゆるめ)で、前の5走に 3着内か 0.3秒差以内がある (第11回 能力の裏付け)  向き +
    M2 同じで裏付けなし                                                                        向き -
  見るもの(furi_check.py と同じ):
    1. 3着内の数 / 市場の見込み(単勝・3連複・ワイドの確定オッズのロジスティック回帰。その年を除いて作る)。年ごと。
       ± は見込みが正しいときのぶれ(2σ)。1着の数 / 市場の見込み(同じ形の式を1着で作る)も。
    2. 3着内の数 / モデルの見込み(予想の p3。2024年〜)
    3. 単勝 50倍以下の 複勝・単勝の回収率と、同じオッズの帯の馬全部の回収率
  分け方が 30 近くあるので、偶然 2σ を超えるものが 1〜2 個はでる。5年のうち4年以上で同じ向きで、
  オッズの帯の物差しより複勝か単勝の回収率が上回り、100% を超えるものだけを「使える」とする"""
import math, os, sys, time
from collections import defaultdict
from datetime import date
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import keiba_logic as L
import keiba_push as PU
YS = ("2022", "2023", "2024", "2025", "2026")
t0 = time.time()
_JRA = {}


def is_jra(venue):
    if venue not in _JRA:
        vi = L.venue_info(venue)[1]
        _JRA[venue] = bool(vi) and vi[0] == "jra"
    return _JRA[venue]


def dt(s):
    return date(int(s[:4]), int(s[5:7]), int(s[8:10]))


def rel(r, i):
    ps, n = r.get("pass") or [], r.get("n") or 0
    if not ps or n < 6:
        return None
    return (ps[i] - 1) / (n - 1)


def heavy(b):
    return 1 if (b or "良")[:1] in ("重", "不") else 0


races = T.load_races()
races = [(d, rc) for d, rc in races if rc.get("center") == "jra"]
print("レース {} ({:.0f}秒)".format(len(races), time.time() - t0), flush=True)

# ---------------------------------------------------------------- 馬柱から集める表
PI = {}                                   # (日付, 場, 芝ダ, 距離, 馬番, 着順) -> (通過順, 頭数)
PACE = defaultdict(set)                   # (場, 芝ダ, 距離, 道悪) -> 先行馬の前半(同じレース・馬は1回)
for d, rc in races:
    for h in rc["horses"]:
        for r in h.get("past") or []:
            if not (r.get("date") and r.get("pass") and r.get("rank") and r.get("umaban")):
                continue
            k = (r["date"], r.get("venue"), r.get("surface"), r.get("dist"), r["umaban"], r["rank"])
            v = (tuple(r["pass"]), r.get("n"))
            PI[k] = v if PI.get(k, v) == v else None
            x = rel(r, 0)
            if x is not None and x <= 0.25 and r.get("time") and r.get("last3f") and is_jra(r.get("venue")):
                PACE[(r.get("venue"), r.get("surface"), r.get("dist"), heavy(r.get("baba")))].add(
                    (r["date"], r["umaban"], round(r["time"] - r["last3f"], 1)))
PQ = {}
for k, s in PACE.items():
    if len(s) >= 40:
        v = np.array([x[2] for x in s])
        PQ[k] = (np.percentile(v, 25), np.percentile(v, 50))
print("通過順 {} / ペースの表 {} ({:.0f}秒)".format(len(PI), len(PQ), time.time() - t0), flush=True)

# ---------------------------------------------------------------- トラックバイアス: その日の前のレースの3着内の4コーナーの位置
DAYR = defaultdict(list)
for d, rc in races:
    DAYR[(d, rc["venue"], rc["surface"])].append(rc)
TOP4 = {}                                 # rid -> 3着内の4コーナーの位置の平均
for (d, v, s), rcs in DAYR.items():
    iso = "{}-{}-{}".format(d[:4], d[4:6], d[6:])
    for rc in rcs:
        xs = []
        for i, u in enumerate(rc["result"]["order"][:3]):
            p = PI.get((iso, v, s, rc.get("dist"), u, i + 1))
            if p and p[1] and p[1] >= 6:
                xs.append((p[0][-1] - 1) / (p[1] - 1))
        if len(xs) >= 2:
            TOP4[rc["id"]] = sum(xs) / len(xs)
base4 = {s: np.mean([TOP4[rc["id"]] for d, rc in races if rc["surface"] == s and rc["id"] in TOP4]) for s in ("芝", "ダ")}
BIAS = {}
for (d, v, s), rcs in DAYR.items():
    rcs = sorted(rcs, key=lambda x: (x.get("start") or "", x["id"]))
    for i, rc in enumerate(rcs):
        prev = [TOP4[x["id"]] for x in rcs[:i] if x["id"] in TOP4]
        if len(prev) >= 2:
            BIAS[rc["id"]] = sum(prev) / len(prev) - base4[s]
bv = np.array(list(BIAS.values()))
B_LO, B_HI = np.percentile(bv, 100 / 3), np.percentile(bv, 200 / 3)
print("3着内の4角の位置の平均 芝 {:.3f} ダ {:.3f} / バイアスが分かるレース {} (下1/3 {:.3f} 上1/3 {:.3f})".format(
    base4["芝"], base4["ダ"], len(BIAS), B_LO, B_HI), flush=True)


def slow_start(runs, i):
    """runs[i] が出遅れ(furi_check.py の F1 と同じ): 最初のコーナー 0.6 以上で、ほかの走りの平均より 0.35 以上うしろ"""
    x = rel(runs[i], 0)
    o = [rel(r, 0) for j, r in enumerate(runs[:5]) if j != i and rel(r, 0) is not None]
    return x is not None and len(o) >= 2 and x >= 0.6 and x - sum(o) / len(o) >= 0.35


def flags_of(h, rc, iso):
    past = [r for r in (h.get("past") or []) if (r.get("date") or "9") < iso]
    cp = [r for r in past if r.get("surface") in ("芝", "ダ") and is_jra(r.get("venue"))]
    f = {}
    r0 = past[0] if past else None
    ok0 = bool(r0 and r0.get("surface") in ("芝", "ダ") and is_jra(r0.get("venue")) and (r0.get("n") or 0) >= 8
               and r0.get("rank") and (dt(iso) - dt(r0["date"])).days <= 180)
    surf, dist = rc["surface"], rc.get("dist") or 0
    pos = [rel(r, 0) for r in cp[:5] if rel(r, 0) is not None]
    pos_m = sum(pos) / len(pos) if len(pos) >= 2 else None
    nige = len(cp[:5]) >= 2 and sum(1 for r in cp[:5] if (r.get("pass") or [0])[0] == 1) / len(cp[:5]) >= 0.5
    if ok0:
        rk, mg = r0["rank"], r0.get("margin")
        f["A1"] = rk >= 6 and mg is not None and mg <= 0.5
        f["A2"] = rk >= 6 and mg is not None and mg > 1.0
        f["B1"] = heavy(r0.get("baba")) == 1 and rk >= 6 and r0.get("surface") == surf and (rc.get("baba") or "良")[:1] == "良"
        f["C1"] = (abs(dist - (r0.get("dist") or 0)) >= 200 and rk >= 6
                   and any(r.get("surface") == surf and abs((r.get("dist") or 0) - dist) <= 100 and (r.get("rank") or 99) <= 3
                           for r in past[1:]))
        x0, x4 = rel(r0, 0), rel(r0, -1)
        pq = PQ.get((r0.get("venue"), r0.get("surface"), r0.get("dist"), heavy(r0.get("baba"))))
        if x0 is not None and x0 <= 0.25 and rk >= 6 and pq and r0.get("time") and r0.get("last3f"):
            fr = round(r0["time"] - r0["last3f"], 1)
            f["H1"] = fr <= pq[0]
            f["H2"] = fr >= pq[1]
        f["J1"] = dist <= (r0.get("dist") or 0) - 200 and x4 is not None and x4 <= 0.3 and rk >= 4
        f["J2"] = dist >= (r0.get("dist") or 0) + 200 and x0 is not None and x0 >= 0.6 and rk >= 4
        if slow_start(past, 0):
            again = any(slow_start(past, i) for i in range(1, min(5, len(past))))
            f["L1"], f["L2"] = again, not again
        ps, n = r0.get("pass") or [], r0.get("n") or 0
        if len(ps) >= 2:
            need = max(2, math.ceil(n / 6))
            drop = [i for i in range(len(ps) - 1) if ps[i + 1] - ps[i] >= need]
            if any(rk <= max(ps[i + 1:]) - 2 for i in drop):
                back = any((r.get("rank") or 99) <= 3 or (r.get("margin") is not None and r["margin"] <= 0.3) for r in past[1:5])
                f["M1"], f["M2"] = back, not back
    same = [r for r in cp if r.get("venue") == rc["venue"] and r.get("surface") == surf and r.get("dist") == dist
            and (r.get("rank") or 99) <= 3]
    if len(same) >= 2:
        f["D"] = True
    elif sum(1 for r in cp if r.get("surface") == surf and (r.get("rank") or 99) <= 3) >= 2:
        f["D3"] = True
    ran = [r for r in cp if r.get("venue") == rc["venue"] and r.get("surface") == surf and r.get("dist") == dist]
    f["D5"] = len(ran) >= 2 and not any((r.get("rank") or 99) <= 3 for r in ran)
    if len(past) >= 2:
        f["E1"] = surf == "ダ" and all(r.get("surface") == "芝" for r in past)
        f["E2"] = surf == "芝" and all(r.get("surface") == "ダ" for r in past)
        f["E1t"] = any((r.get("rank") or 99) <= 3 for r in past)
    if past:
        c1 = bool(cp) and cp[0].get("rank") == 1 and cp[0].get("margin") is not None and cp[0]["margin"] <= -0.5
        c2 = pos_m is not None and pos_m >= 0.5
        c3 = (not any(r.get("surface") == surf for r in past)
              or not any(r.get("surface") == surf and abs((r.get("dist") or 0) - dist) <= 200 for r in past)
              or (rc.get("cls") is not None and cp and cp[0].get("cls") is not None and rc["cls"] > cp[0]["cls"])
              or (dt(iso) - dt(past[0]["date"])).days >= 120)
        c4 = sum(1 for i in range(min(5, len(past))) if slow_start(past, i)) >= 2
        f["Fx"] = (c1, c2, c3, c4)
    c5 = cp[:5]
    if len(c5) >= 4:
        f["G1"] = sum(1 for r in c5 if r.get("rank") == 1) == 0 and sum(1 for r in c5 if (r.get("rank") or 99) <= 3) >= 3
    f["pos_m"] = pos_m
    f["nige"] = nige
    return f


# ---------------------------------------------------------------- 今回のレースの馬
rows, FL, MK = [], [], []
for d, rc in races:
    res = rc["result"]
    od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
    hs = [h for h in rc["horses"] if not h.get("scratched") and h["umaban"] in od]
    if len(hs) < 5 or not (res.get("payout") or {}).get("複勝"):
        continue
    iso = "{}-{}-{}".format(d[:4], d[4:6], d[6:])
    top3, win = set(res["order"][:3]), res["order"][0]
    pay = res["payout"]
    nk = {int(u): v for u, v in (res.get("ninki") or {}).items()}
    p3 = {x["umaban"]: x.get("p3") for x in ((rc.get("pred") or {}).get("horses") or [])}
    tp = rc.get("trio_pair_final") or {}; wf = rc.get("wide_final") or {}
    ts, ws = defaultdict(float), defaultdict(float)
    for key, v in tp.items():
        for t in key.split("-"):
            ts[int(t)] += v
    for key, v in wf.items():
        if v and v[0] > 1:
            for t in key.split("-"):
                ws[int(t)] += 2 / (v[0] + v[1])
    us = [h["umaban"] for h in hs]
    q = np.array([1 / od[u] for u in us]); q = q / q.sum()
    zq = PU.zs([float(np.log(v)) for v in q])
    zt = PU.zs([float(np.log(ts[u])) if ts.get(u) else None for u in us])
    zw = PU.zs([float(np.log(ws[u])) if ws.get(u) else None for u in us])
    pre = [flags_of(h, rc, iso) for h in hs]
    nige_n = sum(fl["nige"] for fl in pre)
    for i, h in enumerate(hs):
        u = h["umaban"]
        fl = pre[i]
        if fl["nige"]:
            fl["I1"], fl["I2"] = nige_n == 1, nige_n >= 2
        fl["I3"] = fl["pos_m"] is not None and fl["pos_m"] >= 0.6 and nige_n >= 2
        fl["fav"] = nk.get(u) == 1
        bias = BIAS.get(rc["id"])
        if bias is not None and fl["pos_m"] is not None:
            day = 0 if bias <= B_LO else 2 if bias >= B_HI else 1
            if fl["pos_m"] <= 0.25:
                fl["K"] = ("先行", day)
            elif fl["pos_m"] >= 0.6:
                fl["K"] = ("差し", day)
        rows.append((rc["id"], d[:4], int(u in top3), int(u == win), od[u], (pay.get("複勝") or {}).get(str(u), 0),
                     (pay.get("単勝") or {}).get(str(u), 0), p3.get(u), u))
        FL.append(fl)
        MK.append([np.log(q[i]), np.log(q[i]) ** 2, zq[i], zt[i], zw[i]])
print("馬 {} ({:.0f}秒)".format(len(rows), time.time() - t0), flush=True)

yr = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows], float); yw = np.array([r[3] for r in rows], float)
odds = np.array([r[4] for r in rows]); fuku = np.array([r[5] for r in rows], float); tan = np.array([r[6] for r in rows], float)
pm = np.array([np.nan if r[7] is None else r[7] for r in rows])
X = np.array(MK)


def fit_lr(Xf, yy, l2=1.0, it=30):
    Xf = np.hstack([np.ones((len(Xf), 1)), Xf]); w = np.zeros(Xf.shape[1])
    R = np.eye(Xf.shape[1]) * l2; R[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-Xf @ w)); g = Xf.T @ (p - yy) + R @ w
        H = (Xf * (p * (1 - p))[:, None]).T @ Xf + R
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


pmk, pwk = np.zeros(len(rows)), np.zeros(len(rows))
for yy in YS:
    te = yr == yy
    Xt = np.hstack([np.ones((te.sum(), 1)), X[te]])
    pmk[te] = 1 / (1 + np.exp(-(Xt @ fit_lr(X[~te], y[~te]))))
    pwk[te] = 1 / (1 + np.exp(-(Xt @ fit_lr(X[~te], yw[~te]))))

BIN = np.digitize(odds, [2, 3, 5, 7, 10, 15, 20, 30, 50])
ok50 = odds <= 50
base_f = {b: fuku[ok50 & (BIN == b)].mean() for b in set(BIN[ok50])}
base_t = {b: tan[ok50 & (BIN == b)].mean() for b in set(BIN[ok50])}
SUM = []


def show(name, m, side=""):
    m = np.asarray(m, bool)
    if m.sum() < 30:
        print("\n  {}  {}頭(少ない)".format(name, m.sum()))
        return
    a, e = y[m].sum(), pmk[m].sum()
    sd = 2 * math.sqrt((pmk[m] * (1 - pmk[m])).sum()) / e
    aw, ew = yw[m].sum(), pwk[m].sum()
    sdw = 2 * math.sqrt((pwk[m] * (1 - pwk[m])).sum()) / ew
    ys = [(y[m & (yr == k)].sum() / pmk[m & (yr == k)].sum()) if (m & (yr == k)).sum() >= 30 else None for k in YS]
    up = sum(1 for v in ys if v is not None and v > 1); dn = sum(1 for v in ys if v is not None and v < 1)
    mm = m & ~np.isnan(pm) & (yr >= "2024")
    b = m & ok50
    ef = np.mean([base_f[k] for k in BIN[b]]) if b.sum() else float("nan")
    et = np.mean([base_t[k] for k in BIN[b]]) if b.sum() else float("nan")
    print("\n  {} {}  {}頭・3着内 {:.1%}・単勝の中央値 {:.1f}倍".format(name, side, m.sum(), y[m].mean(), np.median(odds[m])))
    print("    3着内 実際/市場 {:.3f} ±{:.3f} [{}]  1着 実際/市場 {:.3f} ±{:.3f}".format(
        a / e, sd, " ".join("{:5s}".format("{:.2f}".format(v)) if v is not None else "    -" for v in ys), aw / ew, sdw))
    if mm.sum() >= 30:
        print("    3着内 実際/モデル {:.3f}(2024〜 {}頭)".format(y[mm].sum() / pm[mm].sum(), mm.sum()))
    if b.sum():
        print("    単勝50倍以下 {}頭: 複勝 {:.1f}%(同じ帯 {:.1f}%) 単勝 {:.1f}%(同じ帯 {:.1f}%)".format(
            b.sum(), fuku[b].mean(), ef, tan[b].mean(), et))
    SUM.append((name, side, m.sum(), a / e, sd, up, dn, aw / ew, fuku[b].mean() if b.sum() else 0, ef,
                tan[b].mean() if b.sum() else 0, et))


def col(k):
    return np.array([bool(f.get(k)) for f in FL])


fav = col("fav")
fx = [f.get("Fx") for f in FL]
print("\n■ コラムの考えごとの次のレース(中央 2022〜2026年 {}頭)".format(len(rows)))
print("  [ ] は年ごとの 3着内 実際/市場(2022〜2026)。± は 2σ")
show("全部", np.ones(len(rows), bool))
show("A1 前走6着以下・着差0.5秒以内", col("A1"), "+")
show("A2 前走6着以下・着差1.0秒超(物差し)", col("A2"))
show("B1 前走 重・不良で6着以下 → 今回 良", col("B1"), "+")
show("C1 前走 距離替わりで6着以下 → 3着内がある距離に戻る", col("C1"), "+")
show("D1 同じコースで3着内2回以上・単勝5倍以下", col("D") & (odds <= 5), "-")
show("D2 同じコースで3着内2回以上・単勝5倍超", col("D") & (odds > 5), "+")
show("E1 初ダート", col("E1"))
show("E2 初芝", col("E2"))
show("F0 1番人気ぜんぶ(物差し)", fav)
for j, lab in enumerate(["F1 1番人気・前走 0.5秒以上の差で勝った", "F2 1番人気・うしろから行く", "F3 1番人気・初めての条件",
                         "F4 1番人気・出遅れ2回以上"]):
    show(lab, fav & np.array([bool(x and x[j]) for x in fx]), "-")
show("F5 1番人気・F1〜F4 のどれもない", fav & np.array([bool(x) and not any(x) for x in fx]), "+")
show("G1 勝ち切れない(前の4〜5走 1着0回・3着内3回以上)", col("G1"), "単-/複+")
show("H1 前走 ハイペースを先行して6着以下", col("H1"), "+")
show("H2 前走 ゆっくりのペースを先行して6着以下(物差し)", col("H2"), "-")
show("I1 逃げ馬が1頭だけ", col("I1"), "+")
show("I2 逃げ馬が2頭以上のレースの逃げ馬", col("I2"), "-")
show("I3 逃げ馬が2頭以上のレースの差し・追込", col("I3"), "+")
show("J1 距離短縮・前走 4角で前にいて4着以下", col("J1"), "-")
show("J2 距離延長・前走 序盤うしろで4着以下", col("J2"), "+")
K = [f.get("K") for f in FL]
for st in ("先行", "差し"):
    for day, lab in ((0, "前残りの日"), (1, "ふつうの日"), (2, "差しの日")):
        sd = "+" if (st, day) in (("先行", 0), ("差し", 2)) else ""
        show("K {} {}".format(lab, st), np.array([k == (st, day) for k in K]), sd)
show("L1 前走 出遅れ・前の5走にもう1回", col("L1"), "-")
show("L2 前走 出遅れ・一度きり", col("L2"), "+")
show("M1 前走 下がって盛り返した・裏付けあり", col("M1"), "+")
show("M2 前走 下がって盛り返した・裏付けなし", col("M2"), "-")

print("\n■ まとめ(3着内 実際/市場・2σ・上回った年/下回った年・1着 実際/市場・複勝 回収率(同じ帯)・単勝 回収率(同じ帯))")
for s in SUM:
    print("  {:44s} {:3s} {:6d}頭 {:.3f}±{:.3f} {}/{} 1着 {:.3f}  複 {:5.1f}({:5.1f}) 単 {:5.1f}({:5.1f})".format(*s))
# ---------------------------------------------------------------- 後から足した確かめ(結果を見てから。上の分け方は変えていない)
print("\n■ 後から足した確かめ(結果を見てから足した。上と同じ物差し)")
pm_ = np.array([f["pos_m"] if f["pos_m"] is not None else np.nan for f in FL])
show("脚質: 先行(位置の平均 0.25 以下)", pm_ <= 0.25)
show("脚質: 中ほど(0.25〜0.6)", (pm_ > 0.25) & (pm_ < 0.6))
show("脚質: 差し・追込(0.6 以上)", pm_ >= 0.6)
show("脚質: 分からない(前の中央の走りが2回未満)", np.isnan(pm_))
show("逃げ馬ぜんぶ(I1 + I2)", col("nige"))
show("D 同じコースで3着内2回以上(人気を問わない)", col("D"))
show("D3 同じ芝ダで3着内2回以上・同じコースでは2回未満(物差し)", col("D3"))
show("D5 同じコースを2回以上走って3着内0回", col("D5"))
show("E1 初ダート・単勝10倍以下", col("E1") & (odds <= 10))
show("E1 初ダート・単勝10倍超", col("E1") & (odds > 10))
show("E1 初ダート・前の芝で3着内あり", col("E1") & col("E1t"))
show("E1 初ダート・前の芝で3着内なし", col("E1") & ~col("E1t"))
# トラックバイアスが同じ日の次のレースにも続くか(そのレースの3着内の4角の位置とのつながり)
pairs = [(BIAS[r], TOP4[r] - base4[s]) for (d, v, s), rcs in DAYR.items() for rc in rcs
         for r in [rc["id"]] if r in BIAS and r in TOP4]
a = np.array(pairs)
print("\n  トラックバイアスが続くか: 前のレースから見たバイアスと、そのレースの3着内の4角の位置(平均からのずれ)の相関 {:.3f}({}レース)".format(
    np.corrcoef(a[:, 0], a[:, 1])[0, 1], len(a)))
for lo, hi, lab in ((-9, B_LO, "前残りの日"), (B_LO, B_HI, "ふつうの日"), (B_HI, 9, "差しの日")):
    m = (a[:, 0] > lo) & (a[:, 0] <= hi)
    print("    {} {}レース: そのレースの3着内の4角の位置 平均からのずれ {:+.3f}".format(lab, m.sum(), a[m, 1].mean()))
for st in ("先行", "差し"):
    for day, lab in ((0, "前残りの日"), (1, "ふつうの日"), (2, "差しの日")):
        m = np.array([k == (st, day) for k in K])
        print("    {} {}: 3着内 {:.1%}・市場の見込み {:.1%}・単勝の中央値 {:.1f}倍".format(
            lab, st, y[m].mean(), pmk[m].mean(), np.median(odds[m])))
# 後押しの買い目の馬(x。oshi_past.json の、その年を除いて作った式のもの。2022年〜2026-11-14)の中で分けると
import json
OX = json.load(open(os.path.join(HERE, "..", "..", "keiba", "oshi_past.json"), encoding="utf-8"))["x"]
isx = np.array([r[8] in (OX.get(r[0]) or []) for r in rows])
print("\n  後押しの x {}頭(単勝50倍以下 {}頭): 複勝 {:.1f}%・単勝 {:.1f}%".format(
    isx.sum(), (isx & ok50).sum(), fuku[isx & ok50].mean(), tan[isx & ok50].mean()))
for lab, m in (("D 同じコースで3着内2回以上", col("D")), ("E1 初ダート", col("E1")), ("E2 初芝", col("E2")),
               ("逃げ馬", col("nige")), ("G1 勝ち切れない", col("G1")), ("C1 距離が戻る", col("C1")),
               ("H1 ハイペース先行で崩れた", col("H1")), ("M 下がって盛り返した", col("M1") | col("M2")),
               ("L1 出遅れ繰り返し", col("L1"))):
    b = isx & ok50 & m
    o = isx & ok50 & ~m
    if b.sum():
        print("    {:24s} {:4d}頭 3着内 実際/市場 {:.3f} 複勝 {:6.1f}% 単勝 {:6.1f}%  / それ以外 {:4d}頭 {:.3f} 複勝 {:5.1f}% 単勝 {:5.1f}%".format(
            lab, b.sum(), y[b].sum() / pmk[b].sum(), fuku[b].mean(), tan[b].mean(), o.sum(), y[o].sum() / pmk[o].sum(),
            fuku[o].mean(), tan[o].mean()))
print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

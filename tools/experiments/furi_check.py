"""前走で不利を受けた(ように見える)馬は、次のレースで市場(オッズ)やモデルの見込みより来るか(中央 2022〜2026年)
  python tools/experiments/furi_check.py
  本当の不利の記録(JRA の「競走中の出来事」・netkeiba の備考)は手元に無い。馬柱の前走(通過順・上がり3F・着順・人気)から、
  不利を受けたときに出やすい負け方を先に決めて分ける(良く見える分け方を探さない):
    F1 出遅れ    … 前走の最初のコーナーの位置(頭数で割る)が、その前の走りの平均より 0.35 以上うしろで、うしろ4割にいた
    F2 下がって盛り返した … 前走でコーナーの間に max(3, 頭数の1/4) 以上下がり、そのあと 3つ以上盛り返して入った
                            (挟まれた・ぶつかった・つまずいた・前が詰まった ときに出る形。ばてて下がっただけの馬は入らない)
    F3 脚を余した … 前走の上がり3F がそのレースで2位以内(同じレースの馬の馬柱から集める)なのに4着以下
    F4 人気で大敗(参考)… 前走 3番人気以内で6着以下
    F2 ゆるめ(参考)… F2 の境目をゆるめた形(max(2, 頭数の1/6) 以上下がり、2つ以上盛り返した)。F2 の差が数のぶれかを見る
    下がったまま(物差し)… F2 ゆるめと同じだけ下がったが、盛り返さなかった(ばてた・位置が悪かっただけの馬。盛り返したことが効いているかを見る)
    いずれか   … F1〜F3 のどれか
  前走 = 馬柱のいちばん新しい走り(中央・芝ダ・8頭以上・180日以内)。今回のレースは中央・芝ダ・結果あり。
  見るもの:
    1. 次のレースの3着内が、市場の見込み(単勝・3連複・ワイドの確定オッズのロジスティック回帰。その年を除いて作る)・
       モデルの見込み(予想の p3。2024年〜)より多いか(実際 / 見込み。年ごと)
    2. 単勝 50倍以下の 複勝・単勝の回収率と、同じオッズの帯の馬全部の回収率(オッズをそろえた物差し)"""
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
FLAGS = ["F1 出遅れ", "F2 下がって盛り返した", "F3 脚を余した", "いずれか(F1〜F3)", "F4 人気で大敗(参考)", "F2 ゆるめ(参考)", "下がったまま(物差し)"]
t0 = time.time()


def is_jra(venue):
    vi = L.venue_info(venue)[1]
    return bool(vi) and vi[0] == "jra"


def dt(s):
    return date(int(s[:4]), int(s[5:7]), int(s[8:10]))


races = T.load_races()
races = [(d, rc) for d, rc in races if rc.get("center") == "jra"]
print("レース {} ({:.0f}秒)".format(len(races), time.time() - t0), flush=True)

# ---------------------------------------------------------------- 前のレースの上がり3F(同じレースを走った馬の馬柱から集める)
l3 = defaultdict(dict)        # (日付, 場, レース名, 距離) -> 馬番 -> 上がり3F
for d, rc in races:
    for h in rc["horses"]:
        for r in h.get("past") or []:
            if r.get("last3f") and r.get("umaban") and r.get("date"):
                l3[(r["date"], r.get("venue"), r.get("race_name"), r.get("dist"))][r["umaban"]] = r["last3f"]
print("前のレース {} ({:.0f}秒)".format(len(l3), time.time() - t0), flush=True)


def flags_of(h, iso):
    """前走の負け方。前走が条件に合わなければ None"""
    past = [r for r in (h.get("past") or []) if (r.get("date") or "9") < iso]
    if not past:
        return None
    r = past[0]
    n, rk, ps = r.get("n") or 0, r.get("rank"), r.get("pass") or []
    if (r.get("surface") not in ("芝", "ダ") or not is_jra(r.get("venue")) or n < 8 or not rk
            or (dt(iso) - dt(r["date"])).days > 180):
        return None
    f = [False] * 7
    # F1 出遅れ: 最初のコーナーの位置が、その前の走りの平均よりずっとうしろ
    rel = lambda x: (x["pass"][0] - 1) / max((x.get("n") or 2) - 1, 1)
    others = [rel(x) for x in past[1:5] if x.get("pass") and (x.get("n") or 0) >= 6]
    if ps and len(others) >= 2:
        r0 = rel(r)
        f[0] = r0 >= 0.6 and r0 - sum(others) / len(others) >= 0.35
    # F2 コーナーの間で大きく下がって、そのあと盛り返した
    if len(ps) >= 2:
        need = max(3, math.ceil(n / 4))
        for i in range(len(ps) - 1):
            if ps[i + 1] - ps[i] >= need and rk <= max(ps[i + 1:]) - 3:
                f[1] = True
                break
    # F3 上がり3F が2位以内なのに4着以下(同じレースの馬の上がりが6割以上そろったときだけ)
    pool = l3.get((r["date"], r.get("venue"), r.get("race_name"), r.get("dist"))) or {}
    if r.get("last3f") and len(pool) >= 0.6 * n and rk >= 4:
        f[2] = sum(1 for v in pool.values() if v < r["last3f"]) + 1 <= 2
    f[3] = f[0] or f[1] or f[2]
    f[4] = bool(r.get("ninki")) and r["ninki"] <= 3 and rk >= 6
    if len(ps) >= 2:
        need = max(2, math.ceil(n / 6))
        drop = [i for i in range(len(ps) - 1) if ps[i + 1] - ps[i] >= need]
        f[5] = any(rk <= max(ps[i + 1:]) - 2 for i in drop)
        f[6] = bool(drop) and not f[5]
    return f


# ---------------------------------------------------------------- 今回のレースの馬
rows = []                        # 馬ごと: [rid, 年, 3着内, 単勝, 複勝の払戻, 単勝の払戻, モデル p3] + 旗
FL, MK = [], {}                  # 旗、市場の材料(レースごと)
for d, rc in races:
    res = rc["result"]
    od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
    hs = [h for h in rc["horses"] if not h.get("scratched") and h["umaban"] in od]
    if len(hs) < 5 or not (res.get("payout") or {}).get("複勝"):
        continue
    iso = "{}-{}-{}".format(d[:4], d[4:6], d[6:])
    top3 = set(res["order"][:3])
    pay = res["payout"]
    p3 = {x["umaban"]: x.get("p3") for x in ((rc.get("pred") or {}).get("horses") or [])}
    # 市場の材料(ped_check.py と同じ): log q・その2乗・zq・3連複の組の強さ・ワイド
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
    for i, h in enumerate(hs):
        u = h["umaban"]
        fl = flags_of(h, iso)
        if fl is None:
            continue
        rows.append((rc["id"], d[:4], int(u in top3), od[u], (pay.get("複勝") or {}).get(str(u), 0),
                     (pay.get("単勝") or {}).get(str(u), 0), p3.get(u)))
        FL.append(fl)
        MK[len(rows) - 1] = [np.log(q[i]), np.log(q[i]) ** 2, zq[i], zt[i], zw[i]]
print("馬 {} ({:.0f}秒)".format(len(rows), time.time() - t0), flush=True)

yr = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows], float)
odds = np.array([r[3] for r in rows]); fuku = np.array([r[4] for r in rows], float); tan = np.array([r[5] for r in rows], float)
pm = np.array([np.nan if r[6] is None else r[6] for r in rows])
F = np.array(FL); X = np.array([MK[i] for i in range(len(rows))])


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


pmk = np.zeros(len(rows))
for yy in YS:
    te = yr == yy
    w = fit_lr(X[~te], y[~te])
    pmk[te] = 1 / (1 + np.exp(-(np.hstack([np.ones((te.sum(), 1)), X[te]]) @ w)))

# オッズの帯ごとの回収率(物差し)
BIN = np.digitize(odds, [2, 3, 5, 7, 10, 15, 20, 30, 50])
ok50 = odds <= 50
base_f = {b: fuku[ok50 & (BIN == b)].mean() for b in set(BIN[ok50])}
base_t = {b: tan[ok50 & (BIN == b)].mean() for b in set(BIN[ok50])}


def yrs(fn, m):
    return " ".join("{:5s}".format(fn(m & (yr == yy))) if (m & (yr == yy)).sum() >= 30 else "    -" for yy in YS)


print("\n■ 前走の負け方ごとの次のレース(中央 2022〜2026年。前走が条件に合う {}頭)".format(len(rows)))
print("  実際/市場 = 3着内の数 ÷ 市場の見込みの合計(その年を除いて作った式)。実際/モデル は予想の p3 がある馬(2024年〜)")
for j, name in enumerate(FLAGS + ["全部"]):
    m = F[:, j] if j < len(FLAGS) else np.ones(len(rows), bool)
    mm = m & ~np.isnan(pm) & (yr >= "2024")
    r_mk = lambda k: "{:.2f}".format(y[k].sum() / pmk[k].sum())
    r_md = lambda k: "{:.2f}".format(y[k].sum() / pm[k].sum()) if (~np.isnan(pm[k])).all() and k.sum() else "-"
    print("\n  {}  {}頭({:.1%})・3着内 {:.1%}".format(name, m.sum(), m.mean(), y[m].mean()))
    print("    実際/市場 {:.3f} [{}]".format(y[m].sum() / pmk[m].sum(), yrs(r_mk, m)))
    if mm.sum():
        print("    実際/モデル {:.3f} [{}](2024〜)".format(y[mm].sum() / pm[mm].sum(), yrs(r_md, mm)))
    b = m & ok50
    if b.sum():
        ef = np.mean([base_f[k] for k in BIN[b]]); et = np.mean([base_t[k] for k in BIN[b]])
        print("    単勝50倍以下 {}頭: 複勝 {:.1f}%(同じオッズの帯 {:.1f}%)[{}] / 単勝 {:.1f}%(同じ帯 {:.1f}%)[{}]".format(
            b.sum(), fuku[b].mean(), ef, yrs(lambda k: "{:.0f}".format(fuku[k].mean()), b),
            tan[b].mean(), et, yrs(lambda k: "{:.0f}".format(tan[k].mean()), b)))
# 重なり
print("\n  重なり: F1かつF2 {} / F1かつF3 {} / F2かつF3 {}".format((F[:, 0] & F[:, 1]).sum(), (F[:, 0] & F[:, 2]).sum(), (F[:, 1] & F[:, 2]).sum()))
# 人気の帯で分けて(いずれか)
print("\n■ いずれか(F1〜F3)・F2 ゆるめを今回の人気で分けると(実際/市場・複勝の回収率と同じ帯)")
nk_cut = [(1, 3, "単勝3倍以下"), (3.0001, 10, "単勝3〜10倍"), (10.0001, 50, "単勝10〜50倍")]
for lo, hi, lab in nk_cut:
    for j in (3, 5, len(FLAGS)):
        m = (F[:, j] if j < len(FLAGS) else np.ones(len(rows), bool)) & (odds >= lo) & (odds <= hi)
        if not m.sum():
            continue
        ef = np.mean([base_f[k] for k in BIN[m]])
        print("  {:10s} {:8s} {:6d}頭 実際/市場 {:.3f} [{}] 複勝 {:.1f}%(同じ帯 {:.1f}%)".format(
            lab, {3: "いずれか", 5: "F2ゆるめ"}.get(j, "全部"), m.sum(), y[m].sum() / pmk[m].sum(),
            yrs(lambda k: "{:.2f}".format(y[k].sum() / pmk[k].sum()), m), fuku[m].mean(), ef))
print("\nかかった時間 {:.0f}分".format((time.time() - t0) / 60))

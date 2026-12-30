"""後押しの式(keiba/push_model.json)を作る。毎週の学び直しで、tools/train_model.py のあとに回す(中央だけ)。
  KEIBA_CACHE=/tmp/keiba_dataset.pkl python tools/train_push.py
  train_model.py が作った材料(KEIBA_CACHE)と、結果・確定オッズ(keiba/days)を使う。2022年〜の中央。

  式(keiba_push.py に説明):
   1着 … 条件つきロジット。土台 = 単勝オッズ(曲がりも)+ 3連複・ワイドから見た馬ごとの強さ。これに評価値(レースの中でそろえた値)を足す
   2頭とも3着内 … 組ごとのロジスティック回帰。土台 = 3連複から見た組の確率(曲がりも)+ ワイドのオッズ + 2頭の単勝オッズ。
                  これに 2頭の評価値の合計を足す
   評価値の重みは縮める(L2)。後押し = 評価値の分だけ(オッズの分は入れない)
  保存するもの: 全部の年で作った重み / 境目(単勝20倍以下の馬の後押しの上5%など・モデルの買い目を3つに分ける)/
               成績(その年を除いて作った式で、その年を確かめたもの。アプリに出す)/
               後押しの買い目(馬連: 後押しが上5%の馬 × 1番人気。keiba_logic.oshi_picks)の日ごとの成績(days)
  keiba/oshi_past.json にも保存: 予想に後押しが入る前の日(keiba.PUSH_FROM より前)のレースごとの、後押しの買い目の馬(x)と
               モデルの買い目の後押しの強さ(m)。その年を除いて作った式のもの(days と同じ)。アプリが過去の日を開いたときに出す
  keiba/chaos_model.json の chaos_push も作る(2026-11-26): 後押しも使う荒れ度(1番人気が3着に来ない確率)の式。
               オッズだけの式(chaos。tools/chaos_fit.py)より当たる(tools/experiments/fav_fly.py)。後押しは、その年を除いて作った式のもの
  python tools/train_push.py --chaos-only   # 荒れ度の式だけ作る(push_model.json・oshi_past.json は書かない)"""
import gc, json, os, pickle, sys, time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import train_model as T
import keiba_logic as L
import keiba_push as PU
import keiba_final as F

L2 = 100.0
PT = L.PRE["pt"]
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def build(rows, races, log=print):
    """材料と結果から、式を作るための表にする"""
    info = {rc["id"]: rc for d, rc in races}
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if r["f"].get("center") == 0 and r["rid"] in info:
            by[r["rid"]].append(i)
    names = PU.candidates([rows[i]["f"] for ix in by.values() for i in ix])
    D = dict(rid=[], year=[], date=[], sizes=[], names=names)
    H = defaultdict(list); Z = []; P = defaultdict(list); psz = []
    k0 = 0
    for rid in sorted(by, key=lambda x: (rows[by[x][0]]["date"], x)):
        rc = info[rid]; res = rc["result"]; order = res.get("order") or []
        od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
        ix = [i for i in by[rid] if rows[i]["u"] in od]
        if len(order) < 3 or len(ix) < 5 or order[0] not in {rows[i]["u"] for i in ix}:
            continue
        us = [rows[i]["u"] for i in ix]
        q = np.array([1 / od[u] for u in us]); q = q / q.sum()
        tp = rc.get("trio_pair_final") or {}; wf = rc.get("wide_final") or {}
        ts, ws = defaultdict(float), defaultdict(float)
        for key, v in tp.items():
            for t in key.split("-"):
                ts[int(t)] += v
        for key, v in wf.items():
            if v and v[0] > 1:
                for t in key.split("-"):
                    ws[int(t)] += 2 / (v[0] + v[1])
        fs = [rows[i]["f"] for i in ix]
        Z.append(np.array([PU.column(fs, nm) for nm in names]).T)
        zq = PU.zs([float(np.log(v)) for v in q])
        zt = PU.zs([float(np.log(ts[u])) if ts.get(u) else None for u in us]); zw = PU.zs([float(np.log(ws[u])) if ws.get(u) else None for u in us])
        pos = {}
        for j, u in enumerate(us):
            pos[u] = k0 + j
            H["u"].append(u); H["logq"].append(np.log(q[j])); H["zq"].append(zq[j]); H["zt"].append(zt[j]); H["zw"].append(zw[j])
            H["odds"].append(od[u]); H["win"].append(int(u == order[0]))
        top3 = set(order[:3]); pay = (res.get("payout") or {}).get("ワイド") or {}
        n = 0
        for key, v in wf.items():
            s = tp.get(key)
            if not s or not v or v[0] <= 1:
                continue
            a, b = (int(t) for t in key.split("-"))
            if a not in pos or b not in pos:
                continue
            P["ia"].append(pos[a]); P["ib"].append(pos[b]); P["pt"].append(min(PT * s, 0.98)); P["y"].append(int(a in top3 and b in top3))
            P["pay"].append(pay.get(key, 0) / 100.0); P["mid"].append((v[0] + v[1]) / 2); P["lo"].append(v[0]); P["hi"].append(v[1]); n += 1
        psz.append(n)
        D["rid"].append(rid); D["year"].append(rows[ix[0]]["date"][:4]); D["date"].append(rows[ix[0]]["date"]); D["sizes"].append(len(ix))
        k0 += len(ix)
    D["sizes"] = np.array(D["sizes"]); D["year"] = np.array(D["year"]); D["psz"] = np.array(psz)
    D["Z"] = np.vstack(Z); del Z
    keep = np.abs(D["Z"]).sum(axis=0) > 0
    D["Z"] = D["Z"][:, keep]; D["names"] = [nm for nm, k in zip(names, keep) if k]
    D["H"] = {k: np.array(v, dtype=float) for k, v in H.items()}
    D["P"] = {k: np.array(v, dtype=int if k in ("ia", "ib") else float) for k, v in P.items()}
    h = D["H"]
    D["BW"] = np.column_stack([h["logq"], h["logq"] ** 2, h["zq"], h["zt"], h["zw"]])
    p = D["P"]; x0 = lg(p["pt"]); xw = lg(np.minimum(0.775 / p["mid"], 0.98))
    D["BP"] = np.column_stack([np.ones(len(x0)), x0, x0 ** 2, xw, xw ** 2, h["zq"][p["ia"]] + h["zq"][p["ib"]], h["logq"][p["ia"]] + h["logq"][p["ib"]]])
    D["hyear"] = np.repeat(D["year"], D["sizes"]); D["pyear"] = np.repeat(D["year"], D["psz"])
    D["info"] = info
    log("中央 {}R・{}頭・組 {}点・評価値 {}個".format(len(D["rid"]), len(h["u"]), len(x0), len(D["names"])))
    return D


def fit_win(B, Z, y, sizes, l2=L2, full=False):
    """条件つきロジット(レースの中で1頭が勝つ)。土台 B は縮めず、評価値 Z の重みだけ縮める。-> 評価値の重み(full なら土台の重みも先に)"""
    F = np.column_stack([B, Z]); kb = B.shape[1]; k = F.shape[1]
    st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    R = np.eye(k) * l2; R[:kb, :kb] = 0
    b = np.zeros(k); b[0] = 1.0
    for _ in range(50):
        s = F @ b; s -= np.repeat(np.maximum.reduceat(s, st), sizes)
        e = np.exp(s); p = e / np.repeat(np.add.reduceat(e, st), sizes)
        Fp = F * p[:, None]; M = np.add.reduceat(Fp, st, axis=0)
        step = np.linalg.solve(Fp.T @ F - M.T @ M + R + 1e-8 * np.eye(k), F.T @ (y - p) - R @ b)
        b += step
        if np.abs(step).max() < 1e-7:
            break
    return b if full else b[kb:]


def fit_pair(B, ZP, y, l2=L2, full=False):
    """ロジスティック回帰(2頭とも3着内)。土台 B は縮めず、2頭の評価値の合計 ZP の重みだけ縮める。-> 評価値の重み(full なら土台の重みも先に)"""
    F = np.column_stack([B, ZP]); kb = B.shape[1]; k = F.shape[1]
    R = np.eye(k) * l2; R[:kb, :kb] = 0
    b = np.zeros(k)
    for _ in range(40):
        p = 1 / (1 + np.exp(-(F @ b)))
        step = np.linalg.solve((F * (p * (1 - p))[:, None]).T @ F + R + 1e-8 * np.eye(k), F.T @ (y - p) - R @ b)
        b += step
        if np.abs(step).max() < 1e-7:
            break
    return b if full else b[kb:]


def loyo(D, log=print):
    """年ごとに、その年を除いて作った式の後押し(馬ごと: 1着の式 w、2頭とも3着内の式 p)。
    D["pp_loyo"] に組ごとの2頭とも3着内の確率(土台 + 後押し。その年を除いて作った式)、D["pair_base"] に全部の年で作った組の式の土台の重みを残す。
    D["win_base"] は全部の年で作った1着の式の土台の重み(2026-11-29。アプリの期待値の表の単勝「後押し込み」)"""
    h, p = D["H"], D["P"]; Z = D["Z"]
    ZP = Z[p["ia"]] + Z[p["ib"]]
    kb = D["BP"].shape[1]
    w = np.zeros(len(Z)); q = np.zeros(len(Z)); pp = np.zeros(len(p["y"]))
    for yy in sorted(set(D["year"])):
        te = D["hyear"] == yy; tp_ = D["pyear"] == yy
        if (~te).sum() == 0:
            continue
        bw = fit_win(D["BW"][~te], Z[~te], h["win"][~te], D["sizes"][D["year"] != yy])
        bpf = fit_pair(D["BP"][~tp_], ZP[~tp_], p["y"][~tp_], full=True)
        w[te] = Z[te] @ bw; q[te] = Z[te] @ bpf[kb:]
        pp[tp_] = 1 / (1 + np.exp(-(D["BP"][tp_] @ bpf[:kb] + ZP[tp_] @ bpf[kb:])))
        log("  {}年を除いて作った".format(yy))
    kw = D["BW"].shape[1]
    bwf = fit_win(D["BW"], Z, h["win"], D["sizes"], full=True); bpf = fit_pair(D["BP"], ZP, p["y"], full=True)
    bw = bwf[kw:]; D["win_base"] = bwf[:kw]
    bp = bpf[kb:]; D["pair_base"] = bpf[:kb]; D["pp_loyo"] = pp
    del ZP; gc.collect()
    return w, q, bw, bp


def tab(lv, hit, pay, years):
    """強さ(0 弱い・1 ふつう・2 強い)ごとの 点数・的中・回収率(年ごとも)"""
    ys = sorted(set(years)); out = []
    for k in (0, 1, 2):
        m = lv == k
        out.append({"n": int(m.sum()), "hit": round(float(hit[m].mean()), 4) if m.any() else None,
                    "roi": round(float(100 * pay[m].mean()), 1) if m.any() else None,
                    "yr": [round(float(100 * pay[m & (years == y)].mean()), 0) if (m & (years == y)).any() else None for y in ys]})
    return out


def favp_stats(D, w, q, cuts, ys):
    """1番人気に押があるときの1番人気の単勝(L.favp_pick。境目は cuts の win_top・pair_top)の5年の成績と日ごとの成績。
    人気は確定オッズ。単勝の払戻が無いレースは数えない"""
    h = D["H"]; sizes = D["sizes"]; st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    wc, xc = cuts["win_top"][L.FAVP["w_q"]], cuts["pair_top"][L.FAVP["x_q"]]
    days = {}; oy = {y: [0, 0, 0] for y in ys}
    for g, (s0, n) in enumerate(zip(st, sizes)):
        tan = (D["info"][D["rid"][g]]["result"].get("payout") or {}).get("単勝")
        if not tan:
            continue
        us = h["u"][s0:s0 + n].astype(int)
        pk = L.favp_pick({int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}, {int(u): float(v) for u, v in zip(us, q[s0:s0 + n])},
                         {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}, wc, xc)
        if not pk:
            continue
        v = int(tan.get(str(pk["u"]), 0))
        d = days.setdefault(D["date"][g], [D["date"][g], 0, 0, 0])
        d[1] += 1; d[2] += int(v > 0); d[3] += v
        t = oy[D["year"][g]]; t[0] += 1; t[1] += v > 0; t[2] += v
    tn = sum(t[0] for t in oy.values())
    res = {"n": int(tn), "hit": round(sum(t[1] for t in oy.values()) / max(tn, 1), 4), "roi": round(sum(t[2] for t in oy.values()) / max(tn, 1), 1),
           "yn": [int(oy[y][0]) for y in ys], "yr": [round(oy[y][2] / max(oy[y][0], 1), 1) for y in ys]}
    return res, [days[k] for k in sorted(days)]


def stats(D, w, q, log=print):
    """境目と成績(その年を除いて作った式の後押しで)"""
    h, p = D["H"], D["P"]; sizes = D["sizes"]; st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    race_of = np.repeat(np.arange(len(sizes)), sizes); hy = D["hyear"]
    cuts, out = {}, {"years": sorted(set(D["year"]))}
    # 単勝(20倍以下の馬を、後押しの強さで)
    m = h["odds"] <= 20
    cuts["win_top"] = {str(k): round(float(np.quantile(w[m], k)), 4) for k in (0.2, 0.8, 0.9, 0.95)}
    ys = out["years"]; wt = {}
    for nm, sel in (("top5", m & (w >= cuts["win_top"]["0.95"])), ("top10", m & (w >= cuts["win_top"]["0.9"])), ("top20", m & (w >= cuts["win_top"]["0.8"])),
                    ("bottom20", m & (w <= cuts["win_top"]["0.2"])), ("all", m)):
        wt[nm] = {"n": int(sel.sum()), "hit": round(float(h["win"][sel].mean()), 4), "roi": round(float(100 * (h["win"][sel] * h["odds"][sel]).mean()), 1),
                  "yr": [round(float(100 * (h["win"][sel & (hy == y)] * h["odds"][sel & (hy == y)]).mean()), 0) for y in ys]}
    out["win_top"] = wt
    # 後押しの買い目: 後押しが上5%(L.OSHI["q"])の馬 x(1番人気でない・単勝 max_odds 倍以下)× 1番人気 の馬連。日ごとの成績も残す
    cut = cuts["win_top"][L.OSHI["q"]]
    days = {}; oy = {y: [0, 0, 0.0] for y in ys}; past_x = {}
    for g, (s0, n) in enumerate(zip(st, sizes)):
        us = h["u"][s0:s0 + n].astype(int); od = h["odds"][s0:s0 + n]
        push = {int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}
        pay = (D["info"][D["rid"][g]]["result"].get("payout") or {}).get("馬連") or {}
        for pk in L.oshi_picks(push, {int(u): float(o) for u, o in zip(us, od)}, cut):
            v = pay.get("-".join(str(x) for x in sorted((pk["u"], pk["fav"]))), 0)
            d = days.setdefault(D["date"][g], [D["date"][g], 0, 0, 0])
            d[1] += 1; d[2] += int(v > 0); d[3] += int(v)
            t = oy[D["year"][g]]; t[0] += 1; t[1] += v > 0; t[2] += v
            if D["date"][g] < T.K.PUSH_FROM:
                past_x.setdefault(D["rid"][g], []).append(pk["u"])
    tn, th, tp_ = (sum(t[k] for t in oy.values()) for k in (0, 1, 2))
    out["oshi"] = {"n": int(tn), "hit": round(th / max(tn, 1), 4), "roi": round(tp_ / max(tn, 1), 1),
                   "yn": [int(oy[y][0]) for y in ys], "yh": [int(oy[y][1]) for y in ys], "yr": [round(oy[y][2] / max(oy[y][0], 1), 1) for y in ys]}
    out["_days"] = [days[k] for k in sorted(days)]
    out["_past"] = {"x": past_x, "m": {}}
    # 後押しの買い目(2026-11-28〜。L.oshi2_picks): 1番人気の後押し(1着の式)が下20%のレースで、後押し(2頭とも3着内の式)が上5%の馬 x ×
    # 2番人気 の 馬連 と ワイド。2026-12-07 から、x と組んだ2頭とも3着内の式の確率がいちばん高い馬(足す相手)のワイドも。
    # 組の確率は、その年を除いて作った式のもの(D["pp_loyo"]。確定オッズの土台)。
    # 日ごとの成績 [日付, 頭数, 馬連の的中, 馬連の払戻, ワイドの的中, ワイドの払戻, 足したワイドの点数, 的中, 払戻, x の単勝の的中, 払戻](単勝は買い目ではなく目安。2026-12-27〜)と、
    # 過去の日の [馬, 相手, 足す相手](x2)も残す
    cuts["pair_top"] = {str(k): round(float(np.quantile(q[m], k)), 4) for k in (0.2, 0.9, 0.95)}
    fcut, xcut = cuts["win_top"][L.OSHI2["fav_q"]], cuts["pair_top"][L.OSHI2["x_q"]]
    days2 = {}; oy2 = {y: [0, 0, 0.0, 0, 0.0, 0, 0, 0.0, 0, 0, 0.0] for y in ys}; past2 = {}
    pst = np.concatenate([[0], np.cumsum(D["psz"])[:-1]])

    def race_pp(g):
        if "pp_loyo" not in D:
            return None
        out_ = {}
        for j in range(pst[g], pst[g] + D["psz"][g]):
            a, b = int(h["u"][p["ia"][j]]), int(h["u"][p["ib"][j]])
            out_["{}-{}".format(min(a, b), max(a, b))] = float(D["pp_loyo"][j])
        return out_
    for g, (s0, n) in enumerate(zip(st, sizes)):
        us = h["u"][s0:s0 + n].astype(int); od = {int(u): float(o) for u, o in zip(us, h["odds"][s0:s0 + n])}
        pw = {int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}; p2 = {int(u): float(v) for u, v in zip(us, q[s0:s0 + n])}
        if not L.oshi2_picks(pw, p2, od, fcut, xcut):
            continue
        pay = D["info"][D["rid"][g]]["result"].get("payout") or {}
        for pk in L.oshi2_picks(pw, p2, od, fcut, xcut, race_pp(g)):
            key = "-".join(str(x) for x in sorted((pk["u"], pk["mate"])))
            vu, vw = (pay.get("馬連") or {}).get(key, 0), (pay.get("ワイド") or {}).get(key, 0)
            v2 = (pay.get("ワイド") or {}).get("-".join(str(x) for x in sorted((pk["u"], pk["mate2"]))), 0) if pk["mate2"] else 0
            vt = (pay.get("単勝") or {}).get(str(pk["u"]), 0)
            d = days2.setdefault(D["date"][g], [D["date"][g]] + [0] * 20)       # うしろの10個は、1番人気が L.OSHI2_SPLIT 倍以下だった分
            L.oshi2_row(d, vu, vw, v2 if pk["mate2"] is not None else None, vt, min(od.values()))
            t = oy2[D["year"][g]]; t[0] += 1; t[1] += vu > 0; t[2] += vu; t[3] += vw > 0; t[4] += vw
            t[5] += pk["mate2"] is not None; t[6] += v2 > 0; t[7] += v2; t[8] += (vu + vw + v2) > 0; t[9] += vt > 0; t[10] += vt
            if D["date"][g] < T.K.PUSH_FROM:
                past2.setdefault(D["rid"][g], []).append([pk["u"], pk["mate"], pk["mate2"]])      # 相手も残す(アプリが同じ組を出すように)
    tn = sum(t[0] for t in oy2.values())
    out["oshi2"] = {"n": int(tn), "yn": [int(oy2[y][0]) for y in ys]}
    for kk, (ih, ip) in (("uma", (1, 2)), ("wide", (3, 4)), ("tan", (9, 10))):
        th, tp_ = sum(t[ih] for t in oy2.values()), sum(t[ip] for t in oy2.values())
        out["oshi2"][kk] = {"hit": round(th / max(tn, 1), 4), "roi": round(tp_ / max(tn, 1), 1),
                            "yh": [int(oy2[y][ih]) for y in ys], "yr": [round(oy2[y][ip] / max(oy2[y][0], 1), 1) for y in ys]}
    n2 = sum(t[5] for t in oy2.values())
    out["oshi2"]["wide2"] = {"n": int(n2), "hit": round(sum(t[6] for t in oy2.values()) / max(n2, 1), 4),
                             "roi": round(sum(t[7] for t in oy2.values()) / max(n2, 1), 1), "yn": [int(oy2[y][5]) for y in ys],
                             "yh": [int(oy2[y][6]) for y in ys], "yr": [round(oy2[y][7] / max(oy2[y][5], 1), 1) for y in ys]}
    # 3点の合計(x 1頭に 馬連・ワイド・足したワイド)と、どれかが当たった x の割合
    pt3 = 2 * tn + n2
    out["oshi2"]["all3"] = {"pts": int(pt3), "roi": round(sum(t[2] + t[4] + t[7] for t in oy2.values()) / max(pt3, 1), 1),
                            "x_hit": round(sum(t[8] for t in oy2.values()) / max(tn, 1), 4)}
    out["_days2"] = [days2[k] for k in sorted(days2)]
    out["oshi2"]["pre"] = oshi2_pre_sim(D, w, q, fcut, xcut, ys)
    out["_past"]["x2"] = past2
    # 1番人気に押があるときの1番人気の単勝(2026-12-21〜。候補。L.favp_pick)。日ごとの成績 [日付, 点数, 的中, 払戻] と5年の成績
    out["favp"], out["_days_fav"] = favp_stats(D, w, q, cuts, ys)
    # モデルの買い目(記録に残っている予想。3連複◎-○-▲ は3頭、ワイド◎-○ は2頭の push2 の平均)。
    # アプリの収支と同じく HISTORY_FROM から(それより前の日の予想は、その日より前だけで学んだモデルのものではない)
    pos = {}; _date = dict(zip(D["rid"], D["date"]))
    k0 = 0
    for g, rid in enumerate(D["rid"]):
        for j in range(sizes[g]):
            pos[(rid, int(h["u"][k0 + j]))] = k0 + j
        k0 += sizes[g]
    tv, th, tpay, ty, trid = [], [], [], [], []
    for g, rid in enumerate(D["rid"]):
        rc = D["info"][rid]; pr = rc.get("pred") or {}; stl = rc.get("settle")
        if D["date"][g] < T.K.HISTORY_FROM or pr.get("verdict") not in ("A", "B") or not stl or not pr.get("bets") or not stl.get("stake"):
            continue
        us = sorted({u for bt in pr["bets"] for c in bt.get("combos") or [] for u in c})
        if not us or any((rid, u) not in pos for u in us):
            continue
        tv.append(sum(q[pos[(rid, u)]] for u in us) / len(us)); th.append(int(stl.get("ret", 0) > 0)); tpay.append(stl.get("ret", 0) / stl["stake"]); ty.append(D["year"][g]); trid.append(rid)
    if len(tv) >= 60:
        tv, th, tpay, ty = np.array(tv), np.array(th), np.array(tpay), np.array(ty)
        cuts["model"] = [round(float(v), 4) for v in np.quantile(tv, [1 / 3, 2 / 3])]
        out["model"] = tab(np.digitize(tv, cuts["model"]), th, tpay, ty)
        # 過去のレースの強さ(アプリの pushOf・keiba_push.level と同じ分け方)
        out["_past"]["m"] = {r_: PU.level(float(v), cuts["model"]) for r_, v in zip(trid, tv) if _date[r_] < T.K.PUSH_FROM}
        out["model_years"] = sorted(set(ty))
    for k in ("model",):
        if k in out:
            log("  {}: {}".format(k, " / ".join("{}点 的中{:.1%} 回収率{:.1f}% {}".format(x["n"], x["hit"] or 0, x["roi"] or 0, x["yr"]) for x in out[k])))
    log("  後押しの買い目(馬連): {}点 的中{:.1%} 回収率{:.1f}% 年ごとの点数 {} 回収率 {}".format(out["oshi"]["n"], out["oshi"]["hit"], out["oshi"]["roi"], out["oshi"]["yn"], out["oshi"]["yr"]))
    o2 = out["oshi2"]
    log("  後押しの買い目(1番人気が弱いレース・2番人気と): {}頭 年ごと {} / 馬連 的中{:.1%} 回収率{:.1f}% {} / ワイド 的中{:.1%} 回収率{:.1f}% {}".format(
        o2["n"], o2["yn"], o2["uma"]["hit"], o2["uma"]["roi"], o2["uma"]["yr"], o2["wide"]["hit"], o2["wide"]["roi"], o2["wide"]["yr"]))
    log("  後押しの買い目の足したワイド: {}点 的中{:.1%} 回収率{:.1f}% {} / 3点の合計 {}点 回収率{:.1f}% どれかが当たった x {:.1%}".format(
        o2["wide2"]["n"], o2["wide2"]["hit"], o2["wide2"]["roi"], o2["wide2"]["yr"], o2["all3"]["pts"], o2["all3"]["roi"], o2["all3"]["x_hit"]))
    log("  単勝(20倍以下): " + " / ".join("{} {}頭 的中{:.1%} 回収率{:.1f}% {}".format(k, v["n"], v["hit"], v["roi"], v["yr"]) for k, v in wt.items()))
    return cuts, out


CHAOS_BANDS = ((0, .2), (.2, .3), (.3, .4), (.4, .55), (.55, 1.01))


def _auc(p, y):
    o = np.argsort(p); rk = np.empty(len(p)); rk[o] = np.arange(1, len(p) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def chaos_fit(D, w, q, log=print):
    """後押しも使う荒れ度の式(keiba_final.chaos_push_x の材料のロジスティック回帰。L2=1)。
    材料の後押しは、その年を除いて作った式のもの(loyo の w・q)。段ごとの成績は、年ごとにほかの年で作った荒れ度の式で読んだ分"""
    h, sizes = D["H"], D["sizes"]; st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    X, X0, Y, YR = [], [], [], []
    for g, (s0, n) in enumerate(zip(st, sizes)):
        rc = D["info"][D["rid"][g]]; res = rc["result"]
        od = {int(u): o for u, o in (res.get("odds") or {}).items() if o and o > 1}
        us = h["u"][s0:s0 + n].astype(int)
        x = F.chaos_push_x(od, {int(u): float(v) for u, v in zip(us, w[s0:s0 + n])}, {int(u): float(v) for u, v in zip(us, q[s0:s0 + n])})
        if not x:
            continue
        fav = sorted(od, key=lambda u: (od[u], u))[0]
        X.append(x); X0.append(x[:2]); Y.append(int(fav not in res["order"][:3])); YR.append(D["year"][g])
    X, X0, Y, YR = np.array(X), np.array(X0), np.array(Y, float), np.array(YR)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    wt = F.fit_logit((X - mu) / sd, Y)
    cv, cv0 = np.zeros(len(Y)), np.zeros(len(Y))
    for yy in sorted(set(YR)):
        tr, te = YR != yy, YR == yy
        for M, out in ((X, cv), (X0, cv0)):
            m_, s_ = M[tr].mean(0), M[tr].std(0) + 1e-9
            w2 = F.fit_logit((M[tr] - m_) / s_, Y[tr])
            out[te] = 1 / (1 + np.exp(-(w2[0] + ((M[te] - m_) / s_) @ w2[1:])))
    bands = []
    for lo, hi in CHAOS_BANDS:
        m = (cv >= lo) & (cv < hi)
        bands.append({"lo": lo, "hi": min(hi, 1.0), "races": int(m.sum()),
                      "actual": round(float(Y[m].mean()), 3) if m.any() else None,
                      "expect": round(float(cv[m].mean()), 3) if m.any() else None,
                      "by_year": {str(yy): round(float(Y[m & (YR == yy)].mean()), 3) for yy in sorted(set(YR)) if (m & (YR == yy)).sum() >= 20}})
    years = sorted(set(YR.tolist()))
    model = {"x": ["log(1番人気のオッズ)", "オッズのばらけ方", "log(2番人気のオッズ)", "頭数", "1番人気の後押し(1着の式)", "1番人気の後押し(2頭とも3着内の式)"],
             "mu": mu.round(5).tolist(), "sd": sd.round(5).tolist(), "w": wt.round(5).tolist(),
             "fitted": datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d"), "races": int(len(Y)), "years": [years[0], years[-1]],
             "fav_out": round(float(Y.mean()), 3), "auc": round(_auc(cv, Y), 3), "auc_odds": round(_auc(cv0, Y), 3),
             "auc_by_year": {yy: [round(_auc(cv[YR == yy], Y[YR == yy]), 3), round(_auc(cv0[YR == yy], Y[YR == yy]), 3)] for yy in years},
             "bands": bands}
    log("  荒れ度(後押しも): {}R AUC {:.3f}(オッズだけ {:.3f}) 年ごと {}".format(len(Y), model["auc"], model["auc_odds"], model["auc_by_year"]))
    for b in bands:
        log("    {:3.0%}〜{:3.0%} {:5d}R 実際 {} / 見込み {}".format(b["lo"], b["hi"], b["races"], b["actual"], b["expect"]))
    return model


def save_chaos(model):
    """keiba/chaos_model.json の chaos_push だけ書きかえる(オッズだけの式 chaos は tools/chaos_fit.py)"""
    path = os.path.join(T.K.OUT, "chaos_model.json")
    try:
        allm = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        allm = {}
    allm["chaos_push"] = model
    json.dump(allm, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("保存:", path, "(chaos_push)")


def odds_gaps(info):
    """発走前に最後に取ったオッズと確定オッズのずれ log(発走前/確定) を、確定オッズの段ごとに。JRA公式から、発走15分前より後に取ったレースだけ。
    -> (段ごとの配列, レース数)"""
    X, F, nr = [], [], 0
    for rid, rc in info.items():
        fo = {int(k): float(v) for k, v in ((rc.get("result") or {}).get("odds") or {}).items() if v and float(v) > 1}
        at, st = rc.get("odds_at") or "", rc.get("start") or ""
        if rc.get("odds_by") != "JRA" or len(fo) < 5 or len(st) != 5 or not 0 <= int(st[:2]) * 60 + int(st[3:]) - int(at[11:13]) * 60 - int(at[14:16]) <= 15:
            continue
        nr += 1
        for h in rc.get("horses") or []:
            if h.get("odds") and h["odds"] > 1 and h["umaban"] in fo and not h.get("scratched"):
                X.append(np.log(h["odds"] / fo[h["umaban"]])); F.append(np.log(fo[h["umaban"]]))
    X = np.array(X); k = np.digitize(F, GAP_BIN)
    return [X[k == j] if (k == j).sum() >= 15 else X[np.abs(k - j) <= 2] for j in range(len(GAP_BIN) + 1)] if nr else [], nr


GAP_BIN = np.log([1.5, 2, 2.5, 3, 4, 5, 7, 10, 14, 20, 30, 50, 80, 150])


def oshi2_pre_sim(D, w, q, fcut, xcut, ys, runs=60):
    """後押しの買い目を、発走前のオッズで選んでいたら5年でいくらになったかの見込み(2026-12-30〜)。昔のレースには発走前のオッズが無いので、
    これまでの本物のずれ(odds_gaps)を確定オッズの近い馬に当てはめて選び直す。払戻は確定。runs 回の平均。
    前提: 確定オッズが同じなら、発走前に高かったか低かったかは着順と関係ない。足す相手を決める組の確率は確定オッズのまま(少し甘い)。
    -> {"races": ずれを数えたレース数, "n": 頭数, "uma"・"wide"・"wide2"・"all3": 回収率, "yr": 年ごとの3点, "lo"・"hi": 1番人気が 2.5倍以下・より上の [頭数, 3点の回収率]}"""
    T_, nr = odds_gaps(D["info"])
    if nr < 20 or min(len(t) for t in T_) < 15:
        return None
    h, p, sizes = D["H"], D["P"], D["sizes"]; st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); pst = np.concatenate([[0], np.cumsum(D["psz"])[:-1]])
    u, odds, rg = h["u"].astype(int), h["odds"], np.random.default_rng(1); k = np.digitize(np.log(odds), GAP_BIN); PP = {}; R = np.zeros((runs, len(ys), 2, 5))
    todo = [g for g, (a, n) in enumerate(zip(st, sizes)) if (q[a:a + n] >= xcut).any() and (w[a:a + n] <= fcut).any()]

    def race_pp(g):
        if g not in PP:
            PP[g] = {"{}-{}".format(*sorted((int(u[p["ia"][j]]), int(u[p["ib"][j]])))): float(D["pp_loyo"][j]) for j in range(pst[g], pst[g] + D["psz"][g])} if "pp_loyo" in D else None
        return PP[g]
    for r in range(runs):
        d = np.zeros(len(k))
        for j, t in enumerate(T_):
            m = k == j; d[m] = t[rg.integers(0, len(t), m.sum())]
        o = np.maximum(np.round(odds * np.exp(d), 1), 1.1)
        for g in todo:
            s = slice(st[g], st[g] + sizes[g]); i = int(np.lexsort((u[s], o[s]))[0]); fo = float(o[s][i])
            if w[s][i] > fcut or fo <= L.OSHI2["fav_min_odds"]:
                continue
            us = u[s].tolist(); od = dict(zip(us, o[s].tolist())); a = (dict(zip(us, w[s].tolist())), dict(zip(us, q[s].tolist())), od, fcut, xcut)
            if not L.oshi2_picks(*a):
                continue
            pay = D["info"][D["rid"][g]]["result"].get("payout") or {}; val = lambda t, x, y: (pay.get(t) or {}).get("{}-{}".format(*sorted((x, y))), 0)
            for pk in L.oshi2_picks(*a, race_pp(g)):
                x, m2 = pk["u"], pk["mate2"]
                R[r, ys.index(D["year"][g]), int(fo > L.OSHI2_SPLIT)] += (1, val("馬連", x, pk["mate"]), val("ワイド", x, pk["mate"]), m2 is not None, val("ワイド", x, m2) if m2 else 0)
    roi = lambda A: float(np.mean((A[:, 1] + A[:, 2] + A[:, 4]) / np.maximum(2 * A[:, 0] + A[:, 3], 1))); al = R.sum(axis=(1, 2)); rd = lambda v: round(float(v), 1)
    return {"races": nr, "n": int(round(al[:, 0].mean())), "uma": rd(np.mean(al[:, 1] / al[:, 0])), "wide": rd(np.mean(al[:, 2] / al[:, 0])), "wide2": rd(np.mean(al[:, 4] / np.maximum(al[:, 3], 1))),
            "all3": rd(roi(al)), "yr": [rd(roi(R[:, i].sum(axis=1))) for i in range(len(ys))],
            **{nm: [int(round(R[:, :, i, 0].sum(axis=1).mean())), rd(roi(R[:, :, i].sum(axis=1)))] for i, nm in enumerate(("lo", "hi"))}}


def has_push(rc):
    """予想に後押しが入るレースか(keiba_logic.predict が確率の計算の前に見送らないレース)= 7頭以上で、過去走の無い馬が多くない"""
    hs = [h for h in rc.get("horses") or [] if not h.get("scratched")]
    nr = {h["umaban"]: h.get("nruns") for h in (rc.get("pred") or {}).get("horses") or []}
    no = sum(1 for h in hs if (nr[h["umaban"]] if nr.get(h["umaban"]) is not None else len(h.get("past") or [])) == 0)
    return rc.get("surface") != "障" and len(hs) >= L.TH["min_runners"] and no / max(len(hs), 1) <= L.TH["max_nodata"]


def dump_scores(D, w, q, path):
    """候補の買い目の式(tools/train_cand.py)が使う、馬ごとの点数(その年を除いて作った式)とレースの結果"""
    h, info = D["H"], [D["info"][r] for r in D["rid"]]
    pickle.dump({"rid": D["rid"], "date": D["date"], "year": np.array(D["year"]), "sizes": np.array(D["sizes"]), "u": h["u"].astype(int), "odds": h["odds"], "BW": D["BW"], "w": w, "q": q,
                 "order": [i["result"]["order"] for i in info], "pay": [i["result"].get("payout") or {} for i in info], "live": np.array([has_push(i) for i in info])}, open(path, "wb"))


def main():
    t0 = time.time()
    races = T.load_races()
    norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
    D = build(rows, races)
    del rows, races; gc.collect()
    w, q, bw, bp = loyo(D)
    dump_scores(D, w, q, T.CACHE + ".push.pkl")
    try:
        save_chaos(chaos_fit(D, w, q))
    except Exception as e:                    # 荒れ度の式が作れなくても、後押しの式は作る(荒れ度は前のまま)
        print("荒れ度(後押しも)の式を作れなかった(前のまま):", e)
    if "--chaos-only" in sys.argv:
        return
    cuts, st = stats(D, w, q)
    days = st.pop("_days"); past = st.pop("_past"); days2 = st.pop("_days2", []); days_fav = st.pop("_days_fav", [])
    out = {"updated": datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds"), "races": len(D["rid"]), "l2": L2,
           "features": D["names"], "win": [round(float(v), 5) for v in bw], "pair": [round(float(v), 5) for v in bp], "cuts": cuts, "stats": st, "days": days, "days2": days2, "days_fav": days_fav,
           # 組の式の土台の重み(keiba_push.pair_probs・アプリの pushPairProbs が使う。2026-11-27)
           "pair_base": [round(float(v), 6) for v in D["pair_base"]],
           "pair_base_x": ["1", "logit(pt)", "logit(pt)^2", "logit(0.775/中)", "logit(0.775/中)^2", "zq の和", "log q の和"],
           # 1着の式の土台の重み(keiba_push.win_probs・アプリの pushWinProbs が使う。2026-11-29)
           "win_base": [round(float(v), 6) for v in D["win_base"]],
           "win_base_x": ["log q", "(log q)^2", "zq", "zt", "zw"]}
    json.dump(out, open(PU.FILE, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    json.dump({"updated": out["updated"], "to": max(D["date"]), "x": past["x"], "m": past["m"], "x2": past.get("x2", {})},
              open(PU.PAST_FILE, "w", encoding="utf-8"), separators=(",", ":"))
    print("保存:", PU.FILE, PU.PAST_FILE, "過去のレース {} / モデルの買い目 {} ({:.0f}分)".format(len(past["x"]), len(past["m"]), (time.time() - t0) / 60))


if __name__ == "__main__":
    main()

"""「オッズのわりに来る・来ない癖」の材料を作る(push_better.py が使う。2026-12-22)
  TAB=/path/to/tab.pkl RUNS=/path/to/runs.pkl python tools/experiments/push_ae.py       # 走りの表を作る(1分ほど。1回だけ)
その日より前の中央の平地の成績だけで数える(同じ日のレースも使わない)。確定オッズから出した見込みとの差を、相手(騎手・厩舎・父など)ごとに
  癖 = Σ(来たか - 見込み) ÷ (Σ 見込み×(1 - 見込み) + K)      … 縮めた「ロジットのずれ」。数が少ない相手は 0 に寄る
で出す(ae_table)。_w = 1着、_p = 3着内。馬の過去の売れ方と、騎手の乗り替わりの差も足す"""
import os, pickle, sys, time
from collections import defaultdict
from datetime import date
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
band = lambda m: 0 if m <= 1400 else 1 if m <= 1800 else 2
BASIC = ("騎手", "厩舎", "父", "母父", "父x芝ダ", "父x距離", "父x道悪", "騎手x場", "騎手x芝ダ", "厩舎x芝ダ", "厩舎x休み明け", "厩舎x騎手", "コースx枠", "条件x性", "場x芝ダx馬番", "馬")
MORE = ("父x年齢", "父x性", "父x場", "父x枠", "父x休み明け", "父x初芝ダ", "母父x芝ダ", "母父x距離", "母父x年齢", "母", "父x母父", "父x芝ダx距離", "厩舎x年齢", "厩舎x距離", "騎手x枠", "騎手x距離", "休み明けx年齢", "初芝ダ")


def runs():
    """中央の平地の走りを1行ずつ(日・レース・馬番・相手ごとの番号・売れ方・着)"""
    import train_model as T
    D = pickle.load(open(os.environ["TAB"], "rb")); keys = {}; k0 = 0
    for r, n in zip(D["rid"], D["sizes"]):
        for j in range(n):
            keys[(r, int(D["H"]["u"][k0 + j]))] = k0 + j
        k0 += n
    R = defaultdict(list); ids = {e: {} for e in BASIC + MORE + ("騎手id",)}; last = {}; g = 0; seen = set()
    for d, rc in sorted(T.load_races(), key=lambda x: (x[0], x[1]["id"])):
        res = rc.get("result") or {}
        if rc.get("center") != "jra" or rc.get("surface") not in ("芝", "ダ") or len(res.get("order") or []) < 3:
            continue
        od = {int(u): float(o) for u, o in (res.get("odds") or {}).items() if o and float(o) > 1}; hs = [h for h in rc["horses"] if h["umaban"] in od]
        if len(hs) < 5:
            continue
        t = date(int(d[:4]), int(d[4:6]), int(d[6:])).toordinal(); inv = np.array([1 / od[h["umaban"]] for h in hs]); q = inv / inv.sum(); rk = {u: i + 1 for i, u in enumerate(res["order"])}
        su, v, b = rc["surface"], rc["venue"], band(rc["dist"]); wet = rc.get("baba") not in (None, "", "良")
        for h, qq in zip(hs, q):
            hid = h.get("horse_id"); p = (h.get("ped") or [None] * 3) + [None] * 3; f, m, mf = p[0], p[1], p[2]; j, tr = h.get("jockey"), h.get("trainer"); sa = h.get("sex_age") or ""; sx = sa[:1]
            age = min(int(sa[1:]) if sa[1:].isdigit() else 3, 5); w = h.get("waku") or 0; wk = 0 if w <= 2 else 1 if w <= 6 else 2; ub = min(7, int(8 * (h["umaban"] - 1) / len(hs)))
            rest = 0 if hid not in last else 2 if t - last[hid] >= 180 else 1 if t - last[hid] >= 70 else 3; first = (hid in last) and ((hid, su) not in seen)
            K = {"騎手": j, "厩舎": tr, "父": f, "母父": mf, "父x芝ダ": f and (f, su), "父x距離": f and (f, b), "父x道悪": f and (f, wet), "騎手x場": (j, v), "騎手x芝ダ": (j, su), "厩舎x芝ダ": (tr, su),
                 "厩舎x休み明け": (tr, rest), "厩舎x騎手": (tr, j), "コースx枠": (v, su, rc["dist"], wk), "条件x性": (su, b, sx, rc.get("cls")), "場x芝ダx馬番": (v, su, b, ub), "馬": hid,
                 "父x年齢": f and (f, age), "父x性": f and (f, sx), "父x場": f and (f, v), "父x枠": f and (f, wk), "父x休み明け": f and (f, rest), "父x初芝ダ": f and (f, su, first), "母父x芝ダ": mf and (mf, su),
                 "母父x距離": mf and (mf, b), "母父x年齢": mf and (mf, age), "母": m, "父x母父": f and mf and (f, mf), "父x芝ダx距離": f and (f, su, b), "厩舎x年齢": (tr, age), "厩舎x距離": (tr, b), "騎手x枠": (j, wk),
                 "騎手x距離": (j, b), "休み明けx年齢": (rest, age, su), "初芝ダ": (first, su, age), "騎手id": j}
            for e, k in K.items():
                R[e].append(-1 if k is None else ids[e].setdefault(k, len(ids[e])))
            R["t"].append(t); R["race"].append(g); R["n"].append(len(hs)); R["q"].append(qq); r = rk.get(h["umaban"], 99); R["rk"].append(r); R["row"].append(keys.get((rc["id"], h["umaban"]), -1))
            R["hid"].append(int(hid) if hid and str(hid).isdigit() else -1)
        for h in hs:
            if h.get("horse_id"):
                last[h["horse_id"]] = t; seen.add((h["horse_id"], su))
        g += 1
    R = {k: np.array(v) for k, v in R.items()}
    # 見込み(オッズだけ): 1着 = 売れ方の曲がりを直した条件つきロジット、3着内 = 売れ方と頭数のロジスティック回帰
    lq = np.log(R["q"]); st = np.flatnonzero(np.r_[True, R["race"][1:] != R["race"][:-1]]); sz = np.diff(np.r_[st, len(lq)]); per = lambda x: np.repeat(x, sz)
    import train_push as TP
    F = np.column_stack([lq, lq ** 2]); y = (R["rk"] == 1).astype(float); ok = per(np.add.reduceat(y, st) == 1); r2 = R["race"][ok]; s2 = np.diff(np.r_[np.flatnonzero(np.r_[True, r2[1:] != r2[:-1]]), len(r2)])
    bw = TP.fit_win(F[ok], F[ok][:, :0], y[ok], s2, full=True); s = F @ bw; e = np.exp(s - per(np.maximum.reduceat(s, st))); R["pw"] = e / per(np.add.reduceat(e, st))
    ln = np.log(R["n"]); G = np.column_stack([np.ones(len(lq)), lq, lq ** 2, ln, lq * ln]); y3 = (R["rk"] <= 3).astype(float); bp = TP.fit_pair(G, G[:, :0], y3, full=True); R["pp"] = 1 / (1 + np.exp(-(G @ bp)))
    print("見込みの重み", bw.round(4), bp.round(4), "走り", len(lq), "レース", g)
    pickle.dump(R, open(os.environ["RUNS"], "wb"), protocol=4)


def ae_table(R, n_rows, ents=BASIC, KW=30.0, KP=60.0, calib=True, half=None, extra=True):
    """R から、馬(D の行)ごとの癖の表。half = 古い成績を割り引く半減期(日)"""
    y1, y3 = (R["rk"] == 1).astype(float), (R["rk"] <= 3).astype(float); pw = R["pw"] if calib else R["q"]; pp = R["pp"]; row = R["row"]
    ds = np.flatnonzero(np.r_[True, R["t"][1:] != R["t"][:-1]]); de = np.r_[ds[1:], len(row)]; names, cols = [], []
    for e in ents:
        idx = R[e]; m = idx.max() + 1; S = np.zeros((4, m)); out = np.zeros((len(row), 2)); T = np.zeros(m)
        for a, b in zip(ds, de):
            i = idx[a:b]; ok = i >= 0; k = i[ok]; dec = 0.5 ** ((R["t"][a] - T[k]) / half) if half else 1.0
            out[a:b][ok] = np.column_stack([S[0, k] * dec / (S[1, k] * dec + KW), S[2, k] * dec / (S[3, k] * dec + KP)]); out[a:b][~ok] = np.nan
            if half:
                u = np.unique(k); S[:, u] *= 0.5 ** ((R["t"][a] - T[u]) / half); T[u] = R["t"][a]
            for c, v in enumerate((y1 - pw, pw * (1 - pw), y3 - pp, pp * (1 - pp))):
                np.add.at(S[c], k, v[a:b][ok])
        names += [e + "_w", e + "_p"]; cols += [out[:, 0], out[:, 1]]
    if extra:      # 馬の過去の売れ方(前走・平均・最高)と前走の差、騎手の乗り替わり
        o = np.lexsort((R["t"], R["hid"])); X = np.full((len(row), 6), np.nan); lq = np.log(R["q"]); jr = np.zeros(len(row)); J = R["騎手id"]; a1, a2 = np.zeros(J.max() + 1), np.zeros(J.max() + 1)
        for a, b in zip(ds, de):
            k = np.maximum(J[a:b], 0); jr[a:b] = (a1[k] + 6) / (a2[k] + 30); np.add.at(a1, k, y3[a:b]); np.add.at(a2, k, 1.0)
        hid = R["hid"]; prev = []; cur = -2
        for i in o:
            if hid[i] != cur:
                prev = []; cur = hid[i]
            if prev and cur >= 0:
                l5 = [lq[k] for k in prev[-5:]]; k = prev[-1]; X[i] = (l5[-1], sum(l5) / len(l5), max(l5), y3[k] - pp[k], jr[i] - jr[k], float(J[i] != J[k]))
            prev.append(i)
        names += ["前走の売れ方", "売れ方の平均", "売れ方の最高", "前走の差_p", "騎手の3着内の差", "乗り替わり"]; cols += list(X.T)
    ok = row >= 0; M = np.full((n_rows, len(cols)), np.nan, np.float32); M[row[ok]] = np.column_stack(cols)[ok]
    return names, M


if __name__ == "__main__":
    t0 = time.time(); runs(); print("{:.0f}秒".format(time.time() - t0))

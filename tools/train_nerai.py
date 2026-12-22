"""狙い目の式(keiba_nerai.json・keiba/nerai_model.json・keiba/nerai_past.json)を作る。毎週の学び直しで、tools/train_push.py のあとに回す(中央だけ)。
  KEIBA_CACHE=/tmp/keiba_dataset.pkl python tools/train_nerai.py
  式の説明は keiba_nerai.py、選んだ理由は README「狙い目」「後押しの精度を上げる」(tools/experiments/push_better.py)。
  成績は、その年を除いて作った式で、その年を確かめたもの。癖の表も その年・その行の年を除いたほかの年から数え、同じ馬の成績は除く
  (先の年の同じ馬の成績が混ざらないように)。予想に使う表は、全部の年から数える
  --prior: 前の年までの成績だけで式も癖の表も作って、3年目からを確かめる(保存しない。先の年を使わないとどれくらい下がるかを見る)"""
import json, os, pickle, sys, time
from datetime import datetime, timedelta, timezone
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import train_model as T
import train_push as TP
import keiba_push as PU
import keiba_nerai as N
L2 = 1000.0


def zrace(X, st, sizes):
    """keiba_push.zs と同じ(列ごと・レースごと)"""
    ok = np.isfinite(X); V = np.where(ok, X, 0.0); n = np.maximum(np.add.reduceat(ok, st, axis=0, dtype=float), 1)
    C = np.where(ok, V - np.repeat(np.add.reduceat(V, st, axis=0) / n, sizes, axis=0), 0.0)
    sd = np.repeat(np.sqrt(np.add.reduceat(C ** 2, st, axis=0) / n), sizes, axis=0)
    return np.where(sd > 1e-9, np.clip(C / np.maximum(sd, 1e-9), -PU.CLIP, PU.CLIP), 0.0)


def logp(s, st, sizes):
    s = s - np.repeat(np.maximum.reduceat(s, st), sizes)
    return s - np.repeat(np.log(np.add.reduceat(np.exp(s), st)), sizes)


class Quirk:
    """癖の表。相手ごと・年ごとに (来たか - 見込み) と 見込み×(1 - 見込み) を足しておく"""

    def __init__(self, ks, hid, year, V):
        self.year, self.ys, self.E = year, sorted(set(year)), {}
        for e in N.ENTS:
            names = sorted({k[e] for k in ks if k[e] is not None}); at = {k: i for i, k in enumerate(names)}
            ix = np.array([-1 if k[e] is None else at[k[e]] for k in ks]); g = ix >= 0
            _, hk = np.unique(np.stack([np.maximum(ix, 0), hid]), axis=1, return_inverse=True); hk = hk.ravel()
            S = {y: ([np.bincount(ix[m], v[m], len(names)) for v in V], [np.bincount(hk[m], v[m], hk.max() + 1) for v in V]) for y in self.ys for m in [g & (year == y)]}
            self.E[e] = (names, ix, hk, S)

    def cols(self, drop=()):
        """馬ごとの癖の列。その行の年と drop の年たち、同じ馬の成績を除いて数える"""
        X = np.full((len(self.year), 2 * len(N.ENTS)), np.nan)
        for j, e in enumerate(N.ENTS):
            _, ix, hk, S = self.E[e]
            for y in self.ys:
                r = (ix >= 0) & (self.year == y); o = [z for z in self.ys if z != y and z not in drop]
                t = [sum(S[z][0][c] for z in o)[ix[r]] - sum(S[z][1][c] for z in o)[hk[r]] if o else np.zeros(r.sum()) for c in range(4)]
                X[r, 2 * j] = t[0] / (t[1] + N.KW); X[r, 2 * j + 1] = t[2] / (t[3] + N.KP)
        return X

    def tables(self):
        """予想に使う表(全部の年)。どちらもほぼ 0 の相手は書かない(表に無ければ 0)"""
        out = {}
        for e, (names, _, _, S) in self.E.items():
            t = [sum(S[y][0][c] for y in self.ys) for c in range(4)]; a, b = t[0] / (t[1] + N.KW), t[2] / (t[3] + N.KP)
            out[e] = {k: [round(float(x), 3), round(float(z), 3)] for k, x, z in zip(names, a, b) if abs(x) >= 2e-3 or abs(z) >= 2e-3}
        return out


def main():
    t0 = time.time()
    races = T.load_races(); rows = [r for r in pickle.load(open(T.CACHE, "rb"))[1] if r["f"].get("center") == 0]
    info = {rc["id"]: ({h["umaban"]: h for h in rc["horses"]}, rc) for _, rc in races if rc.get("center") == "jra"}
    for r in rows:
        if r["rid"] in info and r["u"] in info[r["rid"]][0]:
            hs, rc = info[r["rid"]]; r["f"].update(N.past_feats(hs[r["u"]], rc))
    D = TP.build(rows, races)
    f = {(r["rid"], r["u"]): r["f"] for r in rows}; del rows
    sizes, h, yr, ry = D["sizes"], D["H"], D["hyear"], D["year"]; st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); Z, BW, win = D["Z"], D["BW"], h["win"]
    ks, hid, pos, tan, fuku, date = [], [], [], [], [], []
    for rid, d, a, n in zip(D["rid"], D["date"], st, sizes):
        hs, rc = info[rid]; pay = rc["result"].get("payout") or {}; o = {u: i + 1 for i, u in enumerate(rc["result"]["order"])}
        for u in h["u"][a:a + n].astype(int):
            u = int(u); x = hs[u]; ks.append(N.keys(rc, x, PU.num(f[(rid, u)].get("rest_days")), int(n)))
            hid.append(int(x["horse_id"]) if str(x.get("horse_id") or "").isdigit() else 0); pos.append(o.get(u, 99)); date.append(d)
            tan.append((pay.get("単勝") or {}).get(str(u), 0)); fuku.append((pay.get("複勝") or {}).get(str(u), 0))
    hid, pos, tan, fuku, date = (np.array(v) for v in (hid, pos, tan, fuku, date))
    # オッズだけの見込み: 1着 = 売れ方の曲がりを直した条件つきロジット、3着内 = 売れ方と頭数のロジスティック回帰
    lq, ln = h["logq"], np.log(np.repeat(sizes, sizes)); F = np.column_stack([lq, lq ** 2]); G = np.column_stack([np.ones(len(lq)), lq, lq ** 2, ln, lq * ln]); y3 = (pos <= 3).astype(float)
    pw = np.exp(logp(F @ TP.fit_win(F, F[:, :0], win, sizes, full=True), st, sizes)); pp = 1 / (1 + np.exp(-(G @ TP.fit_pair(G, G[:, :0], y3, full=True))))
    Q = Quirk(ks, hid, yr, (win - pw, pw * (1 - pw), y3 - pp, pp * (1 - pp)))
    print("材料 {:.0f}秒".format(time.time() - t0), flush=True)
    kb = BW.shape[1]; w = np.zeros(len(win)); gain = []
    if "--prior" in sys.argv:
        ys = sorted(set(ry)); m = h["odds"] <= N.MAX_ODDS; T_ = {k: [] for k in ("先の年なし", "その年を除く")}
        for y in ys[2:]:
            te = yr == y
            for k, tr, drop in (("先の年なし", yr < y, {z for z in ys if z >= y}), ("その年を除く", ~te, {y})):
                X = np.hstack([Z, zrace(Q.cols(drop), st, sizes)]); b = TP.fit_win(BW[tr], X[tr], win[tr], sizes[(ry < y) if k == "先の年なし" else ry != y], l2=L2, full=True)
                v = X @ b[kb:]; w[te] = v[te] if k == "先の年なし" else w[te]; a = te & m; hi = a & (v >= np.quantile(v[a], .9)); lo = a & (v <= np.quantile(v[a], .2)); T_[k].append([y] + [(int(s.sum()), round(float(tan[s].mean()), 1), round(float(fuku[s].mean()), 1)) for s in (hi, lo, lo & (h["odds"] <= 5))])
        for k, t in T_.items():
            print(k)
            for r in t:
                print("  {} 狙 {} 弱い {} 5倍以下で弱い {}".format(*r))
            print("  計", *["単勝 {:.1f}% 複勝 {:.1f}%".format(*(sum(r[i][0] * r[i][c] for r in t) / sum(r[i][0] for r in t) for c in (1, 2))) for i in (1, 2, 3)], sep=" / ")
        return D, w                                       # w は3年目からだけ入っている
    for y in sorted(set(ry)):
        te = yr == y; X = np.hstack([Z, zrace(Q.cols({y}), st, sizes)]); b = TP.fit_win(BW[~te], X[~te], win[~te], sizes[ry != y], l2=L2, full=True); w[te] = X[te] @ b[kb:]
        b0 = TP.fit_win(BW[~te], X[~te][:, :0], win[~te], sizes[ry != y], full=True); s2 = sizes[ry == y]; t2 = np.concatenate([[0], np.cumsum(s2)[:-1]]); W = win[te] == 1
        gain.append(float((logp(BW[te] @ b[:kb] + w[te], t2, s2) - logp(BW[te] @ b0, t2, s2))[W].sum()))
    X = np.hstack([Z, zrace(Q.cols(), st, sizes)]); b = TP.fit_win(BW, X, win, sizes, l2=L2); nf = Z.shape[1]
    m = h["odds"] <= N.MAX_ODDS; cuts = {"hi": round(float(np.quantile(w[m], .9)), 4), "lo": round(float(np.quantile(w[m], .2)), 4)}; ys = sorted(set(ry))
    lv = np.where(m & (w >= cuts["hi"]), 1, np.where(m & (w <= cuts["lo"]), -1, 0))

    def tab(s):
        return {"n": int(s.sum()), "hit": round(float((pos[s] == 1).mean()), 4), "in3": round(float((pos[s] <= 3).mean()), 4), "tan": round(float(tan[s].mean()), 1), "fuku": round(float(fuku[s].mean()), 1),
                "tan_yr": [round(float(tan[s & (yr == y)].mean()), 0) for y in ys], "fuku_yr": [round(float(fuku[s & (yr == y)].mean()), 0) for y in ys]}
    stats = {"years": ys, "strong": tab(lv == 1), "weak": tab(lv == -1), "all": tab(m), "weak5": tab((lv == -1) & (h["odds"] <= 5)), "all5": tab(h["odds"] <= 5)}
    past, days = {}, {}
    for rid, d, a, n in zip(D["rid"], D["date"], st, sizes):
        if d >= T.K.NERAI_FROM:
            continue
        us = h["u"][a:a + n].astype(int); v = lv[a:a + n]
        if v.any():
            past[rid] = [[int(u) for u in us[v == 1]], [int(u) for u in us[v == -1]]]
        for j in range(a, a + n):
            if lv[j]:
                r = days.setdefault(d, [d] + [0] * 8); k = 1 if lv[j] == 1 else 6
                r[k] += 1; r[k + 1] += int(pos[j] == 1); r[k + 2] += int(tan[j])
                if lv[j] == 1:
                    r[4] += int(pos[j] <= 3); r[5] += int(fuku[j])
    now = datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds")
    dump = lambda o, p: json.dump(o, open(p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    dump({"updated": now, "races": len(sizes), "l2": L2, "features": D["names"], "win": [round(float(v), 5) for v in b[:nf]],
          "ent_w": {e: [round(float(b[nf + 2 * j]), 5), round(float(b[nf + 2 * j + 1]), 5)] for j, e in enumerate(N.ENTS)}, "ents": Q.tables()}, N.FILE)
    dump({"updated": now, "races": len(sizes), "to": max(D["date"]), "cuts": cuts, "stats": stats, "days": [days[d] for d in sorted(days)]}, N.APP_FILE)
    dump(past, N.PAST_FILE)
    np.savez(T.CACHE + ".nerai.npz", rid=np.array(D["rid"]), u=h["u"].astype(int), nr=w)      # 候補の買い目の式(tools/train_cand.py)が使う
    print("オッズだけの式からの伸び(対数尤度) {:+.1f} {}".format(sum(gain), [round(v, 1) for v in gain]))
    for k, n_ in (("strong", "強い(上1割)"), ("weak", "弱い(下2割)"), ("all", "20倍以下の全部"), ("weak5", "5倍以下で弱い"), ("all5", "5倍以下の全部")):
        s = stats[k]; print("  {}: {}頭 勝率 {:.1%} 3着内 {:.1%} 単勝 {}% {} 複勝 {}% {}".format(n_, s["n"], s["hit"], s["in3"], s["tan"], s["tan_yr"], s["fuku"], s["fuku_yr"]))
    print("境目", cuts, "保存 {:.0f}秒".format(time.time() - t0))
    return D, w


if __name__ == "__main__":
    main()

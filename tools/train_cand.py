"""候補の買い目(keiba_cand.py)の式と過去の成績を作る。毎週の学び直しで、tools/train_push.py・tools/train_nerai.py のあとに回す(中央だけ。約30秒)。
  KEIBA_CACHE=/tmp/keiba_dataset.pkl python tools/train_cand.py
  2つが残した KEIBA_CACHE.push.pkl・KEIBA_CACHE.nerai.npz(その年を除いて作った式の点数)を読む。
  成績は、その年を除いて合わせた重みと、確定オッズでの再現。予想に後押しが入らないレース(新馬戦など過去走の無い馬が多いレース・6頭立て以下)は数えない"""
import json, os, pickle, sys, time
from datetime import datetime, timedelta, timezone
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import train_model as T
import train_push as TP
import keiba_cand as C
import keiba_nerai as N
import keiba_push as PU
IDX = {}


def trio_idx(n):
    if n not in IDX:
        i, j, k = np.indices((n, n, n)); IDX[n] = np.nonzero((i < j) & (j < k))
    return IDX[n]


def trio_p(s):
    """keiba_cand.trio_probs と同じ(numpy)。s = [着, 馬] の exp(点数)-> 組の確率(trio_idx の順)"""
    a, b, c = s; n = len(a); M = a[:, None] / a.sum() * b[None] / (b.sum() - b)[:, None]; U = M + M.T; R = c.sum() - c[:, None] - c[None]; i, j, k = trio_idx(n)
    f = lambda x, y, z: U[x, y] * c[z] / np.maximum(R[x, y], 1e-12)
    return f(i, j, k) + f(i, k, j) + f(j, k, i)


def main():
    t0 = time.time(); B = pickle.load(open(T.CACHE + ".push.pkl", "rb")); Q = np.load(T.CACHE + ".nerai.npz")
    if not (np.array_equal(Q["rid"], np.array(B["rid"])) and np.array_equal(Q["u"], B["u"])):
        raise SystemExit("後押しと狙い目の点数のレースがそろっていない")
    sz, ry, u, od, BW, live = B["sizes"], B["year"], B["u"], B["odds"], B["BW"], B["live"]; st = np.concatenate([[0], np.cumsum(sz)[:-1]]); R = len(sz); G = np.repeat(np.arange(R), sz); hy = ry[G]; ys = sorted(set(ry))
    nr = Q["nr"]; Z = np.column_stack([B["w"], B["q"], nr]); at = np.zeros(len(G), int)
    for g, o in enumerate(B["order"]):
        for k, x in enumerate(o[:3]):
            at[st[g] + np.flatnonzero(u[st[g]:st[g] + sz[g]] == x)] = k + 1

    def fit(X, tr):
        """着ごとの重み(先に来た馬を除いて、次に来る馬を当てる条件つきロジット。評価値だけ少し縮める)"""
        out = []
        for k in range(3):
            keep = ~((at > 0) & (at <= k)); y = (at == k + 1).astype(float); ok = np.bincount(G[keep], y[keep], R) == 1; keep &= ok[G] & tr; s = np.bincount(G[keep], minlength=R)
            out.append(TP.fit_win(BW[keep], X[keep], y[keep], s[s > 0], l2=1.0, full=True))
        return np.array(out)

    def exps(X, b, g):
        a, n = st[g], sz[g]; v = b @ np.hstack([BW[a:a + n], X[a:a + n]]).T
        return np.exp(v - v.max(axis=1, keepdims=True))

    hit = []                                                        # 3連複の当たり [(組の番号, 払戻(100円あたり))]
    for g in range(R):
        a, n = st[g], sz[g]; pos = {int(x): i for i, x in enumerate(u[a:a + n])}; ix = {t: z for z, t in enumerate(zip(*trio_idx(n)))}; h = []
        for k, v in (B["pay"][g].get("3連複") or {}).items():
            t = tuple(sorted(pos.get(int(x), -1) for x in k.split("-")))
            if t in ix and v:
                h.append((ix[t], v))
        hit.append(h)

    def price(P0, gs):
        """オッズだけの式の確率 -> 払戻(倍)の式 [c0, c1, c2, 直し](当たった組で合わせる)"""
        x = np.log(np.maximum([P0[g][i] for g in gs for i, _ in hit[g]], 1e-9)); y = np.log([v / 100 for g in gs for _, v in hit[g]]); X = np.column_stack([np.ones(len(x)), x, x * x]); b = np.linalg.lstsq(X, y, rcond=None)[0]
        return [*b, float(np.exp(y - X @ b).mean())]

    m20 = od <= 20; xc, hi = np.quantile(B["q"][m20], float(C.CAND["x_q"])), np.quantile(nr[m20], .9); weak = (nr <= round(float(np.quantile(nr[m20], .2)), 4)) & (od <= C.CAND["weak_odds"]); E = Z[:, :0]
    F0, F1 = {y: fit(E, hy != y) for y in ys}, {y: fit(Z, hy != y) for y in ys}
    P0 = [trio_p(exps(E, F0[ry[g]], g)) for g in range(R)]; COEF = {y: price(P0, np.flatnonzero(ry != y)) for y in ys}; print("式 {:.0f}秒".format(time.time() - t0), flush=True)
    past, days, tot, runs = {}, {}, {k: {y: [0, 0, 0] for y in ys} for k in ("trio", "uma")}, [0, 0]
    for g in np.flatnonzero(live):
        a, n, d, y = st[g], sz[g], B["date"][g], ry[g]; us, o = u[a:a + n], od[a:a + n]; pay = B["pay"][g]; c = COEF[y]; tr, um = [], []
        if pay.get("3連複"):
            l = np.log(np.maximum(P0[g], 1e-9)); est = np.maximum(np.minimum(np.exp(np.minimum(c[0] + c[1] * l + c[2] * l * l, 50)) * c[3], 1e8), 1.0); p = trio_p(exps(Z, F1[y], g)); ev = p * est
            s = np.flatnonzero((ev >= C.CAND["min_ev"]) & (est <= C.CAND["max_est"]) & ~weak[a:a + n][np.array(trio_idx(n))].any(axis=0)); H = dict(hit[g]); ix = trio_idx(n)      # 「弱」の馬が入る組は外す(2026-12-26)
            tr = [([int(us[ix[z][i]]) for z in range(3)], int(H.get(i, 0))) for i in s[np.argsort(-ev[s], kind="stable")]]; runs[0] += len(tr) > 0; runs[1] += any(v for _, v in tr)
        if pay.get("馬連"):
            f = np.lexsort((us, o))[0]
            um = [([int(us[i]), int(us[f])], int(pay["馬連"].get("-".join(str(z) for z in sorted((int(us[i]), int(us[f])))), 0))) for i in range(n) if i != f and o[i] <= C.CAND["u_max"] and B["q"][a + i] >= xc and nr[a + i] >= hi]
        if not tr and not um:
            continue
        r = days.setdefault(d, [d] + [0] * 6)
        for j, (k, xs) in enumerate((("trio", tr), ("uma", um))):
            v = [len(xs), sum(x > 0 for _, x in xs), sum(x for _, x in xs)]
            for z in range(3):
                r[1 + 3 * j + z] += v[z]; tot[k][y][z] += v[z]
        if T.K.HISTORY_FROM <= d < T.K.NERAI_FROM:
            past[B["rid"][g]] = [[x for x, _ in tr], [x for x, _ in um]]
    stat = lambda t: {"n": sum(v[0] for v in t.values()), "hit": round(sum(v[1] for v in t.values()) / max(sum(v[0] for v in t.values()), 1), 4), "roi": round(sum(v[2] for v in t.values()) / max(sum(v[0] for v in t.values()), 1), 1),
                      "yn": [t[y][0] for y in ys], "yr": [round(t[y][2] / max(t[y][0], 1), 1) for y in ys]}
    b0, b1 = fit(E, hy == hy), fit(Z, hy == hy); r6 = lambda x: [round(float(v), 6) for v in x]
    out = {"updated": datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds"), "races": int(live.sum()), "to": max(B["date"]), "b0": [r6(b) for b in b0], "b1": [r6(b) for b in b1],
           "price": r6(price([trio_p(exps(E, b0, g)) for g in range(R)], range(R))), "x": ["log q", "(log q)^2", "zq", "zt", "zw", "push", "push2", "nr"],
           "stats": dict({k: stat(t) for k, t in tot.items()}, years=ys, race_hit=round(runs[1] / max(runs[0], 1), 4), race_n=runs[0]), "days": [days[d] for d in sorted(days) if d < T.K.NERAI_FROM]}
    json.dump(out, open(C.FILE, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":")); json.dump(past, open(C.PAST_FILE, "w", encoding="utf-8"), separators=(",", ":"))
    for k, nm in (("trio", "3連複の期待値"), ("uma", "押と狙の馬連")):
        s = out["stats"][k]; print("  {}: {}点 的中{:.1%} 回収率{}% {}".format(nm, s["n"], s["hit"], s["roi"], s["yr"]))
    print("  3連複: 買うレース {}・そのうち当たるレース {:.1%} 保存 {:.0f}秒".format(runs[0], out["stats"]["race_hit"], time.time() - t0))
    return out


if __name__ == "__main__":
    main()

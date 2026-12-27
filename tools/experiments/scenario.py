"""展開を場合分けした2頭・3頭のセット確率(2026-12-27。利用者が見つけた記事の考え)。
「この馬が逃げてハイペースなら、この2頭が来る確率は…」を、レースごとに見えない展開 s(前が残る・差しが届く など)がある式にして確かめる:
  P(1着→2着→3着) = Σ_s P(s | レース) × Π 着ごとの条件つきロジット(点数 = 今の式の材料 + 脚質の材料 × 展開 s の重み)
同じ展開の中では脚質の近い馬がそろって上下するので、独立に決まる今の式より「一緒に来やすさ」を表せる。
  python tools/experiments/scenario.py prep DIR PUSHPKL NERAINPZ DS   # 材料
  python tools/experiments/scenario.py bias DIR                       # 馬場の傾向(その日の先のレースの、前の馬・内の馬の来方)
  python tools/experiments/scenario.py run DIR                         # 半年ごとに、それより前だけで式を作って当てる(約1〜2分)
  python tools/experiments/scenario.py eval DIR [形,形]                # 当たり方と回収率
  python tools/experiments/scenario.py lead DIR DS                    # 実際に先頭だった馬・ペースを、あとの馬柱の通過順から戻す(scen の前に)
形: base = 今の「3連複の期待値」の式 / sty = 脚質と展開の材料だけ(場合分けなし)/ mix2・mix3 = 展開を2通り・3通り(式に探させる)
    scen = どの馬が逃げるか × そのときハイ・平均・スローのどれになるか × その展開での着順(実際に逃げた馬と実際のペースで学ばせる)
    pop8 = 人気1〜8番の直しと、1番人気の抜け方・上位8頭の占める割合 / marg = pop8 + 3着内率を別の式で出し、組の確率を合わせ直す
    pair = 1頭ごとの3着内率は今の式のまま、脚質の組み合わせ(逃げ−追込 など10通り)の「一緒に来やすさ」だけを直す
    bias = 今の式 + 馬場の傾向 × 脚質・枠 / bmix3 = mix3 の展開の割合にも馬場の傾向を入れる / waku = 今の式 + 枠の傾向だけ / hind = bias と同じ形で、その日のほかの全レース(あとのレースも)の傾向を使う(本当は使えない。上限を見るため)
    scen+ ・ marg+ = 今の式との混ぜ合わせ(混ぜる割合は選ぶ期間だけで決める)
決まり(先に決めた): 2024/1〜2025/6 で形を1つ選び、2025/7〜 で3連複の対数尤度がはっきり良く(開催日ごとに引き直した95%の幅が0をまたがない)、回収率も下がらなければ採用"""
import glob, json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path[:0] = [ROOT, os.path.join(HERE, "..")]
import train_cand as TC
import keiba_cand as C
N = 18
HALF = os.environ.get("SC_HALF", "20240101,20240701,20250101,20250701,20260101,20260701,20270101").split(",")      # ほかの期間で確かめるときは区切りを変える
FORMS = {"base": (0, 1), "sty": (1, 1), "mix2": (1, 2), "mix3": (1, 3)}          # (脚質の材料を入れるか, 展開の数)


def prep(S, push, nerai, ds):
    B = pickle.load(open(push, "rb")); nr = np.load(nerai)["nr"]; rows, res = pickle.load(open(ds, "rb")); f = {(r["rid"], r["u"]): r["f"] for r in rows}; del rows
    R = len(B["sizes"]); st = np.r_[0, np.cumsum(B["sizes"])[:-1]]; num = lambda v: np.nan if v is None else float(v)
    X = np.zeros((R, N, 8), np.float64); Z = np.zeros((R, N, 3)); M = np.zeros((R, N), bool); I = np.full((R, 3), -1); U = np.zeros((R, N), int); O = np.full((R, N), np.inf); SY = np.full((R, N), -1); G = np.zeros((R, 9))
    for g in range(R):
        a, n = st[g], B["sizes"][g]; us = B["u"][a:a + n].astype(int); fs = [f[(B["rid"][g], int(u))] for u in us]
        X[g, :n] = np.column_stack([B["BW"][a:a + n], B["w"][a:a + n], B["q"][a:a + n], nr[a:a + n]]); M[g, :n] = True; U[g, :n] = us; O[g, :n] = B["odds"][a:a + n]
        p = np.array([num(x.get("pos_first")) for x in fs]); ok = np.isfinite(p); fr = np.zeros(n)
        if ok.sum() > 2 and np.nanstd(p) > 1e-6:
            fr = np.where(ok, -(p - np.nanmean(p)) / np.nanstd(p), 0)
        sy = np.array([-1 if x.get("style") is None else int(x["style"]) for x in fs]); SY[g, :n] = sy
        Z[g, :n] = np.column_stack([fr, sy == 0, np.array([num(x.get("umaban_ratio")) for x in fs]) - .5])
        x = fs[0]; nn, ns = (sy == 0).sum(), (sy == 1).sum()
        G[g] = [1, nn == 0, nn >= 3, (ns / n - .3) * 3, x.get("surface") == 1, (num(x.get("dist")) - 1600) / 400, (n - 14) / 4, (num(x.get("baba")) or 0) > 0, np.nan_to_num(num(x.get("course_kata")), nan=1) - 1]
        o = [np.flatnonzero(us == t) for t in B["order"][g][:3]]
        if len(o) == 3 and all(len(t) for t in o):
            I[g] = [t[0] for t in o]
    np.savez(S + "/sc.npz", X=X, Z=np.nan_to_num(Z), M=M, I=I, U=U, O=O, SY=SY, G=G, date=np.array(B["date"]), live=B["live"], rid=np.array(B["rid"]))
    pickle.dump(B["pay"], open(S + "/pay.pkl", "wb")); print("材料", X.shape, "3着までそろう", (I >= 0).all(1).mean(), "G", G.mean(0).round(2))


class Mix:
    """展開 K 通りの式。th [3, F] 着ごとの重み / de [K, 3(脚質の材料)] 展開ごとの脚質の重み / it [3, 9] 脚質 × レースの材料(場合分けなしの分)/ ga [K-1, 9] 展開の割合"""
    def __init__(s, sty, K, F=8):
        s.sty, s.K, s.F = sty, K, F; s.shape = [("th", (3, F))] + ([("it", (3, 9))] if sty else []) + ([("de", (K, 3)), ("ga", (K - 1, 9))] if K > 1 else [])
        s.n = sum(int(np.prod(q)) for _, q in s.shape)

    def split(s, v):
        o, i = {}, 0
        for k, q in s.shape:
            m = int(np.prod(q)); o[k] = v[i:i + m].reshape(q); i += m
        return o

    def init(s):
        o = {k: np.zeros(q) for k, q in s.shape}; o["th"][:, 0] = 1
        if s.K > 1:
            o["de"][:, 0] = np.linspace(.6, -.6, s.K)
        return np.concatenate([o[k].ravel() for k, _ in s.shape])

    def score(s, p, D):
        a = np.einsum("rnf,kf->krn", D["X"], p["th"])
        if s.sty:
            a = a + np.einsum("rnz,rz->rn", D["Z"], D["G"] @ p["it"].T)[None]
        return a

    def pi(s, p, D):
        if s.K == 1:
            return np.zeros((len(D["G"]), 1))
        h = np.column_stack([D["G"] @ p["ga"].T, np.zeros(len(D["G"]))]); return h - np.logaddexp.reduce(h, axis=1, keepdims=True)

    def loss(s, v, D, l2):
        p = s.split(v); a = s.score(p, D); lp = s.pi(p, D); R = len(a[0]); r = np.arange(R); L = np.zeros((R, s.K)); E = []
        for q in range(s.K):
            b = a + (D["Z"] @ p["de"][q] if s.K > 1 else 0); m = D["M"].copy(); e = []
            for k in range(3):
                t = np.where(m, b[k], -np.inf); c = t.max(1, keepdims=True); x = np.exp(t - c); sm = x.sum(1, keepdims=True); i = D["I"][:, k]
                L[:, q] += b[k][r, i] - c[:, 0] - np.log(sm[:, 0]); y = -x / sm; y[r, i] += 1; e.append(y); m[r, i] = False
            E.append(np.array(e))
        J = lp + L; ll = np.logaddexp.reduce(J, axis=1); w = np.exp(J - ll[:, None]); g = {k: np.zeros(q) for k, q in s.shape}
        for q in range(s.K):
            e = E[q] * w[None, :, q, None]; g["th"] += np.einsum("krn,rnf->kf", e, D["X"]); h = np.einsum("krn,rnz->rz", e, D["Z"])
            if s.sty:
                g["it"] += h.T @ D["G"]
            if s.K > 1:
                g["de"][q] += h.sum(0)
        if s.K > 1:
            g["ga"] = (w - np.exp(lp))[:, :-1].T @ D["G"]
        rg = {"th": np.r_[np.zeros(5), np.ones(s.F - 5)][None] * l2[0], "it": l2[1], "de": l2[1], "ga": l2[1]}
        return -ll.sum() + .5 * sum((rg[k] * p[k] ** 2).sum() for k in p), np.concatenate([(-g[k] + rg[k] * p[k]).ravel() for k, _ in s.shape])

    def fit(s, D, l2=(1., 5.)):
        from scipy.optimize import minimize
        r = minimize(s.loss, s.init(), (D, l2), jac=True, method="L-BFGS-B", options={"maxiter": 400, "maxfun": 500}); s.v = r.x; return s

    def trio(s, D):
        """組の確率(レースごとの並び。train_cand.trio_idx の順)"""
        p = s.split(s.v); a = s.score(p, D); lp = np.exp(s.pi(p, D)); out = []
        for g, n in enumerate(D["M"].sum(1)):
            z = 0
            for q in range(s.K):
                b = a[:, g, :n] + (D["Z"][g, :n] @ p["de"][q] if s.K > 1 else 0); z = z + lp[g, q] * TC.trio_p(np.exp(b - b.max(1, keepdims=True)))
            out.append(z)
        return out


def lead(S, ds):
    """L 実際に最初のコーナーで先頭だった馬の位置 / PC ペース 0ハイ 1平均 2スロー(先頭の馬の前半 − 全体の速さ。コースごとの真ん中からの差を3等分)/ Q 逃げの材料"""
    import gzip
    from collections import defaultdict
    D = load(S); at = {r: g for g, r in enumerate(D["rid"])}; rows, res = pickle.load(open(ds, "rb")); del rows; by = defaultdict(list); R = len(D["rid"]); Q = np.zeros((R, N, 4)); seen = {}
    for rid, m in res.items():
        if rid in at:
            by[m["d"], m["venue"], m["surface"], m["dist"]].append((at[rid], m["result"]["order"]))
    for f in sorted(glob.glob(ROOT + "/keiba/past/*.json.gz")):
        for rid, hs in json.load(gzip.open(f, "rt", encoding="utf-8")).items():
            g = at.get(rid); pos = {} if g is None else {int(u): i for i, u in enumerate(D["U"][g]) if u}
            for u, runs in hs.items():
                p = [(r["pass"][0] / max(r.get("n") or 1, 1), r["pass"][0] == 1) for r in runs if r.get("pass")][:4]
                if int(u) in pos and p:
                    Q[g, pos[int(u)]] = [.5 - p[0][0], .5 - min(x for x, _ in p), p[0][1], sum(y for _, y in p) / len(p)]
                for r in runs:
                    if r.get("pass") and r.get("rank") and r.get("umaban"):
                        seen[r["date"].replace("-", ""), r["venue"], r["surface"], r["dist"], r.get("race_name"), r.get("n"), r["umaban"]] = (r["rank"], r["pass"][0], r.get("time"), r.get("last3f"))
    grp = defaultdict(dict)
    for k, v in seen.items():
        grp[k[:6]][k[6]] = v
    L, B = np.full(R, -1), np.full(R, np.nan)
    for k, hs in grp.items():
        for g, o in by.get(k[:4], ()):
            if all(0 < v[0] <= len(o) and o[v[0] - 1] == u for u, v in hs.items()):
                for u, (_, p, t, l3) in hs.items():
                    if p == 1:
                        L[g] = np.flatnonzero(D["U"][g] == u)[0] if (D["U"][g] == u).any() else -1
                        if t and l3 and k[3] > 800:
                            B[g] = (t - l3) / (k[3] - 600) - t / k[3]
    mk = {r: "{}{}{}".format(m["venue"], m["surface"], m["dist"]) for r, m in res.items() if r in at}; co = np.array([mk[r] for r in D["rid"]])
    dv = np.full(R, np.nan)
    for c in np.unique(co):
        k = (co == c) & np.isfinite(B)
        if k.sum() >= 15:
            dv[k] = B[k] - np.median(B[k])
    a, b = np.nanquantile(dv, (1 / 3, 2 / 3)); PC = np.where(np.isfinite(dv), np.where(dv <= a, 0, np.where(dv <= b, 1, 2)), -1); np.savez(S + "/lead.npz", L=L, PC=PC, Q=Q); print("先頭が分かる {:.1%} ペースも分かる {:.1%}".format((L >= 0).mean(), (PC >= 0).mean()))


def soft(A, M, y, l2):
    """条件つきロジット(1つ選ぶ)。A [R, n, F] -> 重み"""
    from scipy.optimize import minimize
    r = np.arange(len(A))
    def f(w):
        t = np.where(M, A @ w, -np.inf); c = t.max(1, keepdims=True); x = np.exp(t - c); x /= x.sum(1, keepdims=True)
        return -np.log(np.maximum(x[r, y], 1e-300)).sum() + .5 * l2 * w @ w, np.einsum("rn,rnf->f", x, A) - A[r, y].sum(0) + l2 * w
    return minimize(f, np.zeros(A.shape[2]), jac=True, method="L-BFGS-B").x


def probs(A, w, M):
    t = np.where(M, A @ w, -np.inf); x = np.exp(t - t.max(1, keepdims=True)); return x / x.sum(1, keepdims=True)


def lead_x(D):
    lq = D["X"][:, :, :1]; turf = (1 - D["G"][:, 4])[:, None, None]; um = D["Z"][:, :, 2:3]; sp = ((D["G"][:, 5] < 0) * 1.)[:, None, None]
    return np.concatenate([D["Q"], D["Z"][:, :, :2], um, um * turf, um * sp, lq, D["X"][:, :, 5:6], D["Q"][:, :, 3:] ** 2], axis=2)


def pace_x(D, i):
    """レースと、逃げる馬 i の材料 -> [R, 3(ペース), 2*F]。スローを 0 とする"""
    r = np.arange(len(i)); fr = np.where(D["M"], D["Z"][:, :, 0], -9); s = fr.copy(); s[r, i] = -9
    z = np.column_stack([D["G"], D["Q"][r, i], D["X"][r, i, 0], fr[r, i], s.max(1), np.sort(s, 1)[:, -2], ((D["Q"][:, :, 3] > .3) & D["M"]).sum(1)]); o = np.zeros((len(i), 3, 2 * z.shape[1])); o[:, 0, :z.shape[1]] = z; o[:, 1, z.shape[1]:] = z; return o


def order_x(D, i, p):
    """着順の材料: 今の8つ + (前に行く度・逃げ・差し・追込・外枠・実際に逃げた馬か)× ペース p"""
    r = np.arange(len(D["X"])); sy = D["SY"]; ld = np.zeros(sy.shape); ld[r, i] = 1; b = np.stack([D["Z"][:, :, 0], sy == 0, sy == 2, sy == 3, D["Z"][:, :, 2], ld], axis=2) * 1.
    o = np.zeros(b.shape[:2] + (18,))
    for q in range(3):
        k = np.asarray(p) == q; o[k, :, 6 * q:6 * q + 6] = b[k]
    return np.concatenate([D["X"], o], axis=2)


def scen(tr, te):
    ok = tr["L"] >= 0; A = cut(tr, ok); wl = soft(lead_x(A), A["M"], A["L"], 2.); A = cut(A, A["PC"] >= 0); wp = soft(pace_x(A, A["L"]), np.ones((len(A["L"]), 3), bool), A["PC"], 5.)
    A["X"] = order_x(A, A["L"], A["PC"]); m = Mix(0, 1, 26).fit(A); pl = probs(lead_x(te), wl, te["M"]); top = np.argsort(-pl, 1)[:, :6]; R = len(pl); r = np.arange(R); tot = pl[r[:, None], top].sum(1); out = [0] * R; ph = np.zeros((R, 3))
    for j in range(6):
        i = top[:, j]; pp = probs(pace_x(te, i), wp, np.ones((R, 3), bool)); w = pl[r, i] / tot; ph += pp * w[:, None]
        for q in range(3):
            t = dict(te, X=order_x(te, i, np.full(R, q)))
            for g, x in enumerate(m.trio(t)):
                out[g] = out[g] + w[g] * pp[g, q] * x
    return out, {"wl": wl, "wp": wp, "th": m.split(m.v)["th"], "pl": pl, "pace": ph}


def pop_x(D):
    lq = np.where(D["M"], D["X"][:, :, 0], -np.inf); od = np.argsort(np.argsort(-lq, 1, kind="stable"), 1); q = np.exp(lq); so = -np.sort(-q, 1); t1, t8 = so[:, :1] - .33, so[:, :8].sum(1, keepdims=True) - .9; x = np.where(D["M"], D["X"][:, :, 0], 0); t2 = so[:, 1:2] - .19
    return np.concatenate([D["X"], np.stack([(od == k) * 1. for k in range(8)] + [x * t1, x * t2, x * t8, D["X"][:, :, 5] * t1, D["X"][:, :, 6] * t1, D["X"][:, :, 7] * t1], axis=2)], axis=2)


def marg(tr, te, P):
    """3着内率を直接当てる式(全部の馬で合計3)に、組の確率を合わせ直す"""
    from scipy.optimize import minimize
    def z(D):
        x = D["X"]; h = np.stack([np.ones(D["M"].shape) * (D["M"].sum(1)[:, None] - 14) / 4], axis=2); return np.concatenate([x, h, np.ones(D["M"].shape + (1,))], axis=2)
    A = z(tr); M = tr["M"]; y = np.zeros(M.shape); y[np.arange(len(y))[:, None], tr["I"]] = 1; a, y = A[M], y[M]; l = np.ones(a.shape[1]); l[:5] = l[-2:] = .01
    f = lambda w: ((np.logaddexp(0, a @ w) - y * (a @ w)).sum() + .5 * (l * w * w).sum(), a.T @ (1 / (1 + np.exp(-a @ w)) - y) + l * w); w = minimize(f, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B").x
    B = z(te) @ w; out = []
    for g, p in enumerate(P):
        n = te["M"][g].sum(); v = B[g, :n]; lo, hi = -9., 9.
        for _ in range(30):
            c = (lo + hi) / 2; lo, hi = (c, hi) if (1 / (1 + np.exp(-v - c))).sum() < 3 else (lo, c)
        t = 1 / (1 + np.exp(-v - lo)); T = np.array(TC.trio_idx(n))
        for _ in range(25):
            m = np.bincount(T.ravel(), np.tile(p, 3), n); u = (t / np.maximum(m, 1e-9)) ** .6; p = p * u[T[0]] * u[T[1]] * u[T[2]]; p = p / p.sum()
        out.append(p)
    return out


def bias(S):
    """馬場の傾向。1レースごとに Σ(3着内に来た − 今の式の見込み)×(前に行く度・外枠)。同じ日・同じ場・同じ芝ダで足して、レース数+3 で割る
    T [R, 2] その日の先のレースだけ / P [R, 2] 同じ場・芝ダの前の開催日(8日以内) / H [R, 2] その日のほかの全レース(あとも。上限を見るため) / NB 先のレースの数"""
    from datetime import date
    D = load(S); P3 = Mix(0, 1).fit(D).trio(D); R = len(P3); V = np.zeros((R, 2)); key = {}
    for g, p in enumerate(P3):
        n = D["M"][g].sum(); T = np.array(TC.trio_idx(n)); y = -np.bincount(T.ravel(), np.tile(p, 3), n); y[D["I"][g]] += 1; V[g] = y @ D["Z"][g, :n][:, [0, 2]]
        key.setdefault((str(D["rid"][g])[4:6], int(D["G"][g, 4])), {}).setdefault(str(D["date"][g]), []).append((str(D["rid"][g])[-2:], g))
    T, Q, H, NB = np.zeros((R, 2)), np.zeros((R, 2)), np.zeros((R, 2)), np.zeros(R, int); dt = lambda x: date(int(x[:4]), int(x[4:6]), int(x[6:]))
    for days in key.values():
        for d, rs in days.items():
            rs = sorted(rs); a = V[[g for _, g in rs]]; pv = [V[g] for e, xs in days.items() if 0 < (dt(d) - dt(e)).days <= 8 for _, g in xs]
            for i, (_, g) in enumerate(rs):
                T[g] = a[:i].sum(0) / (i + 3); H[g] = (a.sum(0) - a[i]) / (len(rs) - 1 + 3); NB[g] = i; Q[g] = np.sum(pv, 0) / (len(pv) + 3) if pv else 0
    np.savez(S + "/bias.npz", BT=T, BP=Q, BH=H, NB=NB, BV=V); k = NB >= 2; c = lambda x, y: np.corrcoef(x, y)[0, 1]
    print("レースの傾向どうしの相関: 先のレース→このレース 前 {:.3f} 枠 {:.3f} / 前の開催日→ 前 {:.3f} 枠 {:.3f} / ほかの全レース→ 前 {:.3f} 枠 {:.3f}".format(*[c(x[k, j], V[k, j]) for x in (T, Q, H) for j in (0, 1)]))


def waku_x(D):
    """今の8つ + 枠の傾向 × 外枠 だけ(その日の先のレース・前の開催日)"""
    um = D["Z"][:, :, 2]; return np.concatenate([D["X"], np.stack([um * D["BT"][:, 1:] / .08, um * D["BP"][:, 1:] / .08], axis=2)], axis=2)


def bias_x(D, hind):
    """今の8つ + (傾向 × 前に行く度・逃げ・追込)+(枠の傾向 × 外枠)。先のレースと前の開催日を別々に"""
    fr, um, sy = D["Z"][:, :, 0], D["Z"][:, :, 2], D["SY"]; o = []
    for b in ([D["BH"]] if hind else [D["BT"], D["BP"]]):
        f, i = b[:, :1] / .3, b[:, 1:] / .08; o += [fr * f, (sy == 0) * f, (sy == 3) * f, um * i]
    return np.concatenate([D["X"], np.stack(o, axis=2)], axis=2)


def ipf(p, t, T, it=12):
    """組の確率 p を、1頭ごとの3着内率が t になるように合わせ直す"""
    n = len(t)
    for _ in range(it):
        u = (t / np.maximum(np.bincount(T.ravel(), np.tile(p, 3), n), 1e-12)) ** .6; p = p * u[T[0]] * u[T[1]] * u[T[2]]; p = p / p.sum()
    return p


def pair(tr, te, m):
    """脚質の組み合わせごとの補正 exp(c)。それまでのレースの 実際 ÷ 見込み を、くり返し合わせる"""
    ix = np.full((5, 5), 10); k = 0
    for a in range(4):
        for b in range(a, 4):
            ix[a, b] = ix[b, a] = k; k += 1
    c = np.zeros(11); P = m.trio(tr); pre = []
    for g, p in enumerate(P):
        n = len(tr["M"][g][tr["M"][g]]); T = np.array(TC.trio_idx(n)); y = tr["SY"][g, :n]; J = np.stack([ix[y[T[0]], y[T[1]]], ix[y[T[0]], y[T[2]]], ix[y[T[1]], y[T[2]]]]); w = np.sort(tr["I"][g]); z = np.flatnonzero((T == w[:, None]).all(0))[0]; pre.append((p, np.bincount(T.ravel(), np.tile(p, 3), n), T, J, z))
    O = np.bincount(np.concatenate([J[:, z] for _, _, _, J, z in pre]), minlength=11).astype(float)
    for _ in range(3):
        E = np.zeros(11)
        for p, t, T, J, z in pre:
            q = ipf(p * np.exp(c[J].sum(0)), t, T, 5) if c.any() else p; E += np.bincount(J.ravel(), np.tile(q, 3), 11)
        c += np.log((O + 200) / (E + 200)); c[10] = 0                      # 200組ぶん「ずれなし」に寄せる
    out = []
    for g, p in enumerate(m.trio(te)):
        n = te["M"][g].sum(); T = np.array(TC.trio_idx(n)); y = te["SY"][g, :n]; out.append(ipf(p * np.exp(c[ix[y[T[0]], y[T[1]]]] + c[ix[y[T[0]], y[T[2]]]] + c[ix[y[T[1]], y[T[2]]]]), np.bincount(T.ravel(), np.tile(p, 3), n), T))
    return out, c


def load(S):
    o = {}
    for f in ("/sc.npz", "/lead.npz", "/bias.npz"):
        if os.path.exists(S + f):
            z = np.load(S + f); o.update({k: z[k] for k in z.files})
    return o


def cut(D, k):
    return {a: b[k] for a, b in D.items()}


def job(a):
    S, form, h = a; os.environ["OMP_NUM_THREADS"] = "1"; t = time.time(); D = load(S); d = D["date"]; ok = (D["I"] >= 0).all(1); sty, K = FORMS.get(form, (0, 1)); out = "{}/r_{}_{}.pkl".format(S, form, h)
    tr, te = cut(D, (d < HALF[h]) & ok), cut(D, (d >= HALF[h]) & (d < HALF[h + 1]))
    if form == "scen":
        p, v = scen(tr, te); pickle.dump({"p": p, "v": v}, open(out, "wb")); return form, h, round(time.time() - t)
    if form == "pair":
        p, c = pair(tr, te, Mix(0, 1).fit(tr)); pickle.dump({"p": p, "v": c}, open(out, "wb")); return form, h, round(time.time() - t)
    if form in ("bias", "hind", "bmix3", "waku"):
        for x in (tr, te):
            x["X"] = waku_x(x) if form == "waku" else bias_x(x, form == "hind")
            if form == "bmix3":
                x["G"] = np.column_stack([x["G"][:, :7], x["BT"][:, 0] / .3, x["BP"][:, 0] / .3])          # 道悪・コースの代わりに馬場の傾向
        m = (Mix(1, 3, x["X"].shape[2]) if form == "bmix3" else Mix(0, 1, x["X"].shape[2])).fit(tr); pickle.dump({"p": m.trio(te), "v": m.split(m.v)}, open(out, "wb")); return form, h, round(time.time() - t)
    if form in ("pop8", "marg"):
        for x in (tr, te):
            x["X"] = pop_x(x)
        m = Mix(0, 1, 22).fit(tr); p = m.trio(te); pickle.dump({"p": marg(tr, te, p) if form == "marg" else p, "v": m.split(m.v)}, open(out, "wb")); return form, h, round(time.time() - t)
    if form == "odds":
        for x in (tr, te):
            x["X"] = x["X"][:, :, :5]
    m = Mix(sty, K, 5 if form == "odds" else 8).fit(tr); pickle.dump({"p": m.trio(te), "tr": m.trio(tr) if form == "odds" else None, "v": m.split(m.v)}, open(out, "wb"))
    return form, h, round(time.time() - t)


FORMS["odds"] = (0, 1)                                    # 払戻の見積もりに使う、オッズだけの式


def run(S, forms):
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        print([x for x in ex.map(job, [(S, f, h) for f in forms for h in range(len(HALF) - 1)])], round(time.time() - t), "秒")


def blend(S, f):
    """今の式と f の混ぜ合わせ p ∝ base^(1-a) f^a。a は選ぶ期間(2024/1〜2025/6)の3連複の対数尤度で決める"""
    D = load(S); d = D["date"]; L = {round(a, 1): 0. for a in np.arange(0, 1.51, .1)}; keep = {}
    for h in range(6):
        te = np.flatnonzero((d >= HALF[h]) & (d < HALF[h + 1])); p, q = (pickle.load(open("{}/r_{}_{}.pkl".format(S, x, h), "rb"))["p"] for x in ("base", f)); keep[h] = p, q
        if h < 3:
            for i, g in enumerate(te):
                n = D["M"][g].sum(); T = np.array(TC.trio_idx(n)); z = np.flatnonzero((T == np.sort(D["I"][g])[:, None]).all(0))[0]; lp, lq = np.log(np.maximum(p[i], 1e-15)), np.log(np.maximum(q[i], 1e-15))
                for a in L:
                    x = lp + a * (lq - lp); m = x.max(); L[a] += x[z] - m - np.log(np.exp(x - m).sum())
    a = max(L, key=L.get); print(f, "混ぜる割合", a, "(選ぶ期間の差 {:+.1f})".format(L[a] - L[0.0]))
    for h, (p, q) in keep.items():
        o = [np.maximum(x, 1e-15) ** (1 - a) * np.maximum(y, 1e-15) ** a for x, y in zip(p, q)]; pickle.dump({"p": [x / x.sum() for x in o]}, open("{}/r_{}+_{}.pkl".format(S, f, h), "wb"))


def evaluate(S, forms):
    D = load(S); pay = pickle.load(open(S + "/pay.pkl", "rb")); d = D["date"]; nr = D["X"][:, :, 7]; m20 = D["O"] <= 20; weak = (nr <= np.quantile(nr[m20], .2)) & (D["O"] <= C.CAND["weak_odds"])
    rec = {f: [] for f in forms}; days, meta = [], []
    for h in range(len(HALF) - 1):
        te = np.flatnonzero((d >= HALF[h]) & (d < HALF[h + 1])); od = pickle.load(open("{}/r_odds_{}.pkl".format(S, h), "rb")); P = {f: pickle.load(open("{}/r_{}_{}.pkl".format(S, f, h), "rb"))["p"] for f in forms}
        def hits(g):
            n = D["M"][g].sum(); pos = {int(u): i for i, u in enumerate(D["U"][g, :n])}; ix = {t: z for z, t in enumerate(zip(*TC.trio_idx(n)))}; o = {}
            for k, v in (pay[g].get("3連複") or {}).items():
                z = ix.get(tuple(sorted(pos.get(int(x), -1) for x in k.split("-"))))
                if z is not None and v:
                    o[z] = v
            return o
        tr = np.flatnonzero((d < HALF[h]) & (D["I"] >= 0).all(1)); xy = [(np.log(max(od["tr"][i][z], 1e-9)), np.log(v / 100)) for i, g in enumerate(tr) for z, v in hits(g).items()]; x, y = np.array(xy).T
        A = np.column_stack([np.ones(len(x)), x, x * x]); c = np.linalg.lstsq(A, y, rcond=None)[0]; c3 = np.exp(y - A @ c).mean()
        for i, g in enumerate(te):
            H = hits(g)
            if not H:
                continue
            n = D["M"][g].sum(); l = np.log(np.maximum(od["p"][i], 1e-9)); est = np.maximum(np.exp(np.minimum(c[0] + c[1] * l + c[2] * l * l, 50)) * c3, 1); T = np.array(TC.trio_idx(n)); w = weak[g, :n][T].any(0); days.append(d[g])
            z0 = next(iter(H)); I3 = set(T[:, z0])
            for f in forms:
                p = P[f][i]; pr = np.zeros((n, n))
                for a, b in ((0, 1), (0, 2), (1, 2)):
                    np.add.at(pr, (T[a], T[b]), p)
                iu = np.triu_indices(n, 1); q = np.clip(pr[iu], 1e-9, 1 - 1e-9); yy = np.array([a in I3 and b in I3 for a, b in zip(*iu)]); s = np.flatnonzero((p * est >= C.CAND["min_ev"]) & (est <= C.CAND["max_est"]) & ~w) if D["live"][g] else []
                rec[f].append((np.log(max(p[z0], 1e-12)), np.where(yy, np.log(q), np.log(1 - q)).sum(), len(s), sum(H.get(int(k), 0) for k in s), sum(int(k) in H for k in s), int(np.argmax(p)) in H))
    days = np.array(days); rng = np.random.default_rng(0)
    for nm, a, b in (("選ぶ期間", "20240101", "20250701"), ("答え合わせ", "20250701", "20270101")) if "SC_HALF" not in os.environ else [("この期間", a, b) for a, b in zip(HALF, HALF[1:])] + [("通し", HALF[0], HALF[-1])]:
        k = (days >= a) & (days < b); u, ix = np.unique(days[k], return_inverse=True); print("■ {} {}レース".format(nm, k.sum())); B0 = np.array(rec["base"], float)[k]; bi = rng.integers(0, len(u), (4000, len(u)))
        for f in forms:
            A = np.array(rec[f], float)[k]; o = []
            for j in (0, 1):
                s = np.bincount(ix, A[:, j] - B0[:, j], len(u)); q = np.quantile(s[bi].sum(1), (.025, .975)); o.append("{:+.1f}({:+.1f}〜{:+.1f})".format(s.sum(), *q))
            print("  {:<8} 3連複の対数尤度 {:.4f} 今との差 {} / 2頭とも3着内 {} | 本命1点の的中 {:.2%} | 期待値1.1以上 {:.0f}点 的中{:.2%} 回収率 {:.1f}%".format(f, A[:, 0].mean(), o[0], o[1], A[:, 5].mean(), A[:, 2].sum(), A[:, 4].sum() / max(A[:, 2].sum(), 1), A[:, 3].sum() / max(A[:, 2].sum(), 1)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        prep(*a[1:5])
    elif a[0] == "lead":
        lead(a[1], a[2])
    elif a[0] == "bias":
        bias(a[1])
    elif a[0] == "blend":
        blend(a[1], a[2])
    elif a[0] == "run":
        run(a[1], a[2].split(",") if len(a) > 2 else ["odds", "base", "sty", "mix2", "mix3"])
    else:
        evaluate(a[1], a[2].split(",") if len(a) > 2 else ["base", "sty", "mix2", "mix3"])

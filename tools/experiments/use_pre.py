"""use_marks.py・use_ev.py で残った形を、発走前のオッズで選んだらどうなるか(2026-11-01 からの記録。2026-12-22)
  BASE=/path/to/dir python tools/experiments/use_pre.py
git に残っている当日の予想ファイルから、発走の1分前・10分前より前でいちばん新しいオッズ(15分より古いものは数えない)を集め、
そのオッズで馬と買い目を選び直して、確定オッズで選んだものとどれだけ同じか・払戻はどうかを見る。点数は 2026年を除いて作った式。
レース数が少ないので、回収率より「選ぶ馬がどれだけずれるか」「選んだ馬のオッズがその後どう動くか」を見る"""
import glob, json, os, pickle, sys
from collections import defaultdict
from datetime import datetime, timedelta
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mate_when as MW
import keiba as K
import keiba_push as PU
import use_marks as M
B = M.B; AT = {r: i for i, r in enumerate(B["rid"])}; CU = M.prep(B["w"], B["q"], B["nr"]); FROM = "20261101"
WANT = [("全部", "濃い+狙(50倍まで)", "1番人気", "馬連"), ("全部", "濃い+狙(50倍まで)", "1番人気", "馬単 →x"), ("全部", "両方", "2番人気", "馬連"), ("全部", "両方", "2番人気", "ワイド"), ("全部", "両方", "2番人気", "馬単 x→"),
        ("全部", "狙(5倍以下)", "3番人気", "馬連"), ("全部", "狙(5倍以下)", "", "単勝"), ("全部", "狙", "", "単勝"), (M.CO[1], "濃い", "2番人気", "馬連"), (M.CO[1], "濃い", "2番人気", "ワイド")]


def snaps(f):
    d = os.path.basename(f)[:8]; S = defaultdict(dict); d0 = datetime(int(d[:4]), int(d[4:6]), int(d[6:]), tzinfo=MW.JST); out = {}
    for sha in MW.git("log", "--format=%H", "origin/main", "--", f).split():
        for rid, rc in json.loads(MW.git("show", sha + ":" + f))["races"].items():
            if rid in AT and rc.get("odds_at") and rc.get("start"):
                S[rid][MW.when(rc["odds_at"])] = ({h["umaban"]: float(h["odds"]) for h in rc.get("horses") or [] if h.get("odds") and not h.get("scratched")}, rc["start"], rc.get("trio_pair"), rc.get("wide_odds"))
    for rid, s in S.items():
        for m in (0, 10):
            ok = [a for a, (_, st, _, _) in s.items() if timedelta(0) <= d0 + timedelta(hours=int(st[:2]), minutes=int(st[3:5])) - a - timedelta(minutes=m) <= timedelta(minutes=15)]
            if ok:
                v = s[max(ok)]; out[rid, m] = (v[0], v[2], v[3])
    return out


def bw(od, us, tp, wide):
    """オッズの土台の材料(train_push.build の BW と同じ)"""
    q = np.array([1 / od[u] for u in us]); q = q / q.sum(); ts, ws = defaultdict(float), defaultdict(float)
    for k, v in (tp or {}).items():
        for t in k.split("-"):
            ts[int(t)] += v
    for k, v in (wide or {}).items():
        lo, hi = v if isinstance(v, (list, tuple)) else (v, v)
        if lo and lo > 1:
            for t in k.split("-"):
                ws[int(t)] += 2 / (lo + hi)
    lz = lambda d: PU.zs([float(np.log(d[u])) if d.get(u) else None for u in us]); l = np.log(q)
    return np.column_stack([l, l ** 2, PU.zs(l.tolist()), lz(ts), lz(ws)])


if __name__ == "__main__":
    fn = os.path.join(os.environ["BASE"], "pre.pkl")
    if not os.path.exists(fn):
        with Pool(4) as pool:
            pickle.dump({k: v for d in pool.map(snaps, [f for f in sorted(glob.glob("keiba/days/*.json")) if os.path.basename(f)[:8] >= FROM]) for k, v in d.items()}, open(fn, "wb"))
    P = pickle.load(open(fn, "rb")); import use_ev as E
    E.fit(E.Z); b = E.BFIT[0, "2026", E.Z.shape[1]]; odf = B["odds"].copy()
    for m in (0, 10):
        g_ = [(AT[r], v) for (r, mm), v in P.items() if mm == m]; T = defaultdict(lambda: [0] * 6); dr = defaultdict(list); W = defaultdict(lambda: [0] * 6)
        for g, (od, tp, wide) in g_:
            a, n = M.ST[g], M.SZ[g]; us = B["u"][a:a + n].tolist()
            if any(u not in od or od[u] <= 1 for u in us):
                continue
            fo = odf[a:a + n]; po = np.array([od[u] for u in us]); s0, s1 = {}, {}
            c0, _ = M.race(g, B["w"], B["q"], B["nr"], CU, s0); B["odds"][a:a + n] = po; c1, _ = M.race(g, B["w"], B["q"], B["nr"], CU, s1); B["odds"][a:a + n] = fo
            for cn, x, p, t in WANT:
                i, ci = M.IX[(x, p, t)], M.CO.index(cn); A = s0.get(i, set()) if c0[ci] else set(); C = s1.get(i, set()) if c1[ci] else set(); pay = B["pay"][g].get(t.split()[0]) or {}; r = T[cn, x, p, t]
                for j, v in enumerate((len(A), sum(pay.get(k, 0) for k in A), len(C), sum(pay.get(k, 0) for k in C), len(A & C), 1)):
                    r[j] += v
            tan = B["pay"][g].get("単勝") or {}; Zc = E.Z[a:a + n]; ev = {}
            for k, X, o in (("確", E.B["BW"][a:a + n], fo), ("前", bw(od, us, tp, wide), po)):
                s = np.exp(X @ b[:5] + Zc @ b[5:]); ev[k] = s / s.sum() * o
            for line in (1.0, 1.05, 1.1):
                for cap in (10, 20, 50):
                    A, C = (ev["確"] >= line) & (fo <= cap), (ev["前"] >= line) & (po <= cap); pv = np.array([tan.get(str(u), 0) for u in us]); r = W[line, cap]
                    for j, v in enumerate((A.sum(), pv[A].sum(), C.sum(), pv[C].sum(), (A & C).sum(), 1)):
                        r[j] += v
                    dr[line, cap] += list(np.log(fo[C] / po[C])); 
            dr["全部20倍以下"] += list(np.log(fo[po <= 20] / po[po <= 20]))
        f = lambda r: "{:4d}R 確定で {:4d}点 {:5.1f}% | 発走前で {:4d}点 {:5.1f}% | 発走前のうち確定でも同じ {:.0%}".format(r[5], r[0], r[1] / max(r[0], 1), r[2], r[3] / max(r[2], 1), r[4] / max(r[2], 1))
        print("■ 発走の{}分前".format(m or 1)); print(*["{} x={} {} {}: {}".format(*k, f(r)) for k, r in T.items()], sep="\n")
        for k, r in W.items():
            print("単勝 期待値≧{} {}倍以下: {} | 選んだ馬のオッズは確定までに平均 {:+.1f}%".format(*k, f(r), 100 * (np.exp(np.mean(dr[k])) - 1)))
        print("  物差し: 20倍以下の全部の馬は {:+.1f}%".format(100 * (np.exp(np.mean(dr["全部20倍以下"])) - 1)))

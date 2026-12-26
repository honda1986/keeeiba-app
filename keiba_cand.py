"""候補の買い目(中央。2026-12-23。記録を取る段階で、買い方には入れていない)。後押し(push・push2)と狙い目(nr)の使い方を総当たりで調べて残った2つ
(README「狙い目と後押しをどう買いに使うか」。tools/experiments/use_*.py):
  3連複の期待値 … 1着・2着・3着を順に当てる式(オッズの土台 + 後押し2つ + 狙い目)で出した3連複の確率 × 払戻の見積もり が min_ev 以上で、見積もりが max_est 倍以下の組を全部
  押と狙の馬連 … 後押し(2頭とも3着内の式)が上5%(濃い「押」と同じ境目)で、狙い目の点数も「狙」と同じ境目以上の馬 x(1番人気でない・単勝 u_max 倍以下)× 1番人気
3連複は、「弱」の馬(人気なのに来にくい馬)が入る組を除く(2026-12-26 利用者の希望。README「候補の買い目に「弱」の馬が入ったとき」)。馬連は除かない。
払戻の見積もりは、オッズだけの式の確率から「当たったときの払戻」を当てる式で出す(本物の3連複のオッズではない。確かめたのと同じやり方にするため)。
選ぶのは発走前のオッズ。3連複は発走の PRE["fresh"] 分前より後に取ったオッズだけ(それより前は売れ方が当てにならない)。
式と成績は keiba/cand_model.json(tools/train_cand.py が毎週作り直す)。アプリの candOf と同じ計算。numpy は使わない"""
import json
import math
import os

import keiba_push as PU

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "keiba", "cand_model.json")
PAST_FILE = os.path.join(HERE, "keiba", "cand_past.json")      # 予想に狙い目が入る前の日の候補(その年を除いて作った式・確定オッズで再現)
CAND = {"min_ev": 1.10, "max_est": 100.0, "u_max": 50.0, "x_q": "0.95", "weak_odds": 5.0}
_M = {}


def load():
    if "m" not in _M:
        try:
            _M["m"] = json.load(open(FILE, encoding="utf-8"))
        except (OSError, ValueError):
            _M["m"] = None
    return _M["m"]


def base(od, tp, wide):
    """オッズの土台 {馬番: [log q, (log q)^2, zq, zt, zw]}(keiba_push.win_probs と同じ)"""
    us = sorted(od); tot = sum(1 / od[u] for u in us); lq = [math.log(1 / od[u] / tot) for u in us]; ts, ws = {}, {}
    for k, v in (tp or {}).items():
        for t in k.split("-"):
            ts[int(t)] = ts.get(int(t), 0.0) + v
    for k, v in (wide or {}).items():
        lo, hi = (v[0], v[1]) if isinstance(v, (list, tuple)) else (v, v)
        if lo and lo > 1:
            for t in k.split("-"):
                ws[int(t)] = ws.get(int(t), 0.0) + 2 / (lo + hi)
    lz = lambda d: PU.zs([math.log(d[u]) if d.get(u) else None for u in us])
    return {u: [a, a * a, b, c, d] for u, a, b, c, d in zip(us, lq, PU.zs(lq), lz(ts), lz(ws))}


def trio_probs(X, B):
    """着ごとの重み B(1着・2着・3着)と材料 X {馬番: [..]} -> 3連複の確率 {(a, b, c): p}(a < b < c)。先に来た馬は除いて次を選ぶ"""
    us = sorted(X); s = []
    for b in B:
        v = [sum(w * x for w, x in zip(b, X[u])) for u in us]; mx = max(v); s.append([math.exp(x - mx) for x in v])
    a, b, c = s; A, S2, S3 = sum(a), sum(b), sum(c); n = len(us)
    two = [[0.0 if i == j else a[i] / A * b[j] / (S2 - b[i]) for j in range(n)] for i in range(n)]
    out = {}
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                out[us[i], us[j], us[k]] = ((two[i][j] + two[j][i]) * c[k] / max(S3 - c[i] - c[j], 1e-12) + (two[i][k] + two[k][i]) * c[j] / max(S3 - c[i] - c[k], 1e-12)
                                            + (two[j][k] + two[k][j]) * c[i] / max(S3 - c[j] - c[k], 1e-12))
    return out


def est_pay(p, c):
    """オッズだけの式の確率から、当たったときの払戻(倍)の見積もり"""
    l = math.log(max(p, 1e-9))
    return max(min(math.exp(min(c[0] + c[1] * l + c[2] * l * l, 50.0)) * c[3], 1e8), 1.0)


def clean(odds):
    return {int(u): float(o) for u, o in (odds or {}).items() if o and float(o) > 1}


def weak(odds, nr, lo):
    """「弱」の馬(人気なのに、オッズのわりに来にくい馬。単勝 weak_odds 倍以下で、狙い目が下2割の境目 lo 以下)。アプリの「弱」のマークと同じ"""
    return set() if lo is None else {u for u, o in clean(odds).items() if o <= CAND["weak_odds"] and nr.get(u) is not None and nr[u] <= lo}


def trio_picks(odds, tp, wide, push, push2, nr, model=None, nr_lo=None):
    """3連複の期待値の候補 [{"c": (a, b, c), "ev": 期待値, "est": 払戻の見積もり(倍)}](期待値の高い順)。
    odds = 馬番 -> 単勝オッズ(取消を除く)。後押し・狙い目がそろっていない馬がいる・オッズが無い・5頭いないなら []。
    「弱」の馬が入る組は出さない(2026-12-26。nr_lo = 狙い目の下2割の境目 nerai_model.json の cuts.lo。None なら外さない)"""
    m = model or load(); od = clean(odds)
    if not m or len(od) < 5 or not tp or not wide or any(d.get(u) is None for d in (push, push2, nr) for u in od):
        return []
    X0 = base(od, tp, wide); X1 = {u: x + [push[u], push2[u], nr[u]] for u, x in X0.items()}; p0, p1, out = trio_probs(X0, m["b0"]), trio_probs(X1, m["b1"]), []
    ng = weak(od, nr, nr_lo)
    for c, p in p1.items():
        est = est_pay(p0[c], m["price"]); ev = p * est
        if ev >= CAND["min_ev"] and est <= CAND["max_est"] and not ng & set(c):
            out.append({"c": c, "ev": ev, "est": est})
    return sorted(out, key=lambda x: (-x["ev"], x["c"]))


def uma_picks(odds, push2, nr, x_cut, nr_cut):
    """押と狙の馬連の候補 [{"u": x, "fav": 1番人気}](馬番の順)"""
    od = clean(odds)
    if len(od) < 5 or x_cut is None or nr_cut is None:
        return []
    fav = min(od, key=lambda u: (od[u], u))
    return [{"u": u, "fav": fav} for u in sorted(od) if u != fav and od[u] <= CAND["u_max"] and push2.get(u) is not None and push2[u] >= x_cut
            and nr.get(u) is not None and nr[u] >= nr_cut]


def race_picks(rc, fresh, x_cut, nr_cut, model=None, nr_lo=None):
    """日別ファイルのレースの候補(オッズは発走前に最後に取ったもの)-> (3連複, 馬連)。fresh = 3連複のオッズが発走の直前のものか(keiba.pre_fresh)"""
    hs = (rc.get("pred") or {}).get("horses") or []
    push, p2, nr = ({h["umaban"]: h.get(k) for h in hs} for k in ("push", "push2", "nr"))
    od = {h["umaban"]: h.get("odds") for h in rc.get("horses") or [] if not h.get("scratched")}
    return trio_picks(od, rc.get("trio_pair"), rc.get("wide_odds"), push, p2, nr, model, nr_lo) if fresh else [], uma_picks(od, p2, nr, x_cut, nr_cut)


def pays(rc, trio, uma):
    """候補ごとの払戻(100円あたり。外れは 0)-> (3連複の並び, 馬連の並び)"""
    pay = (rc.get("result") or {}).get("payout") or {}
    return [(pay.get("3連複") or {}).get("-".join(map(str, x["c"])), 0) for x in trio], [(pay.get("馬連") or {}).get("-".join(map(str, sorted((x["u"], x["fav"])))), 0) for x in uma]

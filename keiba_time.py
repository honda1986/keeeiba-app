#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
keiba_time.py -- 過去の走りのタイムを、同じ条件に直した数値(2026-12-27〜。利用者の希望)

■ 数値
  100 = 中央の1勝クラスの平均的な走り(芝・ダートそれぞれで)。1点 = 1km あたり 0.1 秒(1600m なら 0.16 秒 = 約1馬身)。大きいほど速い。
  数値 = 100 + コースの普通のタイムとの差 + 馬場・天気 + 斤量 + ペース + 相手
    コース   … 競馬場・芝ダ・距離ごとの普通のタイム(クラスの差をならして求める)
    馬場・天気 … その日のその競馬場の芝(ダート)が、全体にどれだけ速かった・遅かったか(その日のタイムから測る。良・稍重などが途中で変われば分ける)
    斤量     … 1kg で 1km あたり KIN 秒(同じ馬の続けた2走の差から)。55kg にそろえる
    ペース   … 先頭の前半が、その距離の普通より遅い(速い)と全部の馬のタイムが遅く(速く)なる分。係数 PACE
    相手     … 一緒に走った馬たちの、それまでの数値からの見込みとのずれ(レース全体が遅かった・速かった分)
■ 確かめ方・試して入れなかったもの(枠・同じ日の中の気温や雨など) … README「過去のタイムを同じ条件の数値にする」
■ 先の結果は使わない: 開催日 d の数値は、d の馬柱までに載っている、d より前の走りだけで作る
■ 予想・買い目には使っていない(アプリに出すだけ)。前からある keiba_speed.py(モデルの材料)とは別
■ ファイル: keiba/time/YYYYMMDD.json(アプリがその日を開いたときに読む)
"""
import functools
import glob
import gzip
import json
import os

import numpy as np

import keiba_logic as L

PACE, KIN, OPP, YEARS = 0.3, 0.02, 3.0, 3      # ペースの係数・斤量1kgの秒(1kmあたり)・相手の直しの寄せ・使う年数(tools/time_check.py)
W5 = (5, 4, 3, 2, 1)                            # まとめの数値の重み(前走から順に。今日と同じ芝ダの走りだけ)
FLOOR = 10.0                                    # まとめの数値で、いちばん良い走りからこれより下は数えない
MAX_MARGIN = 2.5                                # 大きく負けた走りは、基準づくりに使わない


@functools.lru_cache(maxsize=None)
def center(venue):
    vi = L.venue_info(venue)[1]
    return vi[0] if vi else "?"


def usable(r):
    """数値にする走りか。地方の走りは含めない(2026-12-27。利用者の希望)"""
    return (r.get("surface") in ("芝", "ダ") and r.get("time") and (r.get("dist") or 0) >= 800 and r.get("date") and r.get("venue")
            and center(r["venue"]) != "nar")


def run_key(r):
    return (r["date"], r["venue"], r["surface"], r["dist"], r.get("race_name"), r.get("n"), r.get("umaban"))


class Runs:
    """馬柱の走りを1回ずつにして集めたもの。add の順は開催日の順(seen = 初めて載った開催日)"""

    def __init__(self):
        self.ix, self.rows, self.prev, self.seen, self.cen = {}, [], [], [], {}

    def add(self, d, runs):
        """1頭分の過去走(新しい順)"""
        last = None
        for r in runs:
            if not usable(r):
                continue
            k = run_key(r)
            i = self.ix.get(k)
            if i is None:
                i = self.ix[k] = len(self.rows)
                if r["venue"] not in self.cen:
                    self.cen[r["venue"]] = center(r["venue"])
                p = r.get("pass") or []
                self.rows.append((r["date"].replace("-", ""), r["venue"], r["surface"], r["dist"], r.get("baba") or "?", r["time"], r.get("last3f") or np.nan,
                                  r.get("kinryo") or 55.0, r["margin"] if r.get("margin") is not None else 99.0, r.get("rank") or 99, r.get("n") or 99,
                                  p[-1] if p else 8, "{}|{}".format(self.cen[r["venue"]], r.get("cls")), r.get("race_name")))
                self.prev.append(-1); self.seen.append(d)
            if last is not None and self.prev[last] < 0:
                self.prev[last] = i               # 同じ馬の1つ前の走り
            last = i


def load(out, until, years=YEARS):
    """開催日 until までの、years 年分の馬柱(keiba/past)。中央の出馬表の分だけ使う(2026年1〜10月は地方の出馬表も集めていて、
    混ぜるとクラスの差・ペース・相手の基準がずれて、当たり方が1ポイントほど下がる。中央の馬が地方で走った分は usable が外す)"""
    rs, lo = Runs(), str(int(until[:4]) - years) + until[4:]
    for f in sorted(glob.glob(out + "/past/*.json.gz")):
        d = os.path.basename(f)[:8]
        if lo <= d <= until:
            with gzip.open(f, "rt", encoding="utf-8") as g:
                for rid, hs in json.load(g).items():
                    if "01" <= rid[4:6] <= "10":
                        for runs in hs.values():
                            rs.add(d, runs)
    return rs


def _codes(*cols):
    m, o = {}, np.empty(len(cols[0]), int)
    for i, k in enumerate(zip(*cols)):
        o[i] = m.setdefault(k, len(m))
    return o, m


def _gm(c, x, w, s=0.0, p=0.0):
    n = int(c.max()) + 1
    return (np.bincount(c, x * w, n) + s * p) / np.maximum(np.bincount(c, w, n) + s, 1e-9)


def _fit(y, cid, bk, ck, dy, ok, rounds=5):
    """y = コースの基準 S(少なければ距離帯 B へ寄せる)+ クラスの差 C + 馬場差 V を、交互に求める"""
    f = np.isfinite(y); y = np.where(f, y, 0.0); w = (ok & f).astype(float)
    C, V = np.zeros(ck.max() + 1), np.zeros(dy.max() + 1)
    c2b = np.zeros(cid.max() + 1, int); c2b[cid] = bk
    for _ in range(rounds):
        r = y - C[ck] - V[dy]
        B = _gm(bk, r, w)
        S = _gm(cid, np.where(np.abs(r - B[bk]) < 8, r, B[bk]), w, 10, B[c2b])
        C = _gm(ck, np.clip(y - S[cid] - V[dy], -3, 3), w, 20)
        V = _gm(dy, np.clip(y - S[cid] - C[ck], -3, 3), w, 4)
    return S, V


def _group_median(c, x):
    """c ごとの x の中央値(NaN は除く。無ければ NaN)"""
    out, g = np.full(int(c.max()) + 1, np.nan), np.isfinite(x)
    cc, xx = c[g], x[g]
    if len(cc):
        o = np.lexsort((xx, cc)); cc, xx = cc[o], xx[o]
        st = np.flatnonzero(np.r_[True, cc[1:] != cc[:-1]]); n = np.diff(np.r_[st, len(cc)])
        out[cc[st]] = (xx[st + (n - 1) // 2] + xx[st + n // 2]) / 2
    return out


def figures(rs, d):
    """開催日 d の時点で分かっている走りの数値。返り {"ix": 走りの番号 -> 行, "p": 各行の [数値, 馬場・天気, 斤量, ペース, 相手], "base": コース -> 普通のタイム, ...}"""
    lo = str(int(d[:4]) - YEARS) + d[4:]
    use = [i for i, r in enumerate(rs.rows) if rs.seen[i] <= d and lo <= r[0] < d]
    if len(use) < 1000:
        return None
    R = [rs.rows[i] for i in use]
    date, venue, surf, dist, baba, tm, l3, kin, mg, rank, n, p9, cls, name = (list(x) for x in zip(*R))
    dist, tm, l3, kin, mg, rank, n, p9 = (np.array(x, float) for x in (dist, tm, l3, kin, mg, rank, n, p9))
    km, v, turf = dist / 1000, tm / (dist / 1000), np.array([s == "芝" for s in surf])
    ok = (mg <= MAX_MARGIN) & ~((mg <= 0) & (rank > 1))
    cid, cm = _codes(venue, surf, dist.astype(int).tolist())
    bk = turf * 4 + np.digitize(dist, [1301, 1601, 2001])
    ck, km_ = _codes(cls); dy, dm = _codes(date, venue, surf, baba)
    rc, _ = _codes(date, venue, surf, dist.tolist(), name, n.tolist()); NR = int(rc.max()) + 1
    kp = KIN * (kin - 55)
    S, V = _fit(v - kp, cid, bk, ck, dy, ok)
    # ペース: 前半(最後の600mより前)の速さから、先頭の前半を見積もる(手元に無い馬がいるので、4角の順位ごとの平均の遅れを引いた中央値)
    ef = (tm - l3) / np.maximum(km - 0.6, 0.2)
    Se, Ve = _fit(ef, cid, bk, ck, dy, ok); el = ef - Se[cid] - Ve[dy]; fin = np.isfinite(el)
    lead = np.full(NR, np.inf); np.minimum.at(lead, rc[fin], el[fin])
    cnt = np.bincount(rc, minlength=NR); full = (cnt[rc] / np.maximum(n, 1) >= .8) & (cnt[rc] >= 6) & fin
    pc = turf * 20 + np.clip(p9, 1, 18).astype(int)
    gap = _gm(np.r_[pc, 39], np.r_[np.where(full, np.clip(np.where(fin, el, 0) - np.where(np.isfinite(lead[rc]), lead[rc], 0), 0, 5), 0), 0], np.r_[full.astype(float), 0], 5)
    ld = np.clip(_group_median(rc, np.where(fin, el - gap[pc], np.nan))[rc], -3, 3)
    g = np.isfinite(ld)
    pace = PACE * np.where(g, np.where(g, ld, 0) - _gm(bk, np.where(g, ld, 0), g.astype(float))[bk], 0)
    F0 = S[cid] + V[dy] + kp - v + pace
    # 相手: 同じ馬の、同じ芝ダのそれまで3走の平均から見込みを出し、レースごとに平均のずれを足す
    at = np.full(len(rs.rows) + 1, -1); at[use] = np.arange(len(use))
    pv = at[np.array(rs.prev)[use]]
    adj = np.zeros(len(F0))
    for _ in range(3):
        F, a, c, cur = F0 + adj, np.zeros(len(F0)), np.zeros(len(F0)), pv.copy()
        for _ in range(6):
            q = (cur >= 0) & (c < 3); j = np.where(q, cur, 0); q &= (turf[j] == turf) & ok[j]
            a += np.where(q, F[j], 0); c += q; cur = np.where(cur >= 0, pv[np.maximum(cur, 0)], -1)
        h = (c > 0) & ok; p = a / np.maximum(c, 1)
        # 見込み = その馬のそれまで + 一緒に走った馬たちのそれまでの平均(強い馬どうしのレースが、全体の平均に引き戻されないように)
        pm = (np.bincount(rc[h], p[h], NR) / np.maximum(np.bincount(rc[h], minlength=NR), 1))[rc]
        X = np.column_stack([np.ones(len(p)), p, pm])
        b = np.linalg.lstsq(X[h], F[h], rcond=None)[0]
        e = np.where(h, np.clip(X @ b - F0, -4, 4), 0)
        adj = (np.bincount(rc, e, NR) / (np.bincount(rc[h], minlength=NR) + OPP))[rc]
    F = F0 + adj
    # 100 = 中央の1勝クラスの平均(芝・ダートそれぞれ)
    one = np.array([c == "jra|2" for c in cls])
    off = {s: float(F[(turf == (s == "芝")) & one & ok].mean()) for s in ("芝", "ダ")}
    o = np.where(turf, off["芝"], off["ダ"])
    # 「今日の条件」= この1年の中央の良馬場のふつう(馬場・ペース・相手の平均。3年の平均だと、今の馬場より遅く出る)
    y1 = str(int(d[:4]) - 1) + d[4:]
    now = np.array([b == "良" and x >= y1 and c.startswith("jra") for b, x, c in zip(baba, date, cls)])
    v0 = {s: float((V[dy] + pace + adj)[(turf == (s == "芝")) & now & ok].mean()) for s in ("芝", "ダ")}
    pts = np.column_stack([100 + 10 * (F - o), 10 * V[dy], 10 * kp, 10 * pace, 10 * adj])
    return {"at": at, "p": pts, "S": {k: float(S[i]) for k, i in cm.items()}, "off": off, "v0": v0}


def std(fg, venue, surf, dist):
    """今日のコース・良馬場(この1年のふつう)・55kg で、数値 0 の走りが 1km あたり何秒か(数値 T なら std - T/10)。初めてのコースなら None"""
    s = fg["S"].get((venue, surf, dist))
    return None if s is None else s + fg["v0"][surf] - fg["off"][surf] + 10


def total(xs):
    """まとめの数値: 新しい順の数値の、重み W5 の平均。いちばん良い走りより FLOOR 点以上悪い走り(不利・大敗)は、そこまでの悪さとして数える"""
    lo = max(xs) - FLOOR
    return sum(w * max(x, lo) for w, x in zip(W5, xs)) / sum(W5[:len(xs)])


def day_table(rs, d, races):
    """その日の中央のレースの馬ごとの数値。{レース: {"a": std, "h": {馬番: {"t": まとめ, "r": [[日付, 場, 芝ダ, 距離, 馬場, 着順, 頭数, タイム, 斤量, 数値, 馬場・天気, 斤量, ペース, 相手], ...]}}}}"""
    fg, out = figures(rs, d), {}
    if not fg:
        return out
    for rid, rc in sorted(races.items()):
        if rc.get("center") != "jra" or rc.get("surface") not in ("芝", "ダ"):
            continue
        hs = {}
        for h in rc.get("horses") or []:
            rows, same = [], []
            for r in (h.get("past") or [])[:5]:
                i = rs.ix.get(run_key(r)) if usable(r) else None
                j = fg["at"][i] if i is not None else -1
                if j < 0:
                    continue
                p = [int(round(x)) for x in fg["p"][j]]
                rows.append([r["date"][2:].replace("-", ""), r["venue"], r["surface"], r["dist"], r.get("baba"), r.get("rank"), r.get("n"), r["time"], r.get("kinryo")] + p)
                if r["surface"] == rc["surface"]:
                    same.append(float(fg["p"][j][0]))
            if rows:
                k = KIN * 10 * ((h.get("kinryo") or 55.0) - 55)            # 今日の斤量ぶん
                hs[str(h["umaban"])] = {"t": round(total(same) - k, 1) if same else None, "r": rows}
        if hs:
            a = std(fg, rc.get("venue"), rc["surface"], rc.get("dist"))
            out[rid] = {"a": None if a is None else round(a, 3), "h": hs}
    return out


def sign(races):
    """作り直すかを見る印(馬柱がそろった馬の数・斤量)"""
    return sum(1 + int(10 * (h.get("kinryo") or 0)) for rc in races.values() if rc.get("center") == "jra" for h in rc.get("horses") or [] if h.get("past"))


def path(out, d):
    return "{}/time/{}.json".format(out, d)


def update(out, d, races, rs=None):
    """開催日 d の数値のファイルを作る(中身が変わらないときは作らない)。作ったら True"""
    sg = sign(races)
    try:
        with open(path(out, d), encoding="utf-8") as f:
            if json.load(f).get("sign") == sg:
                return False
    except (OSError, ValueError):
        pass
    if not sg:
        return False
    if rs is None:
        rs = load(out, d)
        for rc in races.values():                 # まだ保存していない分
            for h in (rc.get("horses") or []) if rc.get("center") == "jra" else []:
                rs.add(d, h.get("past") or [])
    t = day_table(rs, d, races)
    if not t:
        return False
    os.makedirs(os.path.dirname(path(out, d)), exist_ok=True)
    tmp = path(out, d) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"date": d, "sign": sg, "races": t}, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path(out, d))
    return True


_RS = None


def _one(a):
    import keiba as K
    out, d = a
    return d, update(out, d, K.load_day(d)["races"], _RS)


if __name__ == "__main__":
    # python keiba_time.py 20260104 20261227 … この間の開催日の分を作る(それぞれ、その日の時点で分かっていた走りだけで)
    import sys
    from concurrent.futures import ProcessPoolExecutor
    A, B, OUT_ = sys.argv[1], sys.argv[-1], os.environ.get("KEIBA_OUT") or "keiba"
    _RS = load(OUT_, B, YEARS + int(B[:4]) - int(A[:4]))
    DS = [os.path.basename(f)[:8] for f in sorted(glob.glob(OUT_ + "/past/*.json.gz"))]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        R = [d for d, ok in ex.map(_one, [(OUT_, d) for d in DS if A <= d <= B]) if ok]
    print("タイムの数値", len(R), "日", R[:1], R[-1:])

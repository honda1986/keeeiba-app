"""狙い目: 「オッズのわりに来やすい馬」を、後押し(keiba_push.py)とは別の式で出す(中央。2026-12-22 利用者の希望で別物として足した)。

後押しと同じ形(オッズだけの式に足す評価値の式。オッズは学ぶときの土台にだけ使い、点数には使わない)に、
  ・前の5走からの3つの材料(同じコースの3着内の数・同じコースで負け続けた数・前走で下げた度合い)
  ・癖 = 騎手・厩舎・血統・枠などが、これまでオッズの見込みよりどれだけ多く(少なく)来たか
を足したもの。後押しの買い目・「押」のマークには使わない(後押しの買い目は、この式で選ぶと回収率が上がらなかった。README「後押しの精度を上げる」)。
  癖 = Σ(来たか - 見込み) ÷ (Σ 見込み×(1 - 見込み) + K)。1着と3着内の2つ。数が少ない相手は 0 に寄る
  狙い目 = Σ 重み ×(評価値・癖を、レースの中で平均0・ばらつき1にそろえた値)
式と癖の表は keiba_nerai.json(サーバーだけが読む)、境目と成績は keiba/nerai_model.json(アプリも読む)。
毎週の学び直しで tools/train_nerai.py が作り直す。材料の作り方を1か所にするため、予想と学び直しの両方がここを使う(numpy 無しで動く)"""
import json
import os

import keiba_push as PU

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "keiba_nerai.json")
APP_FILE = os.path.join(HERE, "keiba", "nerai_model.json")
PAST_FILE = os.path.join(HERE, "keiba", "nerai_past.json")      # 予想に狙い目が入る前の日の、強い馬・弱い馬(その年を除いて作った式)
MAX_ODDS = 20                                                    # 印を付けるのは単勝20倍以下の馬だけ(確かめた範囲)
KW, KP = 30.0, 60.0                                              # 癖の縮め方(1着・3着内)
ENTS = ("騎手", "厩舎", "父", "母父", "父x芝ダ", "父x距離", "父x道悪", "騎手x場", "騎手x芝ダ", "厩舎x芝ダ", "厩舎x休み明け", "厩舎x騎手",
        "コースx枠", "条件x性", "場x芝ダx馬番")
_M = {}


def past_feats(h, race):
    """前の5走(障害を除く)からの3つの材料。tools/experiments/push_course_drop.py と同じ"""
    past = [r for r in (h.get("past") or []) if r.get("surface") != "障"][:5]
    same = [r for r in past if r.get("venue") == race.get("venue") and r.get("surface") == race.get("surface") and r.get("dist") == race.get("dist")]
    t3 = sum(1 for r in same if r.get("rank") and r["rank"] <= 3)
    f = {"course_top3": t3, "course_miss": len(same) if not t3 else 0, "drop_last": None}
    if past:
        ps, n = past[0].get("pass") or [], past[0].get("n") or 0
        if len(ps) >= 2 and n >= 2:
            f["drop_last"] = max(0, max(ps[i + 1] - ps[i] for i in range(len(ps) - 1))) / n
    return f


def keys(race, h, rest_days, n):
    """癖を数える相手(名前 -> 文字の鍵。分からなければ None)。rest_days = 前走からの日数(初めてなら None)、n = 出走頭数"""
    su, v, di = race.get("surface"), race.get("venue"), race.get("dist") or 0
    b = 0 if di <= 1400 else 1 if di <= 1800 else 2
    wet = "x" if race.get("baba") in (None, "", "良") else "w"
    ped = list(h.get("ped") or []) + [None] * 3
    f, mf, j, t = ped[0], ped[2], h.get("jockey"), h.get("trainer")
    w, sx = h.get("waku") or 0, (h.get("sex_age") or "")[:1]
    wk = 0 if w <= 2 else 1 if w <= 6 else 2
    ub = min(7, int(8 * (h["umaban"] - 1) / max(n, 1)))
    rest = "n" if rest_days is None else 2 if rest_days >= 180 else 1 if rest_days >= 70 else 0
    k = lambda *a: None if any(x in (None, "") for x in a) else "|".join(str(x) for x in a)
    return {"騎手": k(j), "厩舎": k(t), "父": k(f), "母父": k(mf), "父x芝ダ": k(f, su), "父x距離": k(f, b), "父x道悪": k(f, wet), "騎手x場": k(j, v),
            "騎手x芝ダ": k(j, su), "厩舎x芝ダ": k(t, su), "厩舎x休み明け": k(t, rest), "厩舎x騎手": k(t, j), "コースx枠": k(v, su, di, wk),
            "条件x性": k(su, b, sx, race.get("cls") or "-"), "場x芝ダx馬番": k(v, su, b, ub)}


def load(path=FILE):
    """式(無ければ None)。予想のたびに読み直さない"""
    if path not in _M:
        try:
            _M[path] = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError):
            _M[path] = None
    return _M[path]


def score(race, rows, model=None):
    """rows = [(馬番, 材料の dict)](keiba_model.race_rows の返り)-> {馬番: 狙い目の点数}。式が無ければ {}"""
    m = model or load()
    if not m or not rows:
        return {}
    hs = {h["umaban"]: h for h in race.get("horses") or []}
    if any(u not in hs for u, _ in rows):
        return {}
    fs = [dict(f, **past_feats(hs[u], race)) for u, f in rows]
    ks = [keys(race, hs[u], PU.num(f.get("rest_days")), len(rows)) for u, f in rows]
    out = [0.0] * len(rows)
    for name, b in zip(m["features"], m["win"]):
        if b:
            for i, z in enumerate(PU.column(fs, name)):
                out[i] += b * z
    for e, (bw, bp) in m["ent_w"].items():
        tb = m["ents"].get(e) or {}
        vs = [None if k[e] is None else tb.get(k[e], (0.0, 0.0)) for k in ks]          # 表に無い相手は 0(癖が分からない)
        for c, b in ((0, bw), (1, bp)):
            for i, z in enumerate(PU.zs([None if v is None else v[c] for v in vs])):
                out[i] += b * z
    return {u: round(out[i], 4) for i, (u, _) in enumerate(rows)}


def add(race, out, rows):
    """予想(keiba_logic.predict の返り)の馬に狙い目の点数 nr を足す"""
    sc = score(race, rows)
    for h in out.get("horses") or []:
        if h.get("umaban") in sc:
            h["nr"] = sc[h["umaban"]]


def level(v, odds, cuts):
    """1 = 強い(20倍以下の馬の上1割) / -1 = 弱い(下2割) / 0。アプリの nrLv と同じ"""
    if v is None or not cuts or not odds or not 0 < float(odds) <= MAX_ODDS:
        return 0
    return 1 if v >= cuts["hi"] else -1 if v <= cuts["lo"] else 0

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
keiba_logic.py -- 競馬の「買うレースを選ぶ」予想ロジック(取得とは切り離した純粋な計算)

■ 流れ(README の 30 か条をこの順に実装)
  1. 能力を作る(人気・オッズは使わない)            … 規則 5, 20
  2. 加点と減点(コース・距離・馬場・展開・枠・斤量・休み明け・クラス差)
                                                     … 規則 9〜19
  3. 減点が重なった馬を消す(負けパターンの最大公約数) … 規則 11〜13
  4. ◎○を決める(延長は軸にしない / 弱点が同じなら○を替える) … 規則 6〜8, 15
  5. このレースを買うか決める(2強だけ買う。1強・混戦は見送り) … 規則 1〜4
  6. 買い目(◎○2頭固定の3連複・3連単、馬連・ワイド、◎飛びの保険、3頭目に穴)
                                                     … 規則 21〜29
  オッズは最後に「人気との食い違い」を見るだけに使う。

■ 数字はすべて目安。history(収支)で条件別の回収率を見て、閾値を締めていく(規則 30)。
"""

import json
import math
import os
import re
import unicodedata
from datetime import date

# ---------------------------------------------------------------- 競馬場
# 名前 -> (中央/地方, 回り, 坂)
VENUES = {
    "札幌": ("jra", "右", "平坦"), "函館": ("jra", "右", "平坦"), "福島": ("jra", "右", "小坂"),
    "新潟": ("jra", "左", "平坦"), "東京": ("jra", "左", "坂"), "中山": ("jra", "右", "急坂"),
    "中京": ("jra", "左", "急坂"), "京都": ("jra", "右", "平坦"), "阪神": ("jra", "右", "急坂"),
    "小倉": ("jra", "右", "平坦"),
    "門別": ("nar", "右", "平坦"), "盛岡": ("nar", "左", "坂"), "水沢": ("nar", "右", "平坦"),
    "浦和": ("nar", "左", "平坦"), "船橋": ("nar", "左", "平坦"), "大井": ("nar", "右", "平坦"),
    "川崎": ("nar", "左", "平坦"), "金沢": ("nar", "右", "平坦"), "笠松": ("nar", "右", "平坦"),
    "名古屋": ("nar", "右", "平坦"), "園田": ("nar", "右", "平坦"), "姫路": ("nar", "右", "平坦"),
    "高知": ("nar", "右", "平坦"), "佐賀": ("nar", "右", "平坦"), "帯広": ("nar", "直", "坂"),
}
JRA_CODE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
            "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
NAR_CODE = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋",
            "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋",
            "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀", "65": "帯広"}

HEAVY = ("重", "不")
NAR_CLS = {"A1": 4.5, "A2": 4.0, "A3": 3.75, "A4": 3.6, "B1": 3.5, "B2": 3.0, "B3": 2.75,
           "B4": 2.5, "C1": 2.25, "C2": 1.75, "C3": 1.25, "C4": 1.0}          # 道悪とみなす馬場

# ---------------------------------------------------------------- コース傾向(中央)
# keiba_course.json … titanic-online.com「競馬場の特徴」の2021〜2025年の集計(10場78コース)。
# 脚質の数字は「そのレースでの位置取り」なので、どのコースでも逃げ・先行の成績が良く出る。
# そのまま使わず、同じ芝/ダートの全コース平均と比べた「このコースではどれだけ得か」を使う。
COURSE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keiba_course.json")
COURSE_NAR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keiba_course_nar.json")
STYLE_MAP = {"逃げ": "逃げ", "先行": "先行", "差し": "中団", "追込": "後方"}
COURSE_STYLES = ("逃げ", "先行", "中団", "後方")


def _shrink(top3, n, base, k):
    """3着内率を平均へ寄せてから平均との比にする(出走が少ないコースは1に近づく)"""
    return ((top3 + k * base) / (n + k)) / base if base else 1.0


def _course_index(c, g, gf, exact):
    style = {s: round(_shrink(c["style"][s][2], c["style"][s][0], g[s], 100), 3)
             for s in COURSE_STYLES if s in c["style"]}
    tn = sum(v[0] for v in c["waku"].values())
    tt = sum(v[2] for v in c["waku"].values())
    avg = tt / tn if tn else 0
    waku = {int(w): round(_shrink(v[2], v[0], avg, 150), 3) for w, v in c["waku"].items()} if exact and avg else {}
    n12 = sum(c["ninki"].get(k, [0, 0, 0])[0] for k in ("1", "2"))
    t12 = sum(c["ninki"].get(k, [0, 0, 0])[2] for k in ("1", "2"))
    return {"name": "{}{}{}".format(c["venue"], "芝" if c["surface"] == "芝" else "ダ",
                                     c["dist"] if exact else "(場平均)"),
            "exact": exact, "text": c.get("text", {}) if exact else {}, "style_idx": style, "waku_idx": waku,
            "kata": round(_shrink(t12, n12, gf, 100), 3), "races": c["ninki"].get("1", [0])[0],
            "fav_top3": round(t12 / n12, 3) if n12 else None, "url": c.get("url")}


def load_courses(path=COURSE_FILE):
    """(場, 芝/ダ, 距離) -> 傾向。距離が無いときのために (場, 芝/ダ, None) に場の合計も入れる"""
    try:
        raw = json.load(open(path, encoding="utf-8"))["courses"]
    except (OSError, ValueError, KeyError):
        return {}
    out = {}
    for surf in ("芝", "ダ"):
        cs = [c for c in raw if c["surface"] == surf]
        if not cs:
            continue
        g = {}
        for st in COURSE_STYLES:
            n = sum(c["style"].get(st, [0, 0, 0])[0] for c in cs)
            g[st] = sum(c["style"].get(st, [0, 0, 0])[2] for c in cs) / n if n else 0
        n12 = sum(c["ninki"][k][0] for c in cs for k in ("1", "2") if k in c["ninki"])
        gf = sum(c["ninki"][k][2] for c in cs for k in ("1", "2") if k in c["ninki"]) / n12 if n12 else 0
        agg = {}
        for c in cs:
            out[(c["venue"], surf, c["dist"])] = _course_index(c, g, gf, True)
            a = agg.setdefault(c["venue"], {"venue": c["venue"], "surface": surf, "dist": None,
                                            "style": {}, "ninki": {}, "waku": {}})
            for part in ("style", "ninki"):
                for k, v in c[part].items():
                    x = a[part].setdefault(k, [0, 0, 0])
                    for i in range(3):
                        x[i] += v[i]
        for v, a in agg.items():
            out[(v, surf, None)] = _course_index(a, g, gf, False)
    return out


def _nar_index(c, avg_style, avg_fav, venue_note, exact, source):
    """地方の1コース(または1場)の傾向。脚質は記事の率(実際の位置取り)なので、地方全体の平均との比を
    出走数で 1 に寄せる。枠は枠ごとの3着内率をコース平均へ寄せてから比にする"""
    n_all = sum(v[0] for v in c["waku"].values())
    w = n_all / (n_all + 2000.0)
    style = {}
    for st in COURSE_STYLES:
        r = (c["style"].get(st) or {}).get("top3")
        if r and avg_style.get(st):
            style[st] = round(1 + w * (r / avg_style[st] - 1), 3)
    tt = sum(v[2] for v in c["waku"].values())
    avg = tt / n_all if n_all else 0
    waku = {int(k): round(_shrink(v[2], v[0], avg, 150), 3) for k, v in c["waku"].items()} if avg else {}
    n12 = sum(c["ninki"].get(k, [0, 0, 0])[0] for k in ("1", "2"))
    t12 = sum(c["ninki"].get(k, [0, 0, 0])[2] for k in ("1", "2"))
    text = {}
    if c.get("note"):
        text["特徴"] = c["note"]
    if exact and venue_note:
        text["場"] = venue_note
    return {"name": "{}{}{}".format(c["venue"], "芝" if c["surface"] == "芝" else "ダ", c["dist"] or "(場全体)"),
            "exact": exact, "text": text, "style_idx": style, "waku_idx": waku,
            "kata": round(_shrink(t12, n12, avg_fav, 100), 3) if n12 else 1.0,
            "races": c["ninki"].get("1", [0])[0], "fav_top3": round(t12 / n12, 3) if n12 else None,
            "url": c.get("url"), "source": source}


def load_courses_nar(path=COURSE_NAR_FILE):
    """地方の (場, 芝/ダ, 距離) -> 傾向。場全体は (場, ダ, None)。記事に無い場全体は距離ごとの数字を足して作る"""
    try:
        raw = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    courses, venues, source = raw.get("courses", []), {v["venue"]: v for v in raw.get("venues", [])}, raw.get("source", "")
    for v, vc in venues.items():
        if not vc["waku"] or not vc["style"]:
            agg = {"waku": {}, "ninki": {}, "style": {}}
            wsum = {}
            for c in courses:
                if c["venue"] == v and c["surface"] == "ダ" and c["waku"]:
                    for part in ("waku", "ninki"):
                        for k, x in c[part].items():
                            y = agg[part].setdefault(k, [0, 0, 0])
                            for i in range(3):
                                y[i] += x[i]
                    n = sum(x[0] for x in c["waku"].values())
                    for st, r in c["style"].items():
                        if r.get("top3") is not None:
                            a = wsum.setdefault(st, [0.0, 0])
                            a[0] += r["top3"] * n
                            a[1] += n
            agg["style"] = {st: {"top3": round(a[0] / a[1], 1)} for st, a in wsum.items() if a[1]}
            for k in ("waku", "ninki", "style"):
                if not vc[k]:
                    vc[k] = agg[k]
    allc = [c for c in courses if c["waku"]] or list(venues.values())
    avg_style = {}
    for st in COURSE_STYLES:
        num = sum((c["style"].get(st) or {}).get("top3", 0) * sum(x[0] for x in c["waku"].values()) for c in allc
                  if (c["style"].get(st) or {}).get("top3"))
        den = sum(sum(x[0] for x in c["waku"].values()) for c in allc if (c["style"].get(st) or {}).get("top3"))
        avg_style[st] = num / den if den else 0
    n12 = sum(c["ninki"].get(k, [0, 0, 0])[0] for c in allc for k in ("1", "2"))
    avg_fav = sum(c["ninki"].get(k, [0, 0, 0])[2] for c in allc for k in ("1", "2")) / n12 if n12 else 0
    out = {}
    for c in courses:
        vc = venues.get(c["venue"]) or {}
        if c.get("stats") == "場全体":       # 数字の無い距離は場全体の数字に、この距離の説明を付ける
            c = dict(c, **{k: vc.get(k) or {} for k in ("waku", "ninki", "style")})
            out[(c["venue"], c["surface"], c["dist"])] = dict(_nar_index(c, avg_style, avg_fav, vc.get("note"), False, source),
                                                             name="{}ダ{}(数字は場全体)".format(c["venue"], c["dist"]))
            continue
        out[(c["venue"], c["surface"], c["dist"])] = _nar_index(c, avg_style, avg_fav, vc.get("note"), True, source)
    for v, vc in venues.items():
        out[(v, "ダ", None)] = _nar_index(vc, avg_style, avg_fav, None, False, source)
    return out


COURSES = load_courses()
COURSES.update(load_courses_nar())
# 地方のコース傾向を予想に使うか(2026-10-19 から使う。KEIBA_NAR_COURSE=0 で切って比べられる)。
# 切り替えたらモデルを学び直すこと(モデルは30か条の加減点も材料にしているので)
USE_NAR_COURSE = os.environ.get("KEIBA_NAR_COURSE", "1") == "1"


def course_of(race):
    """コース傾向(中央は titanic-online.com、地方はうまめし.com の記事から)。無ければ None"""
    if race.get("surface") not in ("芝", "ダ"):
        return None
    if race.get("center") != "jra" and not USE_NAR_COURSE:
        return None
    return (COURSES.get((race.get("venue"), race["surface"], race.get("dist")))
            or COURSES.get((race.get("venue"), race["surface"], None)))


def course_summary(cs):
    """アプリに出す要約"""
    si = cs["style_idx"]
    front = (si.get("逃げ", 1) + si.get("先行", 1)) / 2
    back = (si.get("中団", 1) + si.get("後方", 1)) / 2
    lean = "前有利" if front - back >= 0.12 else ("差し有利" if back - front >= 0.12 else "脚質の偏り小")
    wi = cs["waku_idx"]
    if wi:
        inner = (wi.get(1, 1) + wi.get(2, 1)) / 2
        outer = (wi.get(7, 1) + wi.get(8, 1)) / 2
        wlean = "内枠有利" if inner - outer >= 0.08 else ("外枠有利" if outer - inner >= 0.08 else "枠の差小")
    else:
        wlean = None
    kata = "堅い" if cs["kata"] >= 1.05 else ("荒れやすい" if cs["kata"] <= 0.95 else "標準")
    return {"name": cs["name"], "exact": cs["exact"], "lean": lean, "waku": wlean, "kata": kata,
            "kata_idx": cs["kata"], "fav_top3": cs["fav_top3"], "races": cs["races"],
            "style_idx": si, "text": cs["text"], "url": cs["url"], "source": cs.get("source")}


# ---------------------------------------------------------------- 閾値(目安)
TH = {
    "min_runners": 7,        # これ未満の頭数は配当が付かないので見送り
    "max_nodata": 0.34,      # 過去走が無い馬がこの割合を超えたら能力が測れないので見送り
    "gap_a": 6.0,            # ◎○と3番手の差。これ以上で「A 2強」
    "gap_b": 3.5,            # これ以上で「B 2強」。未満は見送り
    "one_strong": 8.0,       # ◎と○の差がこれ以上で、2強差が足りなければ「1強」
    "cut_gap": 9.0,          # 3番手の馬からこれ以上離れた馬は消す
    "cut_neg": 3,            # 重い減点(-2以下)がこの数以上重なったら消す
    "alt_taikou": 4.0,       # ○を替えるとき、元の○からこの差までの馬を候補にする
    "aite_max": 5,           # 3連複の相手(3頭目候補)の最大数
    "tan3_aite_max": 4,      # 3連単の3着候補の最大数
    "ana_ninki": 6,          # この人気以下を穴とみなす
    "kata_adj": 0.5,         # 堅いコースは2強の基準をこれだけ下げ、荒れやすいコースは上げる
    "bet_mode": "wide1",     # wide1=ワイド◎-○の1点 / wide=ワイド◎-○×5+相手4点 / full=3連複・3連単・馬連・ワイド
    # 中央の買い方。trio1=3連複◎-○-▲の1点(▲=◎○の次に確率が高い馬)。wide=上の bet_mode のワイド
    # 2024〜2026年の月ごとの確率で、◎80%以上のレースの回収率は 3連複◎○▲ 110%(745R)、ワイド◎-○ 93%(同じレース)。
    # 年ごとでも 101・118・110%(ワイドは 92・90・97%)。tools/experiments/bet_mix.py
    # ただし▲が距離延長(軸不可)のレースはワイド◎-○の1点(3連複 77%・ワイド 100%。延長でない▲は3連複 127%)。
    # 合わせて 112% → 119%、的中 20% → 29%。tools/experiments/trio_third.py
    "jra_bet": "trio1",
    "trio_wide_if": ("距離延長",),
    "course_style_k": 5.0,   # コースの脚質傾向の効き(比の対数 × これ)
    "course_waku_k": 5.0,    # コースの枠順傾向の効き
}
UNIT = 100                   # 1点あたりの金額(円)

# 発走前のオッズ(3連複の組ごとの強さ)の使い方。アプリ(index.html の PRE)と同じ数字(test_keiba.py で確かめる)。
#  pt・alpha … 2頭の組の確率 = pt × 組の強さ(その2頭を含む3連複の組の 1/オッズ の合計。keiba.trio_pair_sums)。
#    3着内の当たり方は 単勝 < ワイド < 3連複 の順に正確(tools/experiments/wide_info.py・trio_vs_wide.py)。
#    ワイドは「下限〜上限」で出て、当たったときの払戻は真ん中でなく下限寄り(下限 + alpha×幅。5年とも 0.34〜0.36、
#    どのオッズの帯でも 0.32〜0.36。tools/experiments/gap_payout.py)。アプリの期待値の箱で使う
#  fresh … 発走前のオッズを使うのは、発走の fresh 分前より後に取ったものだけ。前日発売や朝のオッズはほとんど売れていなくて当てにならない
# 2026-11-14 までは、この数字で「割安ワイド」(3連複の見込みのわりにワイドが売れていない組)も出していた。確定オッズで選べば5年で 115% だが、
# 発走前のオッズで選ぶと確定までにオッズが動いて割安でなくなる(11/14 の実戦: 16レース買って的中0。選んだ組の期待値 1.07 → 確定 0.87)。
# 使わないので消した(調べた記録は README と tools/experiments/trio_pair_wide.py・gap_*.py に残してある)
PRE = {"pt": 0.75, "alpha": 0.35, "fresh": 30}


# 期待値ワイド(2026-11-21): アプリの期待値の表(evInner)のワイドで、期待値が min_ev 以上の組。アプリの EV_WIDE・evWideOf と同じ。
#  確率 = PRE.pt × 3連複から見た組の強さ、期待値 = 確率 × (下限 + PRE.alpha × 幅)。表に出る組 = 確率の高い順に top 組と ◎-○。
#  発走の PRE.fresh 分前より後に取ったオッズだけで出す(確定オッズで選ぶと甘く出る。割安ワイドで確かめた)。
#  2026-11-21 に境目を 1.0 → 0.95 にした(境目以上が無いレースは、アプリがいちばん高い組を参考に出す。買い目・記録には入れない)
# 2026-11-27 から、後押しの式の組の確率(keiba_push.pair_probs = オッズの土台 + 2頭の後押し)でも期待値を出し、push_ev 以上の組だけ買う。
#  2022〜2026年(確定オッズで再現。その年を除いて作った式)で 絞る前 2,383点 108% → 残る 1,833点 112%(104・112・113・114・120%)、
#  外れる 550点 94%(tools/experiments/push_ev.py)。後押しが予想に入っていないレースは絞らない
EV_WIDE = {"min_ev": 0.95, "top": 6, "push_ev": 1.0}


def ev_wide_rows(tp, wide, hk=None, pp=None):
    """期待値ワイドの表に出る組(確率の高い順に top 組と ◎-○)。tp = 組ごとの強さ、wide = ワイドのオッズ、hk = ◎-○ の組("a-b")、
    pp = 後押しの式の組の確率(keiba_push.pair_probs。無ければ None)。
    -> [{"key", "pair", "p", "ev", "odds", "pev"}](pev = 後押しの式の期待値。pp が無い・その組が無ければ None)"""
    rows = []
    for k, v in (wide or {}).items():
        s = (tp or {}).get(k)
        lo, hi = (v[0], v[1]) if isinstance(v, (list, tuple)) else (v, v)
        if not s or not lo or lo <= 1:
            continue
        p = min(PRE["pt"] * s, 0.98); eff = lo + PRE["alpha"] * (hi - lo)
        rows.append({"key": k, "pair": [int(x) for x in k.split("-")], "p": p, "odds": [lo, hi], "ev": p * eff,
                     "pev": pp[k] * eff if pp and k in pp else None})
    rows.sort(key=lambda x: -x["p"])                     # 同じ確率なら元の並び(アプリと同じ)
    show = rows[:EV_WIDE["top"]]
    if hk and not any(x["key"] == hk for x in show):
        show += [x for x in rows if x["key"] == hk]
    return show


def ev_wide_push_ok(x, pp):
    """後押しの式でも期待値が push_ev 以上か。後押しが無いレース(pp が空)は絞らない"""
    return not pp or (x["pev"] is not None and x["pev"] >= EV_WIDE["push_ev"])


def ev_wide_picks(tp, wide, hk=None, pp=None):
    """期待値ワイドの買い目: 表に出る組のうち、期待値が min_ev 以上で、後押しの式でも push_ev 以上の組"""
    return [x for x in ev_wide_rows(tp, wide, hk, pp) if x["ev"] >= EV_WIDE["min_ev"] and ev_wide_push_ok(x, pp)]


# 後押しの買い目(回収重視。2026-11-15): 後押し(keiba_push.py の push)が上5%の馬 x と、1番人気の馬連。
#  x … 1番人気でない・単勝 max_odds 倍以下・push が境目(keiba/push_model.json の cuts.win_top[q])以上。
# 2022〜2026年(その年を除いて作った式)で 4,864点・的中 7.0%・回収率 103%(99・107・100・109・100%)。年に 950〜1,050点、1開催日に 9〜10点。
# 上1割に広げると 9,633点・94%。単勝 x は上5%で 100%、ワイド x-1番人気は 95%(tools/experiments/honmei_not_fav.py)。
# 過去の成績が見劣りするのに売れている馬(後押しが強い)は、同じオッズなら来る。相手は市場がいちばん正しく見ている1番人気にする。
# (2026-11-14〜15 に出していた「堅い買い目」= 1番人気 1.8倍以下の単勝・来そうな確率 45%以上のワイド は、的中は 53%・60% だが
#  回収率 81%・88% なので消した。調べた記録は README と tools/experiments/hit_rate.py)
OSHI = {"q": "0.95", "max_odds": 20.0}


# 後押しの買い目(2026-11-28〜): 1番人気の後押し(1着の式。push)が弱い(単勝20倍以下の馬の中で下20% = cuts.win_top[fav_q])レースで、
#  後押し(2頭とも3着内の式。push2)が上5%(cuts.pair_top[x_q])の馬 x(1番人気でない・単勝 max_odds 倍以下)と、
#  2番人気(x が2番人気なら3番人気)の 馬連 と ワイド(x 1頭につき2点)。
# 2022〜2026年(その年を除いて作った式・確定オッズ)で 約2,000頭(年に約400頭)・馬連 116%(126・99・126・133・95%)・
# ワイド 110%(120・113・95・113・107%)(tools/experiments/oshi_weakfav.py)。1番人気の後押しによらず全部のレースで 馬連 108%・ワイド 102%、
# 相手を1番人気・3〜6番人気にすると 90〜95% に下がる。約170のマスから見つけた形なので、記録で確かめていく。
# 1番人気が fav_min_odds(2.0倍)以下のレースは買わない(2026-11-28。1番人気が 74% 3着内に来て、馬連 94%〈大きい3つを除くと 68%〉・ワイド 108%。
#  2.0倍より上だけにすると 2点合計 113.5% → 117.7%。tools/experiments/oshi2_favodds.py)
# (2026-11-15〜11-27 の「後押しが上5%の馬 × 1番人気 の馬連」は oshi_picks。5年 101.5%。前の形として残す)
# 足す相手(2026-12-07〜): x と組んだ「2頭とも3着内の式」の確率(keiba_push.pair_probs)がいちばん高い馬(x・相手を除く。87% が1番人気)の
#  ワイドを1点足す(x 1頭につき3点)。足した1点はほぼトントン(ワイド 100〜105%)だが、当たる x が 13% → 24%、続けて外れる数が 44 → 18頭、
#  もうけは同じ(前の年までだけで作った式で 2023〜2026年 +41,030円 → +46,960円)。馬連は足さない(94.8%)。tools/experiments/oshi2_mate.py
OSHI2 = {"x_q": "0.95", "fav_q": "0.2", "max_odds": 20.0, "fav_min_odds": 2.0}


def oshi2_mate2(pp, u, skip):
    """足す相手: pp(組 "a-b" -> 2頭とも3着内の式の確率)で u と組んだ確率がいちばん高い馬(skip に入っている馬を除く。同じなら馬番の小さい方)。
    pp が無い・組が無ければ None"""
    best = None
    for k, v in (pp or {}).items():
        if v is None:
            continue
        a, b = (int(t) for t in k.split("-"))
        if u not in (a, b):
            continue
        m = b if a == u else a
        if m in skip:
            continue
        if best is None or v > best[0] or (v == best[0] and m < best[1]):
            best = (v, m)
    return best[1] if best else None


def oshi2_picks(push, push2, odds, fav_cut, x_cut, pp=None):
    """後押しの買い目。push = 馬番 -> 後押し(1着の式)、push2 = 馬番 -> 後押し(2頭とも3着内の式)、odds = 馬番 -> 単勝オッズ、
    fav_cut = 1番人気の後押しが弱い境目(これ以下)、x_cut = 後押しが強い境目(これ以上)、
    pp = 組 -> 2頭とも3着内の式の確率(keiba_push.pair_probs。足す相手を決める。無ければ足さない)。
    -> [{"u": 馬番, "mate": 相手(2番人気。u が2番人気なら3番人気), "fav": 1番人気, "mate2": 足す相手(ワイドだけ。無ければ None)}](馬番の順)。
    1番人気が弱くない・1番人気が fav_min_odds 倍以下・馬が5頭いない・境目が無いなら []"""
    od = {int(u): float(o) for u, o in (odds or {}).items() if o and float(o) > 1.0}
    if len(od) < 5 or fav_cut is None or x_cut is None:
        return []
    rank = sorted(od, key=lambda u: (od[u], u))
    pw = {int(u): v for u, v in (push or {}).items() if v is not None}
    p2 = {int(u): v for u, v in (push2 or {}).items() if v is not None}
    fav = rank[0]
    if fav not in pw or pw[fav] > fav_cut or od[fav] <= OSHI2["fav_min_odds"]:
        return []
    pp_us = {int(t) for k in (pp or {}) for t in k.split("-")}      # 組に出てくる馬(オッズの無い馬 = 取消は足す相手にしない)
    out = []
    for u in sorted(od):
        if u == fav or od[u] > OSHI2["max_odds"] or u not in p2 or p2[u] < x_cut:
            continue
        mate = [v for v in rank if v != u][1]
        out.append({"u": u, "mate": mate, "fav": fav, "mate2": oshi2_mate2(pp, u, {mate} | (set(pp_us) - set(od)))})
    return out


def oshi_picks(push, odds, cut):
    """前の後押しの買い目(2026-11-15〜11-27。後押し〈1着の式〉が上5%の馬 × 1番人気 の馬連。今は oshi2_picks)。push = 馬番 -> 後押し、odds = 馬番 -> 単勝オッズ、cut = 後押しの境目。
    -> [{"u": 馬番, "fav": 1番人気の馬番, "push": 後押し}](馬番の順)。馬が5頭いない・境目が無いなら []"""
    od = {int(u): float(o) for u, o in (odds or {}).items() if o and float(o) > 1.0}
    if len(od) < 5 or cut is None:
        return []
    fav = min(od, key=lambda u: (od[u], u))
    pu = {int(u): v for u, v in (push or {}).items() if v is not None}
    return [{"u": u, "fav": fav, "push": pu[u]} for u in sorted(od)
            if u != fav and od[u] <= OSHI["max_odds"] and u in pu and pu[u] >= cut]


# 1番人気に押があるときの1番人気の単勝(2026-12-21〜。候補として記録を取る段階。買い方は変えていない)。
# 押 = アプリの「押」のマークと同じ: 後押し(2頭とも3着内の式)が上5%(濃い)か、後押し(1着の式)が上1割(薄い)。単勝 max_odds 倍以下。
# 5年(その年を除いて作った式・確定オッズ)で 486R・的中 39.3%・単勝 106.0%(117・91・109・103・106。大きい3つを除くと 103.1%)。
# 1番人気全部は 79.9%、1番人気の後押しが弱いと 72.5%。先に決めた 34 通りのうち、決まりを満たした1つ(tools/experiments/mark_use.py)なので、
# 偶然のこともある。記録で確かめていく
FAVP = {"x_q": "0.95", "w_q": "0.9", "max_odds": 50.0}


def favp_pick(push, push2, odds, w_cut, x_cut):
    """1番人気に押があれば {"u": 1番人気, "lv": 2(濃い)|1(薄い), "odds": 単勝}、無ければ None。
    push・push2 = 馬番 -> 後押し(1着の式・2頭とも3着内の式)、odds = 馬番 -> 単勝オッズ(取消を除く)、
    w_cut = 1着の式の上1割の境目、x_cut = 2頭とも3着内の式の上5%の境目。馬が5頭いない・境目が無いなら None"""
    od = {int(u): float(o) for u, o in (odds or {}).items() if o and float(o) > 1.0}
    if len(od) < 5 or w_cut is None or x_cut is None:
        return None
    fav = min(od, key=lambda u: (od[u], u))
    pw = {int(u): v for u, v in (push or {}).items() if v is not None}.get(fav)
    p2 = {int(u): v for u, v in (push2 or {}).items() if v is not None}.get(fav)
    if od[fav] > FAVP["max_odds"]:
        return None
    lv = 2 if p2 is not None and p2 >= x_cut else 1 if pw is not None and pw >= w_cut else 0
    return {"u": fav, "lv": lv, "odds": od[fav]} if lv else None


# ---------------------------------------------------------------- 文字の整理
def nfkc(s):
    return unicodedata.normalize("NFKC", s or "")


def class_level(text, center="jra"):
    """レース名・条件の文字列からクラスの高さを数にする(中央と地方は別の物差し)"""
    t = nfkc(text).replace(" ", "")
    m = re.search(r"Jpn(III|II|I|3|2|1)", t)
    if m:
        return {"I": 8, "1": 8, "II": 7, "2": 7, "III": 6, "3": 6}[m.group(1)]
    m = re.search(r"G(III|II|I|3|2|1)(?![0-9])", t)
    if m:
        return {"I": 8, "1": 8, "II": 7, "2": 7, "III": 6, "3": 6}[m.group(1)]
    if center == "jra":
        if re.search(r"\(L\)|リステッド|オープン|OP", t):
            return 5
        if re.search(r"3勝|1600万", t):
            return 4
        if re.search(r"2勝|1000万", t):
            return 3
        if re.search(r"1勝|500万", t):
            return 2
        if re.search(r"未勝利|新馬", t):
            return 1
        return None
    if re.search(r"重賞|S[1-3P]|M[1-3]|H[1-3]|オープン|OP", t):
        return 5
    m = re.search(r"([ABC])([1-4])", t)
    if m:
        return NAR_CLS[m.group(0)]
    if re.search(r"新馬|未格付|未勝利|ルーキー", t):
        return 1.0
    return None


def venue_info(name):
    for k, v in VENUES.items():
        if k in (name or ""):
            return k, v
    return None, None


def parse_date(s):
    try:
        y, m, d = (int(x) for x in re.findall(r"\d+", s)[:3])
        return date(y, m, d)
    except Exception:
        return None


# ---------------------------------------------------------------- 1走ごとの評価
def run_score(run, now_center):
    """過去1走のでき。着差(秒)を主に、無ければ着順/頭数。クラス差で補正する。"""
    rank, n = run.get("rank"), run.get("n") or 0
    if not rank or n < 2:
        return None
    m = run.get("margin")
    if m is not None:
        if m <= 0:      # 勝った(カッコは2着との差。マイナス)
            s = 60 + min(-m, 1.0) * 8
        else:
            s = 60 - min(m, 3.0) * 13
    else:
        s = 60 - (rank - 1) / (n - 1) * 36
    # クラス差: 上のクラスでの好走ほど価値が高い
    lv = run.get("cls")
    if lv is not None and run.get("now_cls") is not None:
        c = run.get("center") or now_center
        adj = lv
        if c == "jra" and now_center == "nar":
            adj += 1.5
        elif c == "nar" and now_center == "jra":
            adj -= 1.5
        s += max(-12.0, min(12.0, (adj - run["now_cls"]) * 4))
    return s


def run_style(run):
    """通過順の最初のコーナーで脚質を決める"""
    p = run.get("pass") or []
    n = run.get("n") or 0
    if not p or n < 2:
        return None
    r = (p[0] - 1) / max(n - 1, 1)
    if p[0] == 1:
        return "逃げ"
    if r <= 0.33 or p[0] <= 3:
        return "先行"
    if r <= 0.7:
        return "差し"
    return "追込"


# ---------------------------------------------------------------- 馬ごとの評価
W_RECENT = [1.0, 0.8, 0.65, 0.5, 0.4]


def evaluate_horse(h, race, today):
    """能力(加点の土台)と、減点・加点の理由を出す。人気・オッズは見ない。"""
    center = race["center"]
    past = [dict(r) for r in (h.get("past") or []) if r.get("surface") != "障"][:5]
    for r in past:
        r["now_cls"] = race.get("cls")
        vn, vi = venue_info(r.get("venue"))
        r["center"] = vi[0] if vi else center
        r["dir"] = vi[1] if vi else None
        r["score"] = run_score(r, center)
    scored = [r for r in past if r["score"] is not None]

    # 能力: 加重平均と、良い2走の平均を半々。走数が少なければ平均(45)へ寄せる
    if scored:
        ws = W_RECENT[:len(scored)]
        wmean = sum(r["score"] * w for r, w in zip(scored, ws)) / sum(ws)
        best2 = sorted((r["score"] for r in scored[:4]), reverse=True)[:2]
        raw = 0.5 * wmean + 0.5 * sum(best2) / len(best2)
        k = max(0, 3 - len(scored))
        ability = (raw * len(scored) + 45 * k) / (len(scored) + k)
    else:
        ability = 40.0
    ev = {"umaban": h["umaban"], "ability": round(ability, 1), "plus": [], "minus": [],
          "nruns": len(scored), "axis_ng": [], "weak": set()}

    def plus(t, p):
        ev["plus"].append({"t": t, "p": round(p, 1)})

    def minus(t, p, weak=None):
        ev["minus"].append({"t": t, "p": round(-abs(p), 1)})
        if weak and abs(p) >= 2:      # 軽い減点は「弱点」に数えない
            ev["weak"].add(weak)

    # 脚質
    styles = [run_style(r) for r in past]
    styles = [s for s in styles if s]
    nige = sum(1 for s in styles if s == "逃げ")
    if styles:
        cnt = {}
        for s, w in zip(styles, W_RECENT):
            cnt[s] = cnt.get(s, 0) + w
        style = max(cnt, key=cnt.get)
        if nige / len(styles) >= 0.4:
            style = "逃げ"
    else:
        style = None
    ev["style"] = style

    if not scored:
        minus("過去走なし(能力不明)", 3)
        ev["axis_ng"].append("能力不明")
        return ev
    avg = sum(r["score"] for r in scored) / len(scored)
    last = past[0] if past else {}

    # 規則 14: コース適性(同じ競馬場 / 同じ回り)
    same_v = [r["score"] for r in scored if r.get("venue") and race["venue"] in r["venue"]]
    if len(same_v) >= 1:
        d = sum(same_v) / len(same_v) - avg
        if d >= 3:
            plus("当地実績", min(d * 0.4, 3))
        elif d <= -5:
            minus("当地で凡走", min(-d * 0.3, 3), "コース")
    if race.get("direction") in ("右", "左"):
        same = [r["score"] for r in scored if r.get("dir") == race["direction"]]
        opp = [r["score"] for r in scored if r.get("dir") and r["dir"] != race["direction"]]
        if same and opp and sum(opp) / len(opp) - sum(same) / len(same) >= 6:
            minus("{}回り△".format(race["direction"]), 2, "回り")
        elif not same and len(opp) >= 3:
            minus("{}回り未経験".format(race["direction"]), 1)

    # 芝・ダートの替わり
    surf = [r for r in scored if r.get("surface") == race["surface"]]
    if not surf and race["surface"] in ("芝", "ダ"):
        minus("初{}".format("芝" if race["surface"] == "芝" else "ダート"), 3, "替わり")
        ev["axis_ng"].append("条件替わり")

    # 規則 15: 距離変更(延長は軸にしない)
    dist = race.get("dist") or 0
    if last.get("dist") and dist:
        dd = dist - last["dist"]
        if dd >= 200:
            proven = any(r.get("dist", 0) >= dist - 100 and (r["rank"] or 99) <= 3
                         for r in scored)
            minus("距離延長(+{}m)".format(dd), 1.5 if proven else 3, "延長")
            ev["axis_ng"].append("距離延長")
        elif dd <= -200:
            minus("距離短縮({}m)".format(dd), 1)
    near = [r for r in scored if r.get("dist") and abs(r["dist"] - dist) <= 200]
    if len(scored) >= 3:
        if not near:
            minus("距離実績なし", 2, "距離")
        elif max(r["score"] for r in near) < avg - 4:
            minus("この距離で凡走", 2, "距離")
        elif any((r["rank"] or 99) <= 2 for r in near):
            plus("距離実績", 1.5)

    # 規則 16: 馬場(良と道悪は別物)
    heavy_now = (race.get("baba") or "良")[:1] in HEAVY
    hv = [r["score"] for r in scored if (r.get("baba") or "良")[:1] in HEAVY]
    gd = [r["score"] for r in scored if (r.get("baba") or "良")[:1] not in HEAVY]
    if heavy_now:
        if hv and sum(hv) / len(hv) <= avg - 5:
            minus("道悪△", 4, "道悪")
        elif hv and sum(hv) / len(hv) >= avg + 3:
            plus("道悪巧者", 2)
        elif not hv:
            minus("道悪未経験", 1, "道悪")
    elif hv and gd and sum(gd) / len(gd) <= sum(hv) / len(hv) - 6:
        minus("良馬場△(道悪向き)", 2)

    # 規則 10: 休み明け
    if last.get("date") and today:
        d0 = parse_date(last["date"])
        if d0:
            days = (today - d0).days
            ev["rest_days"] = days
            if days >= 180:
                minus("長期休み明け({}日)".format(days), 5, "休み明け")
                ev["axis_ng"].append("長期休養明け")
            elif days >= 90:
                minus("休み明け({}日)".format(days), 3, "休み明け")

    # 規則 10: 斤量
    if h.get("kinryo") and last.get("kinryo"):
        dk = h["kinryo"] - last["kinryo"]
        if dk >= 3:
            minus("斤量増(+{:g}kg)".format(dk), 3, "斤量")
        elif dk >= 2:
            minus("斤量増(+{:g}kg)".format(dk), 2, "斤量")
        elif dk <= -2:
            plus("斤量減({:g}kg)".format(dk), 1)

    # 規則 10: クラス差(昇級・壁)
    now_cls = race.get("cls")
    if now_cls is not None:
        lv_last = last.get("cls")
        if lv_last is not None and last.get("center", center) == center:
            if now_cls > lv_last and (last.get("rank") or 99) == 1:
                minus("昇級初戦", 2, "クラス")
        good = [r.get("cls") for r in scored
                if r.get("cls") is not None and (r["rank"] or 99) <= 3
                and r.get("center", center) == center]
        if scored and len(scored) >= 3 and (not good or max(good) < now_cls - 0.9):
            minus("クラスの壁", 2, "クラス")
        if good and max(good) >= now_cls + 0.9:
            plus("格上実績", 2)

    # 近走不振
    if len(scored) >= 3 and all((r["rank"] or 99) > max(3, (r["n"] or 0) / 2)
                                for r in scored[:3]):
        minus("近走不振", 3, "近走")

    # 馬体重の大きな増減
    if h.get("wdiff") is not None and abs(h["wdiff"]) >= 10:
        minus("馬体重{:+d}kg".format(h["wdiff"]), 1)

    ev["avg"] = round(avg, 1)
    return ev


def pace_of(evs):
    """規則 17: 逃げ馬の数で展開を読む"""
    nige = sum(1 for e in evs if e.get("style") == "逃げ")
    senko = sum(1 for e in evs if e.get("style") == "先行")
    if nige >= 3:
        return {"pace": "ハイ", "nige": nige, "senko": senko,
                "note": "逃げ馬{}頭。競り合って前が苦しく、差し有利".format(nige)}
    if nige == 0:
        return {"pace": "スロー", "nige": 0, "senko": senko,
                "note": "逃げ馬不在。先行馬の前残りに注意"}
    if nige == 1 and senko <= 2:
        return {"pace": "スロー", "nige": nige, "senko": senko,
                "note": "単騎逃げ濃厚。前残り"}
    return {"pace": "平均", "nige": nige, "senko": senko, "note": "平均ペース"}


def apply_race_context(ev, h, race, pace, n, cs=None):
    """展開・枠(脚質とセット)・コース傾向の加減点"""
    st = ev.get("style")
    p = pace["pace"]

    def plus(t, v):
        ev["plus"].append({"t": t, "p": round(v, 1)})

    def minus(t, v, weak=None):
        ev["minus"].append({"t": t, "p": round(-abs(v), 1)})
        if weak and abs(v) >= 2:
            ev["weak"].add(weak)

    # 規則 17・18: 展開と同型
    if p == "ハイ":
        if st == "逃げ":
            minus("同型多数で競り合い", 4, "前崩れ")
        elif st == "先行":
            minus("ハイペースで先行不利", 2, "前崩れ")
        elif st in ("差し", "追込"):
            plus("ハイペースで差し有利", 1.5)
    elif p == "スロー":
        if st == "逃げ":
            plus("単騎逃げ", 3)
        elif st == "先行":
            plus("スローで前残り", 1.5)
        elif st == "追込":
            minus("スローで届かない", 3, "届かず")
    elif st == "逃げ" and pace["nige"] == 2:
        minus("逃げ馬2頭で競り合い", 2, "前崩れ")

    # 規則 14・17: コースの脚質傾向(中央。全コース平均と比べてこのコースで得か損か)
    key = STYLE_MAP.get(st)
    idx = cs["style_idx"].get(key) if cs and key else None
    if idx:
        v = max(-4.0, min(3.0, TH["course_style_k"] * math.log(idx))) * (1.0 if cs["exact"] else 0.5)
        front = key in ("逃げ", "先行")
        if v >= 0.5:
            plus("コース傾向: " + ("前が残りやすい" if front else "差しが届きやすい"), v)
        elif v <= -0.5:
            minus("コース傾向: " + ("前が残りにくい" if front else "差しが届きにくい"), -v,
                  "コース脚質")

    # 規則 19: 枠は脚質とセットで(地方は1枠が基本不利)
    um, wk = h.get("umaban") or 0, h.get("waku") or 0
    wi = cs["waku_idx"].get(wk) if cs and wk and cs.get("waku_idx") else None
    if wi:
        # コースの枠順成績があるときはそれを使う(下の一般則は使わない)。地方は場全体の成績でも使う
        v = max(-2.5, min(2.5, TH["course_waku_k"] * math.log(wi)))
        if v >= 0.5:
            plus("コース傾向: {}枠有利".format(wk), v)
        elif v <= -0.5:
            minus("コース傾向: {}枠不利".format(wk), -v, "枠")
    elif race["center"] == "nar":
        if wk == 1:
            minus("地方の1枠", 2, "枠")
        elif st in ("逃げ", "先行") and n >= 10 and um >= n - 1:
            minus("外枠の先行", 1, "枠")
    else:
        if st in ("逃げ", "先行") and um > n * 0.7 and (race.get("dist") or 0) <= 1600:
            minus("外枠の先行(短距離)", 2, "枠")
        elif st in ("差し", "追込") and um <= 3 and n >= 14:
            minus("内枠で包まれる懸念", 1, "枠")
        elif st in ("逃げ", "先行") and um <= 3:
            plus("内枠の先行", 1)


def finalize(ev):
    """規則 11〜13: 重い減点が重なるほど評価を下げ、消す"""
    heavy = [m for m in ev["minus"] if m["p"] <= -2]
    stack = 0.0
    if len(heavy) >= 2:
        stack = 2.0 * (len(heavy) - 1)
        ev["minus"].append({"t": "負け要因{}つ重複".format(len(heavy)), "p": -stack})
    ev["n_heavy"] = len(heavy)
    ev["score"] = round(ev["ability"] + sum(x["p"] for x in ev["plus"])
                        + sum(x["p"] for x in ev["minus"]), 1)


# ---------------------------------------------------------------- ◎○と判定
def overlap(a, b):
    """規則 8: ◎○が同じ負け方をしそうか"""
    same = set(a["weak"]) & set(b["weak"])
    if a.get("style") and a.get("style") == b.get("style") and a["style"] in ("逃げ", "追込"):
        same.add("両方{}".format(a["style"]))
    return sorted(same)


def pick_marks(evs):
    """◎=崩れにくい最上位、○=◎と弱点が重ならない次点。
    戻り値: (◎, ○, メモ, 残った弱点の重なり)"""
    ok = [e for e in evs if not e["cut"] and not e["axis_ng"]]
    ok.sort(key=lambda e: -e["score"])
    if len(ok) < 2:
        return None, None, [], []
    hon, first = ok[0], ok[1]
    ovl = overlap(hon, first)
    if not ovl:
        return hon, first, [], []
    for c in ok[2:]:
        if c["score"] < first["score"] - TH["alt_taikou"]:
            break
        if not overlap(hon, c):
            return hon, c, ["○を{}番→{}番に変更(◎と弱点「{}」が重なる)".format(
                first["umaban"], c["umaban"], "・".join(ovl))], []
    return hon, first, [], ovl


def predict(race, today=None, use_model=True, probs=None):
    """1レースの予想。買う/見送りの判定と、買い目まで出す。
    use_model … 3着以内の確率モデル(keiba_model)で◎○と買うレースを決める(無ければ手作りの評価)
    probs     … 馬番 -> 3着以内の確率 を外から渡す(過去の日の検証用。先の結果で学んでいない確率)"""
    if isinstance(today, str):
        today = parse_date(today)
    horses = [h for h in race["horses"] if not h.get("scratched")]
    n = len(horses)
    out = {"verdict": "見送り", "reason": "", "horses": [], "bets": [], "points": 0,
           "stake": 0, "notes": []}
    if race.get("surface") == "障" or race.get("venue") == "帯広":
        out["reason"] = "障害・ばんえいは対象外"
        return out

    evs = [evaluate_horse(h, race, today) for h in horses]
    pace = pace_of(evs)
    out["pace"] = pace
    cs = course_of(race)
    if cs:
        out["course"] = course_summary(cs)
    for e, h in zip(evs, horses):
        apply_race_context(e, h, race, pace, n, cs)
        finalize(e)
    # 能力で消すのは「3番手以下の集団」から大きく離れた馬だけ(2強が抜けていても3着は要る)
    srt = sorted((e["score"] for e in evs), reverse=True)
    third = srt[2] if len(srt) >= 3 else (srt[-1] if srt else 0)
    for e in evs:
        e["cut"] = False
        e["cut_reason"] = ""
        if e["n_heavy"] >= TH["cut_neg"]:
            e["cut"], e["cut_reason"] = True, "負け要因が{}つ重なる".format(e["n_heavy"])
        elif e["score"] <= third - TH["cut_gap"]:
            e["cut"], e["cut_reason"] = True, "能力差が大きい"
    by = {e["umaban"]: e for e in evs}

    def pub(e):
        return {"umaban": e["umaban"], "score": e["score"], "ability": e["ability"],
                "style": e.get("style"), "plus": e["plus"], "minus": e["minus"],
                "cut": e["cut"], "cut_reason": e["cut_reason"], "axis_ng": e["axis_ng"],
                "weak": sorted(e["weak"]), "rest_days": e.get("rest_days"),
                "nruns": e["nruns"], "mark": ""}

    res = [pub(e) for e in sorted(evs, key=lambda e: -e["score"])]
    out["horses"] = res
    rb = {r["umaban"]: r for r in res}

    # 規則 1・4: まず買うレースか
    live = use_model and probs is None
    nodata = sum(1 for e in evs if e["nruns"] == 0)
    if n < TH["min_runners"]:
        out["reason"] = "{}頭立て(配当妙味なし)".format(n)
    elif nodata / n > TH["max_nodata"]:
        out["reason"] = "過去走のない馬が多い(新馬・能力不明)"
    if out.get("reason"):
        if live:                                # 見送るレースにも、狙い目(血統・騎手などの「癖」が主な材料)だけは付ける
            import keiba_model as KM
            KM.add_nerai_only(race, today, out)
        return out

    # 3着以内の確率モデル(手作りの評価・加減点も材料にしている)
    keep = {}
    if live:
        import keiba_model as KM            # keiba_model は keiba_logic を読むので、ここで読む
        probs = KM.probs(race, today, {"horses": res}, keep)
    if probs:
        out = _predict_model(out, res, rb, horses, race, cs, pace, probs)
        if live:
            KM.add_jockey_info(race, out)   # 騎手の得意な競馬場・コース・距離(アプリの表に出す)
            KM.add_push(race, out, keep.get("rows"))   # 後押し(オッズに足す評価値の式。keiba_push.py)
        return out

    hon, tai, memo, ovl = pick_marks(evs)
    if not hon:
        out["reason"] = "軸にできる馬がいない"
        return out
    out["notes"].extend(memo)
    rest = [e for e in evs if e is not hon and e is not tai]
    rest_best = max((e["score"] for e in rest), default=0)
    gap = round(min(hon["score"], tai["score"]) - rest_best, 1)
    gap12 = round(hon["score"] - tai["score"], 1)
    out.update({"gap": gap, "gap12": gap12, "honmei": hon["umaban"], "taikou": tai["umaban"]})
    rb[hon["umaban"]]["mark"] = "◎"
    rb[tai["umaban"]]["mark"] = "○"

    # 規則 2・3: 2強だけ買う(1強・混戦は見送り)
    # コースの堅さで基準を少し動かす(上位人気が崩れにくいコースは2強を信じやすい)
    adj = 0.0
    if cs and cs["exact"]:
        if cs["kata"] >= 1.05:
            adj = -TH["kata_adj"]
            out["notes"].append("{}は堅いコース(1・2番人気の3着内率{:.0%})。2強の基準を{}下げた".format(
                cs["name"], cs["fav_top3"], TH["kata_adj"]))
        elif cs["kata"] <= 0.95:
            adj = TH["kata_adj"]
            out["notes"].append("{}は荒れやすいコース(1・2番人気の3着内率{:.0%})。2強の基準を{}上げ、穴を2頭まで拾う".format(
                cs["name"], cs["fav_top3"], TH["kata_adj"]))
    if ovl:
        out["reason"] = "◎○の弱点が重なる({})".format("・".join(ovl))
        verdict = "見送り"
    elif gap >= TH["gap_a"] + adj:
        verdict, out["reason"] = "A", "2強(3番手と{:.1f}差)".format(gap)
    elif gap >= TH["gap_b"] + adj:
        verdict, out["reason"] = "B", "2強(3番手と{:.1f}差)".format(gap)
    elif gap12 >= TH["one_strong"]:
        verdict, out["reason"] = "見送り", "1強(◎だけが抜けている)"
    else:
        verdict, out["reason"] = "見送り", "混戦(上位の差が小さい)"
    out["verdict"] = verdict

    # 規則 9・13: 消せない馬だけを相手に
    alive = [e for e in sorted(rest, key=lambda e: -e["score"]) if not e["cut"]]
    for r in res:
        if r["cut"]:
            r["mark"] = "×"
    aite = [e["umaban"] for e in alive[:TH["aite_max"]]]
    # 規則 27・28: 3頭目に人気薄を混ぜる(オッズは最後に見る)
    ana = []
    ninki = {h["umaban"]: h.get("ninki") for h in horses}
    for e in alive:
        nk = ninki.get(e["umaban"])
        if nk and nk >= TH["ana_ninki"] and e["n_heavy"] <= 1:
            ana.append(e["umaban"])
    ana = ana[:2 if cs and cs["exact"] and cs["kata"] <= 0.95 else 1]
    if ana:
        # 穴は必ず相手に入れる(あふれた分は評価の低い相手から外す)
        aite = [x for x in aite if x not in ana][:TH["aite_max"] - len(ana)] + ana
    for i, u in enumerate(aite):
        rb[u]["mark"] = "☆" if u in ana else ("▲" if i == 0 else "△")
    out["aite"], out["ana"] = aite, ana

    # 規則 5・20: 人気との食い違い(参考)
    for r in res:
        nk = ninki.get(r["umaban"])
        r["ninki"] = nk
        if nk:
            rank = res.index(r) + 1
            if nk <= 3 and rank >= 6:
                r["odds_note"] = "人気が上"
            elif nk >= 6 and rank <= 3:
                r["odds_note"] = "人気が下"
    hn = ninki.get(hon["umaban"])
    if hn and hn >= 4:
        out["notes"].append("◎が{}番人気(市場の評価と違う。根拠を確認)".format(hn))
    if hn == 1 and hon.get("style") == "逃げ" and pace["nige"] >= 2:
        out["notes"].append("◎は同型の多い人気の逃げ馬。過信禁物")

    if verdict != "見送り":
        out["bets"] = (make_bets_wide(hon["umaban"], tai["umaban"], aite) if TH["bet_mode"].startswith("wide")
                       else make_bets(hon["umaban"], tai["umaban"], aite, verdict, gap12))
        out["points"] = sum(len(b["combos"]) for b in out["bets"])
        out["stake"] = sum(len(b["combos"]) * b["unit"] for b in out["bets"])
    return out


# モデルで買うレースの基準(keiba_model_meta.json の select。無ければこの値)
MODEL_SELECT = {"t2": 0.60, "gap": 0.0, "a": 0.65}
# 利用者が決めた基準。中央と地方は別物なので別々に決める(2026-10-19)。学び直しても変えない。None なら学び直しで選ぶ
#   地方 … ○の確率75%以上(Aは80%以上)で、9頭以上。8頭以下はワイドの配当が安く、月ごとの確率で
#          8頭以下 2〜8月 85%(219R)/ 9月〜 90%(48R)、9頭以上 96%(323R)/ 104%(65R)(2026-10-20)
#   中央 … ◎の確率80%以上(Aは85%以上)。○の確率・3番手との差では絞らない(gap=-1)(2026-10-25 見直し)。
#          2024・2025年で選び、2026年で確かめた。ワイド◎-○は月ごとの確率で 2024年 93% / 2025年 92% / 2026年 97%、
#          的中5割。前の基準(◎60%以上・○40〜50%)は 76% / 82% / 93%。どの年も100%には届いていない
# 予想だけ出して買わない(高知の最終レースのアプリ。KEIBA_PREDICT_ONLY=1)。2024〜2026年で確かめて、勝てる買い方が無かった
PREDICT_ONLY = os.environ.get("KEIBA_PREDICT_ONLY") == "1"
PREDICT_ONLY_REASON = "予想だけ(高知の最終レースは、確かめて勝てる買い方が無かったので買わない)"

MODEL_SELECT_FIXED = {
    "nar": {"t2": 0.75, "n_min": 9},
    # 中央: ◎80%以上で、◎と○の確率の差が15%以上(○も強いと人気どおりで配当が安い。2024・2025年で選び、2026年は 127% → 137%。
    # tools/experiments/strategy_grid.py)
    "jra": {"t1": 0.80, "t2": 0.0, "gap": -1.0, "a_p1": 0.85, "g12": 0.15},
}


def model_select(center="nar"):
    """中央(jra)・地方(nar)の買う基準。t1=◎の下限 / t2=○の下限 / t2_max=○の上限 / gap=○と3番手の差 /
    g12=◎と○の差の下限 / n_min=頭数の下限 / a=Aにする○の下限(a_p1 があれば◎の下限でAにする)"""
    if MODEL_SELECT_FIXED:
        s = dict(MODEL_SELECT, t1=0.0, t2_max=1.01)
        s.update(MODEL_SELECT_FIXED.get(center) or MODEL_SELECT_FIXED["nar"])
        s["a"] = s["t2"] + 0.05
        return s
    try:
        import keiba_model as KM
        _, meta = KM.load()
        sel = (meta or {}).get("select") or {}
        sel = sel.get(center, sel)
        if sel.get("t2") is not None:
            s = dict(MODEL_SELECT, t1=0.0, t2_max=1.01)
            s.update({k: v for k, v in sel.items() if k in ("t1", "t2", "t2_max", "gap", "g12", "n_min", "a_p1")})
            s["a"] = s["t2"] + 0.05
            return s
    except Exception:
        pass
    return dict(MODEL_SELECT, t1=0.0, t2_max=1.01)


def select_text(sel):
    """基準の短い説明(◎80%以上 / ◎60%以上・○40〜50% など)"""
    t = []
    if sel.get("t1"):
        t.append("◎{:.0%}以上".format(sel["t1"]))
    if sel.get("t2_max", 1.01) <= 1:
        t.append("○{:.0%}〜{:.0%}".format(sel["t2"], sel["t2_max"]))
    elif sel.get("t2"):
        t.append("○{:.0%}以上".format(sel["t2"]))
    if sel.get("g12", -1) > 0:
        t.append("◎と○の差{:.0%}以上".format(sel["g12"]))
    return "・".join(t)


def select_ok(sel, p1, p2, p3, n=99):
    """基準に入るか(n=頭数)"""
    return (p1 >= sel["t1"] and sel["t2"] <= p2 < sel["t2_max"] and p2 - p3 >= sel["gap"]
            and p1 - p2 >= sel.get("g12", -1.0) and n >= sel.get("n_min", 0))


def _predict_model(out, res, rb, horses, race, cs, pace, probs):
    """確率で◎○と買うレースを決める。
    ◎○ … 軸にできる馬(規則 15 延長などでない)のうち、3着以内の確率の上位2頭
    相手 … 残りの確率上位2頭
    買う … 中央・地方で別の基準(model_select)。地方は○の確率、中央は◎の確率と○の確率の帯で決める
    買い方 … 中央は3連複◎-○-▲の1点(TH["jra_bet"])。▲が距離延長ならワイド◎-○(TH["trio_wide_if"])。
              地方はワイド(TH["bet_mode"]。wide1 は◎-○の1点)"""
    center = "jra" if race.get("center") == "jra" else "nar"
    sel = model_select(center)
    for r in res:
        r["p3"] = round(float(probs.get(r["umaban"], 0.0)), 3)
    res.sort(key=lambda r: -r["p3"])
    out["horses"] = res
    out["model"] = True
    ok = [r for r in res if not r["axis_ng"]]
    if len(res) < 5 or len(ok) < 2:
        out["reason"] = "軸にできる馬がいない"
        return out
    hon, tai = ok[0], ok[1]
    rest = [r for r in res if r is not hon and r is not tai]
    p1, p2, p3 = hon["p3"], tai["p3"], rest[0]["p3"]
    out.update({"honmei": hon["umaban"], "taikou": tai["umaban"], "gap": round(p2 - p3, 3),
                "gap12": round(p1 - p2, 3), "p3": [p1, p2, p3]})
    hon["mark"], tai["mark"] = "◎", "○"
    for r, m in zip(rest[:2], ("▲", "△")):
        r["mark"] = m
    # 負け要因が重なる馬(cut)にも × の印は付けない(印と紛らわしい。確率に織り込んでいて、買い目からも外さない)
    # ○より確率が上なのに軸にしなかった馬(延長など)を全部書く。○が確率の何番目かも(○が人気薄に見える理由)
    skipped = [r for r in res[:res.index(tai)] if r is not hon and r["axis_ng"]]
    if skipped:
        out["notes"].append("{}は確率では上位だが軸にしない{}".format(
            "・".join("{}番({})".format(r["umaban"], "・".join(r["axis_ng"])) for r in skipped),
            "。○{}番は確率{}位".format(tai["umaban"], res.index(tai) + 1) if res.index(tai) >= 2 else ""))
    w = sorted(set(hon["weak"]) & set(tai["weak"]))
    if w:
        out["notes"].append("◎○の弱点が重なる({})。同じ負け方に注意".format("・".join(w)))
    if PREDICT_ONLY:
        out["verdict"] = "見送り"
        out["reason"] = PREDICT_ONLY_REASON
    elif select_ok(sel, p1, p2, p3, len(horses)):
        a = p1 >= sel["a_p1"] if sel.get("a_p1") else p2 >= sel["a"]
        out["verdict"] = "A" if a else "B"
        out["reason"] = ("◎が堅い(◎の3着内{:.0%}・○{:.0%}。中央の基準 {})".format(p1, p2, select_text(sel)) if center == "jra"
                         else "2強(○の3着内{:.0%}・3番手{:.0%})".format(p2, p3))
    else:
        out["verdict"] = "見送り"
        if len(horses) < sel.get("n_min", 0) and sel["t2"] <= p2:
            out["reason"] = "少頭数({}頭。{}頭以下はワイドの配当が安いので買わない)".format(len(horses), sel["n_min"] - 1)
        elif p1 < sel["t1"]:
            out["reason"] = "◎が基準未満(◎の3着内{:.0%}で基準{:.0%}に届かない)".format(p1, sel["t1"])
        elif p1 - p2 < sel.get("g12", -1.0):
            out["reason"] = "◎と○が近い(◎{:.0%}・○{:.0%}。差が{:.0%}未満だと人気どおりで配当が安い)".format(p1, p2, sel["g12"])
        elif p2 >= sel["t2_max"]:
            out["reason"] = "人気どおり(○の3着内{:.0%}。中央は○{:.0%}〜{:.0%}だけ買う)".format(p2, sel["t2"], sel["t2_max"])
        elif p1 >= sel["t2"] and p1 - p2 >= 0.15:
            out["reason"] = "1強(◎{:.0%}・○{:.0%})".format(p1, p2)
        else:
            out["reason"] = "混戦(○の3着内{:.0%}で基準{:.0%}に届かない)".format(p2, sel["t2"])
    # 規則 5・20: 人気は最後に照らすだけ
    ninki = {h["umaban"]: h.get("ninki") for h in horses}
    for i, r in enumerate(res):
        nk = ninki.get(r["umaban"])
        r["ninki"] = nk
        if nk:
            if nk <= 3 and i >= 5:
                r["odds_note"] = "人気が上"
            elif nk >= 6 and i <= 2:
                r["odds_note"] = "人気が下"
    hn = ninki.get(hon["umaban"])
    if hn and hn >= 4:
        out["notes"].append("◎が{}番人気(市場の評価と違う。根拠を確認)".format(hn))
    out["aite"] = [r["umaban"] for r in rest[:2]]
    out["ana"] = []
    if out["verdict"] != "見送り":
        trio = (center == "jra" and TH.get("jra_bet") == "trio1" and rest
                and not set(rest[0]["axis_ng"]) & set(TH.get("trio_wide_if", ())))
        out["bets"] = (make_bets_trio(hon["umaban"], tai["umaban"], rest[0]["umaban"]) if trio
                       else make_bets_wide(hon["umaban"], tai["umaban"], out["aite"]))
        if center == "jra" and TH.get("jra_bet") == "trio1" and rest and not trio:
            out["notes"].append("▲{}番が{}なので、3連複ではなくワイド◎-○".format(
                rest[0]["umaban"], "・".join(sorted(set(rest[0]["axis_ng"]) & set(TH["trio_wide_if"])))))
        out["points"] = sum(len(b["combos"]) for b in out["bets"])
        out["stake"] = sum(len(b["combos"]) * b["unit"] for b in out["bets"])
    return out


def make_bets_trio(h, t, a):
    """3連複◎-○-▲の1点(中央。◎○と、残りでいちばん確率が高い▲の3頭が3着内で的中)"""
    return [{"type": "3連複", "role": "◎○▲が3着内", "kind": "◎-○-▲", "combos": [sorted([h, t, a])], "unit": UNIT}]


def make_bets_wide(h, t, aite):
    """ワイドだけ。wide1 は◎-○の1点(2026年の再現で回収率がいちばん高かった買い方)"""
    if TH["bet_mode"] == "wide1":
        return [{"type": "ワイド", "role": "◎○が両方3着内", "kind": "◎-○", "combos": [sorted([h, t])], "unit": UNIT}]
    a = [x for x in aite if x not in (h, t)][:2]
    bets = [{"type": "ワイド", "role": "◎○が両方3着内", "kind": "◎-○", "combos": [sorted([h, t])], "unit": UNIT * 5}]
    if a:
        bets.append({"type": "ワイド", "role": "◎と相手が3着内", "kind": "◎-相手",
                     "combos": [sorted([h, x]) for x in a], "unit": UNIT})
        bets.append({"type": "ワイド", "role": "◎が飛んだときの保険", "kind": "○-相手",
                     "combos": [sorted([t, x]) for x in a], "unit": UNIT})
    return bets


def make_bets(h, t, aite, verdict, gap12):
    """規則 21〜29: ◎○2頭固定を中心に、券種ごとに役割を分ける"""
    bets = []
    a3 = [x for x in aite if x not in (h, t)]
    # 3連複 ◎○2頭軸流し(規則 21・22)
    if a3:
        bets.append({"type": "3連複", "role": "◎○が両方3着内+3頭目",
                     "kind": "◎○2頭軸流し",
                     "combos": [sorted([h, t, x]) for x in a3], "unit": UNIT})
    # 3連単 ◎○の1・2着入れ替え(規則 23)。◎が抜けていれば ◎→○ を厚く
    t3 = a3[:TH["tan3_aite_max"]]
    if t3:
        combos = [[h, t, x] for x in t3] + [[t, h, x] for x in t3]
        bets.append({"type": "3連単", "role": "◎○で1・2着(入れ替えも)",
                     "kind": "◎⇄○→相手", "combos": combos, "unit": UNIT})
    # 馬連・ワイド ◎-○(規則 25・26)
    bets.append({"type": "馬連", "role": "◎○で1・2着", "kind": "◎-○",
                 "combos": [sorted([h, t])], "unit": UNIT * (3 if verdict == "A" else 2)})
    bets.append({"type": "ワイド", "role": "◎○が両方3着内(保険)", "kind": "◎-○",
                 "combos": [sorted([h, t])], "unit": UNIT * 3})
    # ◎が飛んだとき(規則 24): ○-相手上位2頭のワイド
    if a3:
        bets.append({"type": "ワイド", "role": "◎が飛んだときの保険", "kind": "○-相手",
                     "combos": [sorted([t, x]) for x in a3[:2]], "unit": UNIT})
    return bets


# ---------------------------------------------------------------- 結果の照合
def settle(pred, result):
    """買い目と結果(着順・払戻)を照らし合わせる。払戻が取れなくても的中は着順で判定。"""
    order = result.get("order") or []
    pay = result.get("payout") or {}
    if len(order) < 3:
        return None
    top2, top3 = set(order[:2]), set(order[:3])
    ret = 0
    for b in pred.get("bets", []):
        b["hit"] = []
        b["ret"] = 0
        paid = pay.get(b["type"]) or {}
        for c in b["combos"]:
            key = "-".join(str(x) for x in (c if b["type"] in ("3連単", "馬単") else sorted(c)))
            hit = False
            if paid:
                # 払戻表があればそれで判定(同着で2組に払戻が出ることがある)
                hit = key in paid
            elif b["type"] == "3連複":
                hit = set(c) == top3
            elif b["type"] == "3連単":
                hit = list(c) == order[:3]
            elif b["type"] == "馬連":
                hit = set(c) == top2
            elif b["type"] == "馬単":
                hit = list(c) == order[:2]
            elif b["type"] == "ワイド":
                hit = set(c) <= top3
            elif b["type"] == "単勝":
                hit = c[0] == order[0]
            if hit:
                yen = paid.get(key)
                b["hit"].append(key)
                if yen:
                    r = int(yen * b["unit"] / 100)
                    b["ret"] += r
                    ret += r
    return {"stake": pred.get("stake", 0), "ret": ret,
            "hit": any(b["hit"] for b in pred.get("bets", [])),
            "honmei_rank": rank_of(order, pred.get("honmei")),
            "taikou_rank": rank_of(order, pred.get("taikou"))}


def rank_of(order, u):
    try:
        return order.index(u) + 1
    except ValueError:
        return None

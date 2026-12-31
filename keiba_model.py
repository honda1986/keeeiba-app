#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
keiba_model.py -- 各馬の「3着以内に来る確率」を出すモデル(LightGBM)

■ なぜ
  2026年1〜10月の再現(2,700レース)で、手作りの能力評価で選んだ ◎-○ のワイドは回収率69%、
  同じレースの1・2番人気のワイドは82%だった。手作りの評価は市場より弱い。
  そこで、過去走・出馬表・コース傾向・30か条の加減点を材料に、3着以内の確率を学習させる。

■ 使うもの(すべてレース前にわかるもの)
  過去5走(着差・着順・クラス・通過順・上がり・その時の人気)、出馬表(枠・斤量・馬体重・性齢)、
  コース傾向(中央)、30か条の評価(能力・加減点・軸不可・消し)。同じレースの他馬との比較も入れる。
■ 使わないもの
  そのレースのオッズ・人気(規則 20。人気は最後に照らすだけ)

■ ファイル
  keiba_model.txt       … 学習したモデル(tools/train_model.py が作る)
  keiba_model_meta.json … 特徴量の並び・上がり3Fの基準・学習の成績
"""

import json
import math
import os
import re
import threading

import keiba_logic as L
import keiba_speed as SP
import keiba_weather as KW

HERE = os.path.dirname(os.path.abspath(__file__))
# 高知の最終レースのアプリは KEIBA_MODEL_TAG=kochi(keiba_model_kochi.txt。中央のモデルと分ける)
TAG = ("_" + os.environ["KEIBA_MODEL_TAG"]) if os.environ.get("KEIBA_MODEL_TAG") else ""
MODEL_FILE = os.path.join(HERE, "keiba_model{}.txt".format(TAG))
META_FILE = os.path.join(HERE, "keiba_model{}_meta.json".format(TAG))

BABA = {"良": 0, "稍": 1, "重": 2, "不": 3}
# 気象の材料(気温・湿度・雨量・天気)。2026-10-22 に試したが良くならなかったので、既定では使わない(1 で使う)
USE_WX = os.environ.get("KEIBA_WX", "0") == "1"
VENUE_ID = {v: i for i, v in enumerate(sorted(L.VENUES))}
STYLE_ID = {"逃げ": 0, "先行": 1, "差し": 2, "追込": 3}
# 同じレースの中で順位・最大との差を取る特徴量
REL = ["sc_mean", "sc_best2", "sc_last", "margin_min", "margin_mean", "rank_ratio_mean",
       "pop_mean", "pop_min", "rule_score", "rule_ability", "l3f_dev_best", "top3_rate",
       "jockey_top3", "jockey_course_top3", "trainer_top3", "spd_best", "spd_best_surf", "spd_mean3", "spd_last", "l3fig_best",
       "spd_adj_best", "spd_adj_mean3"]
# 3着以内のほかに、1・2・4〜8着以内に来る確率も別々のモデルで出して、3着内率を補正する(2027-01-01。中央だけ。topk_probs。
# tools/experiments/top8.py。前だけで学んだモデルで、2024/1〜2025/6・2025/7〜2026/12 のどちらでも当たり方がはっきり良い)
TOPK = (1, 2, 4, 5, 6, 7, 8)
# ロジット(レースの平均を引いたもの)に掛ける重み。3着以内(種を変えた4本の平均)・1・2・4・5・6・7・8着以内の順。5年分で決めた
TOPK_W = (0.298, 0.166, 0.166, 0.127, 0.101, 0.099, 0.079, 0.013)
JT_K = 30          # 騎手・厩舎の3着内率は、乗った数が少ないうちは全体の平均へ寄せる
JT_CTX_K = 20      # 騎手の競馬場・コース・距離帯ごとの3着内率は、乗った数が少ないうちはその騎手のふだんの3着内率へ寄せる
# 騎手の得意な競馬場・コース・距離帯を材料にするか。2026-10-29 に試したが良くならなかったので、既定では使わない(1 で使う)。
# 成績はいつも数えて保存し(keiba_model_meta.json の jt)、アプリの「騎手得意/苦手」の札に使う
USE_JOCKEY_CTX = os.environ.get("KEIBA_JOCKEY_CTX", "0") == "1"
# 自前のコース傾向(2026-11-18): 中央の全部の競馬場・芝ダ・距離(101コース)で、脚質・枠・馬番の位置ごとの
# 「実際の3着内 ÷ 頭数から見た見込み」を、そのレースより前の日までの結果だけで数える(train_model.build が日ごとに足す。
# 予想では keiba_model_meta.json の jt["course"])。記事の表(keiba_course.json)は 78コースだけで、2021〜2025年の集計なので
# 2025年までのレースには先の結果が混ざる。こちらは全コースで、先の結果を使わない。
# 少ないうちは 場×芝ダ → 芝ダ全体 の順に寄せる(期待される3着内の数で CS_K)
CS_K = 30.0


def dist_band(d):
    return 0 if (d or 0) <= 1300 else 1 if d <= 1600 else 2 if d <= 2000 else 3


def l3f_key(surface, dist):
    return "{}{}".format(surface or "?", dist_band(dist))


def _num(x):
    return float(x) if x is not None else float("nan")


def jt_name(h, key):
    """騎手・厩舎の名前(印や記号を落とす)"""
    return re.sub(r"[▲△☆◇★\s]", "", h.get(key) or "") or None


def jt_rate(stats, name):
    """[乗った数, 3着内] -> 平均に寄せた3着内率"""
    if not stats or not name:
        return None, 0
    n, t = stats["by"].get(name, (0, 0))
    base = stats["base"]
    return (t + JT_K * base) / (n + JT_K), n


def jt_ctx(race):
    """騎手の得意を数える場面: 競馬場 / コース(競馬場×芝ダ×距離)/ 芝ダの距離帯"""
    v, s, d = race.get("venue") or "?", race.get("surface") or "?", race.get("dist") or 0
    return {"jockey_venue": v, "jockey_course": "{}{}{}".format(v, s, d), "jockey_dist": "{}{}".format(s, dist_band(d))}


def jt_rate_ctx(stats, key, prior):
    """[乗った数, 3着内] -> その騎手のふだんの3着内率(prior)へ寄せた3着内率"""
    if not stats or not key or prior is None:
        return None, 0
    n, t = stats["by"].get(key, (0, 0))
    return (t + JT_CTX_K * prior) / (n + JT_CTX_K), n


def usual_style(past):
    """ふだんの脚質(過去5走の位置取りでいちばん多いもの。同じ数なら新しい走りの方)"""
    styles = [s for s in (L.run_style(r) for r in past) if s]
    if not styles:
        return None
    top = max(styles.count(s) for s in styles)
    return next(s for s in styles if styles.count(s) == top)


def gate_of(umaban, n):
    """馬番の位置: 内(頭数の1/3まで)・中・外"""
    if not umaban or not n:
        return None
    r = umaban / n
    return "内" if r <= 1 / 3 else "外" if r > 2 / 3 else "中"


def course_keys(race, kind, val):
    """自前のコース傾向の数えるところ: 芝ダ全体 / 場×芝ダ / コース(場×芝ダ×距離)"""
    v, s, d = race.get("venue") or "?", race.get("surface") or "?", race.get("dist") or 0
    return ("S|{}|{}|{}".format(s, kind, val), "V|{}{}|{}|{}".format(v, s, kind, val),
            "C|{}{}{}|{}|{}".format(v, s, d, kind, val))


def course_add(acc, rc):
    """結果の出たレースを自前のコース傾向に足す(acc["course"][key] = [3着内の数, 頭数から見た見込みの数])"""
    if rc.get("center") != "jra" or rc.get("surface") not in ("芝", "ダ"):
        return
    top3 = set((rc.get("result") or {}).get("order", [])[:3])
    hs = [h for h in rc.get("horses") or [] if not h.get("scratched")]
    n = len(hs)
    if n < 5 or len(top3) < 3:
        return
    e = min(3, n) / n
    by = acc.setdefault("course", {})
    for h in hs:
        past = [r for r in (h.get("past") or []) if r.get("surface") != "障"][:5]
        y = int(h["umaban"] in top3)
        for kind, val in (("style", usual_style(past)), ("waku", h.get("waku")), ("gate", gate_of(h.get("umaban"), n)), ("all", "all")):
            if val is None:
                continue
            for k in course_keys(rc, kind, val):
                v = by.setdefault(k, [0, 0.0])
                v[0] += y
                v[1] += e


def course_own(jt, race, kind, val):
    """自前のコース傾向: そのコースでの 実際÷見込み を、同じ芝ダ全体の 実際÷見込み で割った比(1 = 平均。大きいほど得)。
    数が少ないうちは 場×芝ダ、芝ダ全体 の順に寄せる。数えていなければ None"""
    st = (jt or {}).get("course")
    if not st or val is None:
        return None
    by = st["by"]
    ks = course_keys(race, kind, val)
    a0, e0 = by.get(ks[0], (0, 0.0))
    if e0 < 30:
        return None
    base = a0 / e0
    a1, e1 = by.get(ks[1], (0, 0.0))
    r1 = (a1 + CS_K * base) / (e1 + CS_K)
    a2, e2 = by.get(ks[2], (0, 0.0))
    return round((a2 + CS_K * r1) / (e2 + CS_K) / base, 4) if base else None


def center_of(venue):
    vi = L.venue_info(venue)[1]
    return vi[0] if vi else None


def speed_feats(f, past, race, sp):
    """馬場差で補正した走破タイム・上がり3Fの指数(keiba_speed)"""
    fig = [SP.figure(r, sp, "t") for r in past]
    lfg = [SP.figure(r, sp, "l") for r in past]
    v = [x for x in fig if x is not None]
    f["spd_best"] = max(v) if v else None
    f["spd_last"] = fig[0] if fig else None
    f["spd_mean3"] = sum(v[:3]) / len(v[:3]) if v else None
    surf = [x for x, r in zip(fig, past) if x is not None and r.get("surface") == race.get("surface")]
    f["spd_best_surf"] = max(surf) if surf else None
    dist = race.get("dist") or 0
    near = [x for x, r in zip(fig, past) if x is not None and r.get("surface") == race.get("surface")
            and abs((r.get("dist") or 0) - dist) <= 200]
    f["spd_best_dist"] = max(near) if near else None
    lv = [x for x in lfg if x is not None]
    f["l3fig_best"] = max(lv) if lv else None
    f["l3fig_mean"] = sum(lv[:3]) / len(lv[:3]) if lv else None
    # 競馬場ごとの目盛りのずれを足した指数(別の場から来た馬とも比べられる。地方競馬レベル順と力関係の考え方)
    if sp.get("lvl"):
        adj = [x + SP.level(r, sp) for x, r in zip(fig, past) if x is not None]
        f["spd_adj_best"] = max(adj) if adj else None
        f["spd_adj_mean3"] = sum(adj[:3]) / len(adj[:3]) if adj else None
        f["spd_adj_last"] = adj[0] if adj and fig and fig[0] is not None else None


def horse_feats(h, race, today, cs, n, l3f_norm, jt=None, sp=None):
    """1頭分(他馬との比較は race_rows で足す)。jt は騎手・厩舎の成績(そのレースより前の日まで)、
    sp は走破タイムの指数の表(keiba_speed)"""
    center = race["center"]
    past = [dict(r) for r in (h.get("past") or []) if r.get("surface") != "障"][:5]
    for r in past:
        r["now_cls"] = race.get("cls")
        vi = L.venue_info(r.get("venue"))[1]
        r["center"] = vi[0] if vi else center
        r["score"] = L.run_score(r, center)
    sc = [r["score"] for r in past if r["score"] is not None]
    rk = [r for r in past if r.get("rank") and (r.get("n") or 0) > 1]
    mg = [max(-1.0, min(5.0, r["margin"])) for r in past if r.get("margin") is not None]
    pops = [r["ninki"] for r in past if r.get("ninki")]
    f = {}
    f["n_runs"] = len(past)
    f["sc_mean"] = sum(sc) / len(sc) if sc else None
    f["sc_max"] = max(sc) if sc else None
    f["sc_last"] = sc[0] if sc else None
    f["sc_best2"] = sum(sorted(sc, reverse=True)[:2]) / min(2, len(sc)) if sc else None
    f["margin_last"] = mg[0] if mg else None
    f["margin_min"] = min(mg) if mg else None
    f["margin_mean"] = sum(mg[:3]) / len(mg[:3]) if mg else None
    rr = [(r["rank"] - 1) / (r["n"] - 1) for r in rk]
    f["rank_ratio_last"] = rr[0] if rr else None
    f["rank_ratio_mean"] = sum(rr) / len(rr) if rr else None
    f["win_rate"] = sum(1 for r in rk if r["rank"] == 1) / len(rk) if rk else None
    f["top3_rate"] = sum(1 for r in rk if r["rank"] <= 3) / len(rk) if rk else None
    # 前走までの人気(その時の市場の評価。今回のオッズではない)
    f["pop_last"] = pops[0] if pops else None
    f["pop_mean"] = sum(pops) / len(pops) if pops else None
    f["pop_min"] = min(pops) if pops else None
    beat = [r["ninki"] - r["rank"] for r in rk if r.get("ninki")]
    f["beat_pop"] = sum(beat) / len(beat) if beat else None
    # 上がり3F(芝ダ・距離帯の平均との差。小さいほど速い)
    dev = [r["last3f"] - l3f_norm[l3f_key(r.get("surface"), r.get("dist"))]
           for r in past if r.get("last3f") and l3f_key(r.get("surface"), r.get("dist")) in l3f_norm]
    f["l3f_dev_best"] = min(dev) if dev else None
    f["l3f_dev_mean"] = sum(dev) / len(dev) if dev else None
    # 位置取り
    pos = [(r["pass"][0] - 1) / max((r.get("n") or 2) - 1, 1) for r in past if r.get("pass")]
    f["pos_first"] = sum(pos) / len(pos) if pos else None
    f["nige_rate"] = sum(1 for r in past if r.get("pass") and r["pass"][0] == 1) / len(past) if past else None
    # 条件の変化
    last = past[0] if past else {}
    dist = race.get("dist") or 0
    f["dist"] = dist
    f["dist_change"] = dist - last["dist"] if last.get("dist") and dist else None
    best = max((r for r in past if r["score"] is not None), key=lambda r: r["score"], default=None)
    f["dist_from_best"] = dist - best["dist"] if best and best.get("dist") and dist else None
    f["same_surface"] = sum(1 for r in past if r.get("surface") == race.get("surface")) / len(past) if past else None
    f["same_venue_runs"] = sum(1 for r in past if r.get("venue") == race.get("venue"))
    # 移籍・場の変化(地方の記事: 中央からの移籍馬、他場から来た馬)
    f["same_venue_last"] = (1 if past[0].get("venue") == race.get("venue") else 0) if past else None
    f["jra_share"] = sum(1 for r in past if r.get("center") == "jra") / len(past) if past else None
    f["from_jra"] = (1 if center == "nar" and past[0].get("center") == "jra" else 0) if past else None
    f["n_venues"] = len({r.get("venue") for r in past}) if past else None
    d0 = L.parse_date(last.get("date")) if last.get("date") else None
    f["rest_days"] = (today - d0).days if d0 and today else None
    f["kinryo"] = h.get("kinryo")
    f["kinryo_change"] = h["kinryo"] - last["kinryo"] if h.get("kinryo") and last.get("kinryo") else None
    f["weight"] = h.get("weight")
    f["wdiff"] = h.get("wdiff")
    m = re.match(r"(牡|牝|セ|騸)\D*(\d+)", h.get("sex_age") or "")
    f["sex"] = {"牡": 0, "牝": 1, "セ": 2, "騸": 2}[m.group(1)] if m else None
    f["age"] = int(m.group(2)) if m else None
    lv = [r.get("cls") for r in past if r.get("cls") is not None]
    f["cls_now"] = race.get("cls")
    f["cls_diff_last"] = race["cls"] - last["cls"] if race.get("cls") is not None and last.get("cls") is not None else None
    f["cls_diff_max"] = race["cls"] - max(lv) if race.get("cls") is not None and lv else None
    # レースの条件
    f["n"] = n
    f["waku"] = h.get("waku")
    f["umaban_ratio"] = (h.get("umaban") or 0) / max(n, 1)
    f["center"] = 0 if center == "jra" else 1
    f["surface"] = 0 if race.get("surface") == "芝" else 1
    f["baba"] = BABA.get((race.get("baba") or "良")[:1], 0)
    f["venue"] = VENUE_ID.get(race.get("venue"))
    f["final_race"] = 1 if "ファイナル" in (race.get("name") or "") else 0     # 高知ファイナルなど(荒れやすい)
    # コース傾向(中央)
    st = usual_style(past) if past else None
    f["style"] = STYLE_ID.get(st)
    key = L.STYLE_MAP.get(st)
    f["course_style_idx"] = cs["style_idx"].get(key) if cs and key else None
    f["course_waku_idx"] = cs["waku_idx"].get(h.get("waku")) if cs and cs.get("waku_idx") else None
    f["course_kata"] = cs["kata"] if cs and cs.get("exact") else None
    # 自前のコース傾向(中央の全コース。そのレースより前の日までの結果)
    if center == "jra" and jt and jt.get("course"):
        f["cown_style"] = course_own(jt, race, "style", st)
        f["cown_waku"] = course_own(jt, race, "waku", h.get("waku"))
        f["cown_gate"] = course_own(jt, race, "gate", gate_of(h.get("umaban"), n))
        f["cown_n"] = round(jt["course"]["by"].get(course_keys(race, "all", "all")[2], (0, 0.0))[1], 1)
    # 騎手・厩舎(そのレースより前の日までの3着内率)
    jt = jt or {}
    f["jockey_top3"], f["jockey_n"] = jt_rate(jt.get("jockey"), jt_name(h, "jockey"))
    # 騎手の得意な競馬場・コース・距離(それまでの成績)。_diff はふだんより良いか
    jn = jt_name(h, "jockey")
    for k, ctx in (jt_ctx(race) if USE_JOCKEY_CTX else {}).items():
        rate, cnt = jt_rate_ctx(jt.get(k), jn and jn + "|" + ctx, f["jockey_top3"])
        f[k + "_top3"], f[k + "_n"] = rate, cnt
        f[k + "_diff"] = rate - f["jockey_top3"] if rate is not None else None
    f["trainer_top3"], f["trainer_n"] = jt_rate(jt.get("trainer"), jt_name(h, "trainer"))
    if sp:
        speed_feats(f, past, race, sp)
    if USE_WX:
        KW.feats(f, past, race, today)          # 気温・湿度・雨量・天気(keiba_weather.json)
    return f


def race_rows(race, today, pred, l3f_norm, jt=None, sp=None):
    """1レース分の特徴量(馬番の順)。pred は keiba_logic.predict の結果(30か条の評価)"""
    horses = [h for h in race["horses"] if not h.get("scratched")]
    n = len(horses)
    cs = L.course_of(race)
    pe = {x["umaban"]: x for x in (pred or {}).get("horses", [])}
    rows = []
    for h in horses:
        f = horse_feats(h, race, today, cs, n, l3f_norm, jt, sp)
        e = pe.get(h["umaban"], {})
        f["rule_score"] = e.get("score")
        f["rule_ability"] = e.get("ability")
        f["rule_minus"] = sum(m["p"] for m in e.get("minus", [])) if e else None
        f["rule_plus"] = sum(m["p"] for m in e.get("plus", [])) if e else None
        f["rule_axis_ng"] = 1 if e.get("axis_ng") else 0
        f["rule_cut"] = 1 if e.get("cut") else 0
        rows.append((h["umaban"], f))
    # 同じレースの他馬との比較(大きいほど良い/小さいほど良いを揃えずに、順位と最大・最小との差を両方入れる)
    for k in REL:
        vals = [f[k] for _, f in rows if f.get(k) is not None]
        if not vals:
            continue
        hi, lo = max(vals), min(vals)
        mean = sum(vals) / len(vals)
        srt = sorted(vals, reverse=True)
        for _, f in rows:
            v = f.get(k)
            f[k + "_dhi"] = v - hi if v is not None else None
            f[k + "_dlo"] = v - lo if v is not None else None
            f[k + "_dmean"] = v - mean if v is not None else None
            f[k + "_rank"] = srt.index(v) + 1 if v is not None else None
    return rows


def add_jockey_info(race, pred):
    """予想の各馬に、騎手のそれまでの成績 [乗った数, 3着内] を入れる(jk: all / venue / course / dist)。
    モデルを学んだときの成績(keiba_model_meta.json の jt)から。5回以上乗った場面だけ残っている"""
    _, meta = load()
    jt = (meta or {}).get("jt") or {}
    if not jt.get("jockey_course"):
        return
    hs = {h["umaban"]: h for h in race.get("horses") or []}
    ctx = jt_ctx(race)
    for r in pred.get("horses") or []:
        name = jt_name(hs.get(r["umaban"]) or {}, "jockey")
        if not name:
            continue
        jk = {}
        if name in (jt.get("jockey") or {}).get("by", {}):
            jk["all"] = list(jt["jockey"]["by"][name])
        for k, c in ctx.items():
            v = (jt.get(k) or {}).get("by", {}).get(name + "|" + c)
            if v:
                jk[k.replace("jockey_", "")] = list(v)
        if jk.get("all"):
            r["jk"] = jk


# ---------------------------------------------------------------- 予測(アプリで使う)
_MODEL = {"booster": None, "meta": None, "tried": False}
_LOCK = threading.Lock()


def add_push(race, out, rows):
    """予想の馬に後押し(push・push2)を足す(中央だけ。式は keiba/push_model.json。keiba_push.py)"""
    import keiba_push as PU
    if TAG or race.get("center", "jra") != "jra":      # 高知のモデル(TAG)では出さない
        return
    PU.add(out, rows)
    _nerai(race, out, rows)


def _nerai(race, out, rows):
    try:                                  # 狙い目(後押しとは別の式。keiba_nerai.py)。出せなくても予想は続ける
        import keiba_nerai as N
        N.add(race, out, rows)
    except Exception as e:
        print("狙い目を出せない", type(e).__name__, e)


def add_nerai_only(race, today, out):
    """予想を見送るレース(新馬など過去走のない馬が多い・頭数が少ない)に、狙い目だけを足す(中央だけ。2026-12-22)。
    過去の日の狙い目はこのレースも含めて数えているので、これからの日も同じにそろえる。確率・後押しは今までどおり出さない"""
    if TAG or race.get("center", "jra") != "jra":
        return
    bst, meta = load()
    if bst:
        sp = SP.load() if any(k.startswith(("spd_", "l3fig_")) for k in meta["features"]) else None
        _nerai(race, out, race_rows(race, today, out, meta["l3f_norm"], meta.get("jt"), sp))


def model_files(meta):
    """保存したモデルのファイル。乱数の種を変えた何本か(meta["models"]。予想はその平均)。古い形は MODEL_FILE の1本。
    1・2・4〜8着以内のモデル(meta["topk"]["models"])があれば、そのあとに続ける"""
    names = ((meta or {}).get("models") or [os.path.basename(MODEL_FILE)]) + ((meta or {}).get("topk") or {}).get("models", [])
    return [os.path.join(HERE, n) for n in names]


def topk_probs(ps, w=TOPK_W):
    """k着以内率を8つとも使って補正した3着内率。ps = [3着以内, 1着以内, 2, 4, 5, 6, 7, 8着以内](それぞれ1レース分の馬の並び)。
    それぞれのロジットからレースの平均を引き、重み w で足す。レースの合計が3(頭数が少なければ頭数)になる切片を探して足す"""
    n = len(ps[0])
    if n <= 3:
        return [0.99] * n
    z = [0.0] * n
    for p, c in zip(ps, w):
        x = [math.log(v / (1 - v)) for v in (min(max(float(v), 1e-4), 1 - 1e-4) for v in p)]
        m = sum(x) / n
        z = [a + c * (b - m) for a, b in zip(z, x)]
    lo, hi = -25.0, 25.0
    for _ in range(45):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if sum(1 / (1 + math.exp(-v - m)) for v in z) < 3 else (lo, m)
    return [min(0.99, 1 / (1 + math.exp(-v - lo))) for v in z]


def load():
    """([モデル, ...], meta)。読めなければ (None, None)"""
    # 予想は並列に呼ばれる。読み終わる前に「モデルなし」と答えると手作りの評価に落ちるので、読み終わるまで待たせる
    with _LOCK:
        if _MODEL["tried"]:
            return _MODEL["booster"], _MODEL["meta"]
        _MODEL["tried"] = True
        try:
            import lightgbm as lgb
            meta = json.load(open(META_FILE, encoding="utf-8"))
            _MODEL["booster"] = [lgb.Booster(model_file=f) for f in model_files(meta)]
            _MODEL["meta"] = meta
        except Exception as e:          # モデルが無い/lightgbm が無いときは手作りの評価だけで動く
            print("モデルを読めません", type(e).__name__, e)
    return _MODEL["booster"], _MODEL["meta"]


def probs(race, today, pred, keep=None):
    """馬番 -> 3着以内の確率(モデルが無ければ None)。keep(dict)を渡すと、材料(rows)を keep["rows"] に残す(後押しの計算に使う)"""
    bst, meta = load()
    if not bst:
        return None
    sp = SP.load() if any(k.startswith(("spd_", "l3fig_")) for k in meta["features"]) else None
    rows = race_rows(race, today, pred, meta["l3f_norm"], meta.get("jt"), sp)
    if keep is not None:
        keep["rows"] = rows
    if not rows:
        return {}
    X = [[_num(f.get(k)) for k in meta["features"]] for _, f in rows]
    with _LOCK:                         # 同じモデルを並列に使うので、予測は1つずつ。何本かあれば平均
        ps = [b.predict(X) for b in bst]
    tk = meta.get("topk")
    k = len(ps) - len(tk["models"]) if tk else len(ps)
    p = [sum(v) / k for v in zip(*ps[:k])]
    if tk:                              # 1・2・4〜8着以内の確率でも補正する(中央)
        return {u: v for (u, _), v in zip(rows, topk_probs([p] + ps[k:], tk["w"]))}
    # 1レースの3着以内は3頭なので、合計が3になるように揃える(頭数が少ないときは頭数まで)
    tot = sum(p)
    want = min(3, len(p))
    return {u: min(0.99, float(v) * want / tot) if tot else float(v) for (u, _), v in zip(rows, p)}

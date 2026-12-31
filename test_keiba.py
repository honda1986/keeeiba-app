#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""keiba_logic / keiba のパースの確認。  python -m unittest test_keiba"""

import json
import math
import os
import re
import sys
import unittest

import keiba as K
import keiba_logic as L
import keiba_waku as WK


def run(rank, n=14, margin=None, dist=1600, surface="芝", baba="良", venue="東京",
        first=6, date="2026-09-20", kinryo=57.0, name="2勝クラス"):
    return {"date": date, "venue": venue, "rank": rank, "n": n, "margin": margin,
            "dist": dist, "surface": surface, "baba": baba, "pass": [first, first],
            "kinryo": kinryo, "race_name": name, "cls": L.class_level(name)}


def horse(u, runs, waku=None, kinryo=57.0, ninki=None):
    return {"umaban": u, "waku": waku or (u + 1) // 2, "name": "馬{}".format(u),
            "kinryo": kinryo, "past": runs, "ninki": ninki}


def race(horses, **kw):
    r = {"id": "202605040811", "center": "jra", "venue": "東京", "rno": 11,
         "surface": "芝", "dist": 1600, "direction": "左", "baba": "良",
         "cls": 3, "horses": horses}
    r.update(kw)
    return r


def strong(u, first=6, **kw):
    return horse(u, [run(1, margin=-0.4, first=first), run(1, margin=-0.3, first=first),
                     run(2, margin=0.1, first=first)], **kw)


def middle(u, first=8, m=0.9, **kw):
    return horse(u, [run(5, margin=m, first=first), run(6, margin=m + 0.2, first=first),
                     run(4, margin=m - 0.1, first=first)], **kw)


TODAY = "2026-10-18"


class Logic(unittest.TestCase):
    def test_two_strong_is_bought(self):
        hs = [strong(1, first=2), strong(2, first=9)] + [middle(u) for u in range(3, 13)]
        mode, L.TH["bet_mode"] = L.TH["bet_mode"], "full"
        try:
            p = L.predict(race(hs), TODAY, use_model=False)
        finally:
            L.TH["bet_mode"] = mode
        self.assertIn(p["verdict"], ("A", "B"), p["reason"])
        self.assertEqual({p["honmei"], p["taikou"]}, {1, 2})
        types = [b["type"] for b in p["bets"]]
        for t in ("3連複", "3連単", "馬連", "ワイド"):
            self.assertIn(t, types)
        # 3連複は ◎○ が全部の組に入る
        for c in p["bets"][0]["combos"]:
            self.assertTrue({1, 2} <= set(c))
        # 3連単は ◎→○ と ○→◎ の両方
        t3 = next(b for b in p["bets"] if b["type"] == "3連単")["combos"]
        self.assertTrue(any(c[:2] == [p["honmei"], p["taikou"]] for c in t3))
        self.assertTrue(any(c[:2] == [p["taikou"], p["honmei"]] for c in t3))
        self.assertLessEqual(p["points"], 20)

    def test_wide_only_bets(self):
        hs = [strong(1, first=2), strong(2, first=9)] + [middle(u) for u in range(3, 13)]
        p = L.predict(race(hs), TODAY, use_model=False)
        self.assertEqual({b["type"] for b in p["bets"]}, {"ワイド"})
        # ワイド1点: ◎-○を100円だけ
        self.assertEqual([(b["combos"], b["unit"]) for b in p["bets"]], [([sorted([p["honmei"], p["taikou"]])], 100)])
        self.assertEqual(p["stake"], 100)
        mode, L.TH["bet_mode"] = L.TH["bet_mode"], "wide"
        try:
            p = L.predict(race(hs), TODAY, use_model=False)
        finally:
            L.TH["bet_mode"] = mode
        self.assertEqual((p["bets"][0]["unit"], p["stake"]), (500, 900))

    def test_model_mode(self):
        # 確率を外から渡す: ◎○は軸にできる馬の上位2頭。買う基準は中央と地方で別
        hs = [strong(1, first=2), strong(2, first=9)] + [middle(u) for u in range(3, 13)]
        probs = {u: 0.1 for u in range(1, 13)}
        # 地方: ○の確率が基準以上なら買う
        nar = race(hs, center="nar")
        sel = L.model_select("nar")       # 基準は学び直しで変わるので、今の基準で A になる確率にする
        probs.update({1: 0.95, 2: min(0.94, sel["a"] + 0.02), 3: 0.40, 4: 0.30})
        p = L.predict(nar, TODAY, probs=probs)
        self.assertTrue(p["model"])
        self.assertEqual((p["honmei"], p["taikou"], p["aite"]), (1, 2, [3, 4]))
        self.assertEqual(p["verdict"], "A")
        self.assertEqual({b["type"] for b in p["bets"]}, {"ワイド"})
        small = race(hs[:sel["n_min"] - 1], center="nar")   # 少頭数は確率が高くても買わない
        p = L.predict(small, TODAY, probs=probs)
        self.assertEqual(p["verdict"], "見送り")
        self.assertIn("少頭数", p["reason"])
        probs[2] = 0.45                   # ○が基準に届かない → 見送り(1強)
        p = L.predict(nar, TODAY, probs=probs)
        self.assertEqual(p["verdict"], "見送り")
        self.assertIn("1強", p["reason"])
        # 中央: ◎の下限(○の帯があればその中)だけ買う
        jra = race(hs)
        sj = L.model_select("jra")
        mid = (sj["t2"] + min(sj["t2_max"], 1.0)) / 2
        probs.update({1: 0.95, 2: mid, 3: 0.20, 4: 0.15})
        p = L.predict(jra, TODAY, probs=probs)
        self.assertEqual(p["verdict"], "A" if 0.95 >= sj.get("a_p1", 1) else "B")
        # 中央の買い方: 3連複◎-○-▲の1点(▲=◎○の次に確率が高い馬)
        self.assertEqual([(b["type"], b["combos"], b["unit"]) for b in p["bets"]], [("3連複", [[1, 2, 3]], 100)])
        self.assertEqual(p["stake"], 100)
        st = L.settle(p, {"order": [3, 1, 2], "payout": {"3連複": {"1-2-3": 780}}})
        self.assertEqual((st["hit"], st["ret"]), (True, 780))
        self.assertFalse(L.settle(p, {"order": [1, 2, 4], "payout": {"3連複": {"1-2-4": 500}}})["hit"])
        # ▲が距離延長(軸不可)なら、3連複ではなくワイド◎-○の1点
        ext3 = horse(3, [run(1, margin=-0.6, dist=1200)] * 3)
        p = L.predict(race([strong(1, first=2), strong(2, first=9), ext3] + [middle(u) for u in range(4, 13)]), TODAY, probs=probs)
        self.assertIn("距離延長", next(h for h in p["horses"] if h["umaban"] == 3)["axis_ng"])
        self.assertEqual([(b["type"], b["combos"]) for b in p["bets"]], [("ワイド", [[1, 2]])])
        self.assertTrue(any("ワイド◎-○" in n for n in p["notes"]))
        if sj["t2_max"] <= 1:
            probs[2] = min(0.94, sj["t2_max"] + 0.05)   # ○が帯より強い → 見送り
            self.assertEqual(L.predict(jra, TODAY, probs=probs)["verdict"], "見送り")
        if sj.get("g12", -1) > 0:                     # ◎と○が近い → 見送り(人気どおりで配当が安い)
            probs.update({1: 0.95, 2: 0.95 - sj["g12"] + 0.01})
            p = L.predict(jra, TODAY, probs=probs)
            self.assertEqual(p["verdict"], "見送り")
            self.assertIn("◎と○が近い", p["reason"])
        probs.update({1: max(0.0, sj["t1"] - 0.05), 2: mid - 0.06})   # ◎が下限に届かない → 見送り
        self.assertEqual(L.predict(jra, TODAY, probs=probs)["verdict"], "見送り")
        # 延長の馬は確率が高くても軸にしない
        ext = horse(5, [run(1, margin=-0.6, dist=1200)] * 3)
        r2 = race([ext] + [strong(1, first=2), strong(2, first=9)] + [middle(u) for u in (3, 4, 6, 7, 8, 9, 10)])
        probs = {u: 0.1 for u in range(1, 11)}
        probs.update({5: 0.9, 1: 0.8, 2: 0.7})
        p = L.predict(r2, TODAY, probs=probs)
        self.assertEqual((p["honmei"], p["taikou"]), (1, 2))
        self.assertIn(5, p["aite"])
        self.assertIn("5番(距離延長)は確率では上位だが軸にしない。○2番は確率3位", p["notes"])

    def test_predict_only(self):
        # 高知の最終レースのアプリ: 確率と印は出すが、買わない
        hs = [strong(1, first=2), strong(2, first=9)] + [middle(u) for u in range(3, 13)]
        probs = {u: 0.1 for u in range(1, 13)}
        probs.update({1: 0.95, 2: 0.5, 3: 0.4, 4: 0.3})
        old = L.PREDICT_ONLY
        try:
            L.PREDICT_ONLY = True
            p = L.predict(race(hs), TODAY, probs=probs)
        finally:
            L.PREDICT_ONLY = old
        self.assertEqual((p["verdict"], p["reason"], p["bets"]), ("見送り", L.PREDICT_ONLY_REASON, []))
        self.assertEqual((p["honmei"], p["taikou"], p["aite"][0]), (1, 2, 3))

    def test_final_model(self):
        # 高知の最終レース用: 単勝オッズの確率が強く効く式なら、印は人気の順に付け直す。オッズが無ければそのまま
        import keiba_final as F
        hs = [strong(1, first=2), strong(2, first=9)] + [middle(u) for u in range(3, 13)]
        rc = race(hs, center="nar")
        p = L.predict(rc, TODAY, probs={u: 0.6 - u * 0.04 for u in range(1, 13)})
        model = {"feats": F.FEATS, "mu": [0.0] * len(F.FEATS), "sd": [1.0] * len(F.FEATS),
                 "w": [0.0] + [3.0 if k == "lmt3" else 0.0 for k in F.FEATS]}
        self.assertFalse(F.apply(rc, p, model, {}))                       # オッズが無い
        odds = {u: 2.0 + abs(u - 9) * 3 for u in range(1, 13)}            # 9番が1番人気、8・10番が次
        self.assertTrue(F.apply(rc, p, model, odds))
        marks = {h["umaban"]: h["mark"] for h in p["horses"] if h["mark"]}
        self.assertEqual(marks[9], "◎")
        self.assertEqual(p["honmei"], 9)
        self.assertLessEqual(sum(h["p3"] for h in p["horses"]), 3.01)        # レースで合計3(1頭は97%まで)
        self.assertTrue(all("p3_model" in h for h in p["horses"]))
        # 荒れ度: 1番人気のオッズが高いほど、1番人気が3着に来ない確率が高い
        model["chaos"] = {"mu": [1.0, 0.9], "sd": [0.5, 0.05], "w": [0.0, 0.8, 0.3]}
        low = F.chaos(model, {1: 1.3, 2: 8.0, 3: 12.0, 4: 20.0, 5: 30.0})
        high = F.chaos(model, {1: 4.5, 2: 5.0, 3: 6.0, 4: 7.0, 5: 8.0})
        self.assertLess(low, high)
        self.assertIsNone(F.chaos(model, {1: 2.0}))

    def test_chaos_model_jra(self):
        # 中央の荒れ度の式(keiba/chaos_model.json。アプリが出す): 1番人気が堅いほど低く、段の分け方はアプリと同じ
        import keiba_final as F
        m = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keiba", "chaos_model.json"), encoding="utf-8"))
        low = F.chaos(m, {1: 1.3, 2: 8.0, 3: 12.0, 4: 20.0, 5: 30.0, 6: 50.0})
        high = F.chaos(m, {1: 4.5, 2: 5.0, 3: 6.0, 4: 7.0, 5: 8.0, 6: 9.0})
        self.assertLess(low, 0.3)
        self.assertGreater(high, 0.5)
        self.assertEqual([F.chaos_level(v) for v in (0.2, 0.4, 0.55)], ["低", "中", "高"])
        self.assertEqual(len(m["chaos"]["bands"]), 5)
        # 後押しも使う荒れ度(chaos_push。2026-11-26): 1番人気の後押し(2頭とも3着内の式)が小さい
        # (過去の成績が良く見えて買われすぎ)ほど荒れる。1番人気に後押しが無ければ出さない(アプリはオッズだけの式に戻す)。
        # 人気は (オッズ, 馬番) の順
        if m.get("chaos_push"):
            od = {1: 2.0, 2: 4.0, 3: 6.0, 4: 9.0, 5: 15.0, 6: 30.0}
            x = F.chaos_push_x(od, {1: 0.5, 2: 0.0}, {1: 0.2})
            self.assertEqual(len(x), len(m["chaos_push"]["x"]))
            self.assertAlmostEqual(x[2], __import__("math").log(4.0))
            self.assertEqual(x[3], 6.0)
            overbet = F.chaos_push(m, od, {1: 0.0}, {1: -0.5})
            underbet = F.chaos_push(m, od, {1: 0.0}, {1: 0.5})
            self.assertGreater(overbet, underbet)
            self.assertIsNone(F.chaos_push(m, od, {2: 1.0}, {2: 0.5}))
            self.assertEqual(F.chaos_push_x({1: 2.0, 2: 2.0, 3: 6.0, 4: 9.0, 5: 15.0}, {1: 9.0, 2: -9.0}, {1: 9.0, 2: -9.0})[4], 9.0)   # 同じオッズは馬番の小さい方
            self.assertEqual(len(m["chaos_push"]["bands"]), 5)
            self.assertGreaterEqual(m["chaos_push"]["auc"], m["chaos_push"]["auc_odds"])
        # 式の作り方: はっきり分かれる材料なら係数がプラス
        import numpy as np
        X = np.array([[x] for x in np.linspace(-2, 2, 200)]); y = (X[:, 0] > 0).astype(float)
        self.assertGreater(F.fit_logit(X, y)[1], 1.0)

    def test_muddle_is_skipped(self):
        hs = [middle(u, m=0.5 + u * 0.02) for u in range(1, 13)]
        p = L.predict(race(hs), TODAY, use_model=False)
        self.assertEqual(p["verdict"], "見送り")
        self.assertEqual(p["bets"], [])

    def test_one_strong_is_skipped(self):
        hs = [strong(1, first=2)] + [middle(u, m=0.9 + u * 0.01) for u in range(2, 13)]
        p = L.predict(race(hs), TODAY, use_model=False)
        self.assertEqual(p["verdict"], "見送り")

    def test_extension_is_not_axis(self):
        ext = horse(1, [run(1, margin=-0.6, dist=1200), run(1, margin=-0.5, dist=1200),
                        run(1, margin=-0.5, dist=1200)])
        hs = [ext, strong(2, first=2), strong(3, first=9)] + [middle(u) for u in range(4, 13)]
        p = L.predict(race(hs), TODAY, use_model=False)
        self.assertNotIn(1, (p.get("honmei"), p.get("taikou")))
        h1 = next(h for h in p["horses"] if h["umaban"] == 1)
        self.assertIn("距離延長", h1["axis_ng"])

    def test_same_weakness_changes_taikou(self):
        # ◎も次点も逃げ馬 → ○は脚質の違う馬に替える
        hs = [strong(1, first=1), strong(2, first=1), strong(3, first=9)] + \
             [middle(u) for u in range(4, 13)]
        p = L.predict(race(hs), TODAY, use_model=False)
        styles = {h["umaban"]: h["style"] for h in p["horses"]}
        self.assertFalse(styles[p["honmei"]] == styles[p["taikou"]] == "逃げ")

    def test_nar_waku1_penalty(self):
        hs = [strong(1, first=6, waku=1)] + [middle(u) for u in range(2, 11)]
        p = L.predict(race(hs, center="nar", venue="大井", direction="右", cls=3.0), TODAY, use_model=False)
        h1 = next(h for h in p["horses"] if h["umaban"] == 1)
        self.assertTrue(any("1枠" in m["t"] for m in h1["minus"]))

    def test_stacked_losses_are_cut(self):
        bad = horse(5, [run(9, margin=1.5, date="2026-03-01", dist=1200, baba="重"),
                        run(10, margin=1.8, dist=1200), run(9, margin=1.6, dist=1200)],
                    kinryo=60.0)
        hs = [strong(1, first=2), strong(2, first=9), bad] + \
             [middle(u) for u in (3, 4, 6, 7, 8, 9, 10)]
        p = L.predict(race(hs, baba="重"), TODAY, use_model=False)
        h5 = next(h for h in p["horses"] if h["umaban"] == 5)
        self.assertTrue(h5["cut"])
        self.assertEqual(h5["mark"], "×")

    def test_ana_in_third(self):
        hs = [strong(1, first=2, ninki=1), strong(2, first=9, ninki=2)] + \
             [middle(u, m=0.8 + u * 0.03, ninki=u) for u in range(3, 13)]
        p = L.predict(race(hs), TODAY, use_model=False)
        if p["verdict"] != "見送り":
            self.assertTrue(p["ana"])
            self.assertIn(p["ana"][0], p["aite"])

    def test_course_style(self):
        # 函館ダ1700は前が残る(先行はダート平均の1.18倍、後方は半分ほど)
        hs = [strong(1, first=3), strong(2, first=12)] + [middle(u) for u in range(3, 13)]
        p = L.predict(race(hs, venue="函館", surface="ダ", dist=1700, direction="右", cls=2), TODAY, use_model=False)
        self.assertEqual(p["course"]["name"], "函館ダ1700")
        h = {x["umaban"]: x for x in p["horses"]}
        self.assertTrue(any("前が残りやすい" in m["t"] for m in h[1]["plus"]))
        self.assertTrue(any("差しが届きにくい" in m["t"] for m in h[2]["minus"]))
        self.assertIn("コース脚質", h[2]["weak"])

    def test_course_waku(self):
        # 新潟芝1000(千直)は外枠有利・内枠不利
        hs = [horse(u, [run(3, margin=0.3, dist=1000, venue="新潟", first=5)] * 3, waku=(u + 1) // 2)
              for u in range(1, 17)]
        p = L.predict(race(hs, venue="新潟", dist=1000, direction="直", cls=2), TODAY, use_model=False)
        h = {x["umaban"]: x for x in p["horses"]}
        self.assertTrue(any("8枠有利" in m["t"] for m in h[16]["plus"]))
        self.assertTrue(any("1枠不利" in m["t"] for m in h[1]["minus"]))

    def test_course_only_jra(self):
        hs = [strong(1), strong(2)] + [middle(u) for u in range(3, 11)]
        p = L.predict(race(hs, center="nar", venue="大井", direction="右", cls=3.0), TODAY, use_model=False)
        self.assertNotIn("course", p)

    def test_course_fallback(self):
        # 東京芝2300は記事に無い → 東京芝の場平均(脚質だけ半分の重み、枠は使わない)
        cs = L.course_of({"center": "jra", "venue": "東京", "surface": "芝", "dist": 2300})
        self.assertFalse(cs["exact"])
        self.assertEqual(cs["waku_idx"], {})

    def test_course_kata(self):
        hs = [strong(1, first=2), strong(2, first=9)] + [middle(u) for u in range(3, 13)]
        p = L.predict(race(hs), TODAY, use_model=False)                       # 東京芝1600は堅い
        self.assertTrue(any("堅いコース" in n for n in p["notes"]))
        p = L.predict(race(hs, venue="京都", dist=1400, direction="右"), TODAY, use_model=False)  # 京都芝1400は荒れやすい
        self.assertTrue(any("荒れやすいコース" in n for n in p["notes"]))

    def test_settle(self):
        pred = {"honmei": 1, "taikou": 2, "stake": 0, "bets": L.make_bets(1, 2, [3, 4], "A", 2)}
        pred["stake"] = sum(len(b["combos"]) * b["unit"] for b in pred["bets"])
        res = {"order": [2, 1, 4, 3],
               "payout": {"3連複": {"1-2-4": 1500}, "3連単": {"2-1-4": 6000},
                          "馬連": {"1-2": 400}, "ワイド": {"1-2": 200, "1-4": 500, "2-4": 600}}}
        s = L.settle(pred, res)
        self.assertTrue(s["hit"])
        # 3連複1500 + 3連単6000 + 馬連400*3 + ワイド200*3 + 保険ワイド(2-4)600
        self.assertEqual(s["ret"], 1500 + 6000 + 1200 + 600 + 600)
        self.assertEqual(s["honmei_rank"], 2)

    def test_settle_dead_heat(self):
        # 2着同着: 馬連 5-7 と 5-10 の両方に払戻
        pred = {"honmei": 5, "taikou": 10, "bets": [
            {"type": "馬連", "role": "", "kind": "", "combos": [[5, 10]], "unit": 100}], "stake": 100}
        res = {"order": [5, 7, 10], "payout": {"馬連": {"5-7": 3200, "5-10": 2020}}}
        s = L.settle(pred, res)
        self.assertTrue(s["hit"])
        self.assertEqual(s["ret"], 2020)

    def test_class_level(self):
        self.assertEqual(L.class_level("毎日王冠(GⅡ)"), 7)
        self.assertEqual(L.class_level("3歳以上2勝クラス"), 3)
        self.assertEqual(L.class_level("3歳未勝利"), 1)
        self.assertEqual(L.class_level("C2五六", "nar"), 1.75)
        self.assertEqual(L.class_level("東京大賞典(GI)", "nar"), 8)


PAST_HTML = """<table class="Shutuba_Past5_Table"><tr class="HorseList">
<td class="Waku2 Txt_C">2</td><td class="Waku Txt_C">3</td><td>x</td>
<td class="Past Ranking_1"><div class="Data_Item">
 <div class="Data01"><span>2026.09.20 中山</span><span class="Num">1</span></div>
 <div class="Data02"><a>セントライト記念(GII)</a></div>
 <div class="Data05">芝2200 2:11.8 良</div>
 <div class="Data03">15頭 7番 2人 ルメール 57.0</div>
 <div class="Data06">3-3-2-2 (34.2) 486(+4)</div>
 <div class="Data07">ライバル(-0.2)</div></div></td>
<td class="Rest">休養</td></tr></table>"""

RESULT_HTML = """<table class="RaceTable01"><tr class="HorseList"><td><div class="Rank">1</div></td>
<td>2</td><td>3</td><td class="Odds Txt_C">8</td><td class="Odds Txt_R">15.8</td></tr><tr class="HorseList"><td>2</td><td>1</td><td>1</td></tr>
<tr class="HorseList"><td>3</td><td>5</td><td>9</td></tr></table>
<table class="Payout_Detail_Table"><tr class="Fukusho"><th>複勝</th><td class="Result"><div><span>3</span></div>
<div><span>1</span></div><div><span>9</span></div></td><td class="Payout"><span>170円<br>120円<br>310円</span></td></tr>
<tr class="Wakuren"><th>枠連</th><td class="Result"><ul><li><span>1</span></li><li><span>2</span></li></ul></td>
<td class="Payout"><span>560円</span></td></tr>
<tr class="Umaren"><th>馬連</th>
<td class="Result"><ul><li><span>1</span></li><li><span>3</span></li></ul></td>
<td class="Payout"><span>1,230円</span></td></tr>
<tr class="Wide"><th>ワイド</th><td class="Result"><ul><li><span>1</span></li><li><span>3</span></li></ul>
<ul><li><span>3</span></li><li><span>9</span></li></ul><ul><li><span>1</span></li><li><span>9</span></li></ul></td>
<td class="Payout"><span>400円<br>900円<br>700円</span></td></tr>
<tr class="Umatan"><th>馬単</th><td class="Result"><ul><li><span>3</span></li><li><span>1</span></li></ul></td>
<td class="Payout"><span>2,560円</span></td></tr>
<tr class="Tan3"><th>3連単</th><td class="Result"><ul><li><span>3</span></li><li><span>1</span></li><li><span>9</span></li></ul></td>
<td class="Payout"><span>12,340円</span></td></tr></table>"""


ODDS_JRA = """<table><tr><th>枠</th></tr>
<tr><td class="Waku1 W31">1</td><td class="W31">1</td><td class="Mark_User"></td><td class="Horse_Select"></td>
<td class="Horse_Name">シーラーステート</td><td class="Odds Popular">12.5</td></tr>
<tr><td class="Waku1 W31">1</td><td class="W31">2</td><td class="Mark_User"></td><td class="Horse_Select"></td>
<td class="Horse_Name">ブルーリボン</td><td class="Odds Popular">3.1</td></tr></table>"""

ODDS_NAR = """<table><tr><th>人気</th></tr>
<tr><td class="Ninki">1</td><td class="Waku7">8</td><td class="Mark_User"></td>
<td class="Horse_Name">エイシンシームレス</td><td class="Odds">2.0</td></tr>
<tr><td class="Ninki">2</td><td class="Waku4">4</td><td class="Mark_User"></td>
<td class="Horse_Name">スティールシャトル</td><td class="Odds">3.0</td></tr></table>"""

ODDS_BEFORE = ODDS_JRA.replace("12.5", "---.-").replace("3.1", "---.-")


RESULT_NAR = """<table class="RaceTable01 ResultMain"><tr><th>着<br>順</th><th>枠</th><th>馬<br>番</th><th>馬名</th>
<th>人<br>気</th><th>単勝<br>オッズ</th></tr>
<tr><td>1</td><td>4</td><td>5</td><td>A</td><td>3</td><td>6.2</td></tr>
<tr><td>2</td><td>1</td><td>1</td><td>B</td><td>1</td><td>1.8</td></tr>
<tr><td>3</td><td>6</td><td>8</td><td>C</td><td>7</td><td>25.0</td></tr>
<tr><td>取消</td><td>2</td><td>2</td><td>D</td><td></td><td></td></tr></table>"""


class Parse(unittest.TestCase):
    def test_result_nar(self):
        r = K.parse_result(RESULT_NAR)
        self.assertEqual(r["order"], [5, 1, 8])
        self.assertEqual((r["ninki"]["8"], r["odds"]["8"]), (7, 25.0))

    def test_odds(self):
        self.assertEqual(K.parse_odds_form(ODDS_JRA), {1: (12.5, None), 2: (3.1, None)})
        self.assertEqual(K.parse_odds_form(ODDS_NAR), {8: (2.0, 1), 4: (3.0, 2)})
        self.assertEqual(K.parse_odds_form(ODDS_BEFORE), {})

    def test_trio_odds(self):
        j = {"status": "middle", "data": {"odds": {"7": {"010203": ["3,602.0", "0", "299"], "020309": ["12.3", "0", "5"],
                                                          "030409": ["45.1", "0", "40"]}}}}
        self.assertEqual(K.parse_trio_odds(j), {"1-2-3": 3602.0, "2-3-9": 12.3, "3-4-9": 45.1})
        self.assertEqual(K.parse_trio_odds(j, (9, 2)), {"2-3-9": 12.3})       # ◎○を含む組だけ
        self.assertEqual(K.parse_trio_odds({"data": {"odds": {}}}), {})

    def test_oshi(self):
        # 後押しの買い目: 後押しが境目以上の馬 x(1番人気でない・単勝20倍以下)と、1番人気の馬連
        odds = {1: 2.0, 2: 5.0, 3: 9.0, 4: 20.0, 5: 20.1, 6: 40.0}
        push = {1: 0.9, 2: 0.3, 3: 0.1, 4: 0.25, 5: 0.9, 6: 0.9}
        pk = L.oshi_picks(push, odds, 0.2171)
        self.assertEqual([(x["u"], x["fav"]) for x in pk], [(2, 1), (4, 1)])          # 1番人気(1)・20倍より上(5・6)・境目より下(3)は入らない
        self.assertEqual(L.oshi_picks({"2": 0.3}, {"1": 2.0, "2": 5.0, "3": 9.0, "4": 20.0, "5": 30.0}, 0.2171)[0]["u"], 2)     # 馬番は文字でもよい
        self.assertEqual(L.oshi_picks({2: 0.2171}, {1: 2.0, 2: 5.0, 3: 9.0, 4: 20.0, 5: 30.0}, 0.2171)[0]["push"], 0.2171)      # ちょうど境目は入る
        self.assertEqual(L.oshi_picks({1: 0.5, 2: 0.5}, {1: 2.0, 2: 2.0, 3: 9.0, 4: 20.0, 5: 30.0}, 0.2)[0]["fav"], 1)          # 同じオッズなら馬番の小さい方が1番人気
        self.assertEqual(L.oshi_picks(push, {1: 2.0, 2: 5.0, 3: 9.0, 4: 20.0}, 0.2171), [])                                      # 5頭いない
        self.assertEqual(L.oshi_picks(push, odds, None), [])                                                                    # 境目が無い(式が無い)
        self.assertEqual(L.oshi_picks({2: None}, odds, 0.2171), [])
        # アプリの数字(index.html の OSHI2・PRE)と同じ。消した買い目(割安ワイド・堅い買い目)がアプリに残っていないこと
        html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keiba", "index.html"), encoding="utf-8").read()
        m = re.search(r'const OSHI2 = \{x_q: "([\d.]+)", fav_q: "([\d.]+)", max_odds: (\d+), fav_min_odds: ([\d.]+), margin: ([\d.]+)\};', html)
        self.assertEqual((m.group(1), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5))),
                         (L.OSHI2["x_q"], L.OSHI2["fav_q"], L.OSHI2["max_odds"], L.OSHI2["fav_min_odds"], L.OSHI2["margin"]))
        m = re.search(r"const PRE = \{pt: ([\d.]+), alpha: ([\d.]+), fresh: ([\d.]+)\};", html)
        self.assertEqual([float(x) for x in m.groups()], [L.PRE[k] for k in ("pt", "alpha", "fresh")])
        self.assertNotIn("割安", html)
        self.assertNotIn("堅い買い目", html)

    def test_oshi_history(self):
        # 後押しの買い目の日ごとの成績: PUSH_FROM より前は push_model.json の days、そこからは予想に入っている push と確定オッズで数える
        import tempfile, keiba_push as PU
        hs = [{"umaban": u} for u in (1, 2, 3, 4, 5, 6)]
        ph = [{"umaban": 1, "push": 0.9, "push2": 0.0}, {"umaban": 2, "push": 0.3, "push2": 0.0}, {"umaban": 3, "push": 0.25, "push2": 0.0},
              {"umaban": 4, "push": -0.1, "push2": 0.0}, {"umaban": 5, "push": 0.5, "push2": 0.0}, {"umaban": 6}]
        res = {"order": [1, 3, 2], "odds": {"1": 1.5, "2": 4.0, "3": 9.0, "4": 15.0, "5": 30.0, "6": 12.0}, "payout": {"馬連": {"1-3": 620}}}
        race = {"horses": hs, "result": res, "pred": {"verdict": "見送り", "horses": ph}}
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "days"))
            json.dump({"date": "20261115", "races": {"202605050811": race, "202605050812": dict(race, result={"order": [1]})}}, open(os.path.join(tmp, "days", "20261115.json"), "w"))
            json.dump({"date": "20261108", "races": {"202605050811": race}}, open(os.path.join(tmp, "days", "20261108.json"), "w"))     # PUSH_FROM より前は数え直さない
            keep = K.OUT
            K.OUT = tmp
            PU._M["m"] = {"cuts": {"win_top": {"0.95": 0.2171}}, "days": [["20261107", 9, 1, 1200], ["20261115", 99, 9, 9999]]}
            try:
                out = K.oshi_history()
            finally:
                K.OUT = keep
                PU._M.clear()
        # 1番人気は1番。2番(0.3)・3番(0.25)が後押しの馬 → 馬連 1-2(外れ)・1-3(620円)。5番は20倍より上、6番は push が無い
        self.assertEqual(out, [["20261107", 9, 1, 1200], ["20261115", 2, 1, 620]])

    def test_push(self):
        # 後押し: 評価値をレースの中で平均0・ばらつき1にそろえて、重みを掛けて足す(keiba_push.py)
        import keiba_push as PU
        z = PU.zs([1.0, 2.0, 3.0, None])
        self.assertEqual(z[3], 0.0)                                          # 無い値は 0(平均)
        self.assertAlmostEqual(z[0], -1.2247, places=3); self.assertAlmostEqual(z[1], 0.0); self.assertAlmostEqual(z[2], 1.2247, places=3)
        self.assertEqual(PU.zs([5, 5, 5]), [0.0, 0.0, 0.0])                  # 差が無ければ全部 0
        self.assertEqual(PU.zs([None, None]), [0.0, 0.0])
        self.assertEqual(max(PU.zs([0] * 30 + [100])), 3.0)                  # ±3 で切る
        fs = [{"a": 1, "style": 0}, {"a": 3, "style": 2}, {"a": None, "style": 2}, {"a": 2, "style": None}]
        self.assertEqual([round(v, 3) for v in PU.column(fs, "a")], [-1.225, 1.225, 0.0, 0.0])
        self.assertEqual([round(v, 3) for v in PU.column(fs, "style=2")], [-1.0, 1.0, 1.0, -1.0])   # 種類は 0/1 にしてからそろえる
        m = {"features": ["a", "style=2"], "win": [0.1, 0.0], "pair": [-0.2, 0.05]}
        sc = PU.score([(3, fs[0]), (5, fs[1]), (7, fs[2]), (9, fs[3])], m)
        self.assertEqual(sc[3], (round(0.1 * -1.2247, 4), round(-0.2 * -1.2247 + 0.05 * -1.0, 4)))
        self.assertEqual(sc[7], (0.0, 0.05))
        self.assertEqual(PU.score([], m), {})
        self.assertEqual([PU.level(v, [-0.1, 0.2]) for v in (-0.3, -0.1, 0.0, 0.2, 0.5, None)], [0, 0, 1, 2, 2, None])
        out = {"horses": [{"umaban": 3}, {"umaban": 5}, {"umaban": 8}]}
        PU._M["m"] = m
        PU.add(out, [(3, fs[0]), (5, fs[1])])
        PU._M.clear()
        self.assertEqual((out["horses"][0]["push"], out["horses"][0]["push2"]), PU.score([(3, fs[0]), (5, fs[1])], m)[3])
        self.assertNotIn("push", out["horses"][2])                            # 材料の無い馬には付けない
        names = PU.candidates([{"a": 1, "a_rank": 1, "venue": 3, "course_waku_idx": 1, "style": 1, "sex": 0}] * 60 + [{"a": 2, "style": 2, "sex": 0}])
        self.assertEqual(names, ["a", "style=1", "sex=0"])                    # そろえ直した値・場・コース傾向は入れない。少ない種類(2%以下)も入れない

    def test_push_history(self):
        # モデルの買い目の、後押しの強さごとの成績: 予想に push2 が入っているレースだけ数える(買い目の馬の push2 の平均を cuts.model で分ける)
        import tempfile, keiba_push as PU
        hs = [{"umaban": u} for u in (1, 2, 3, 4, 5)]
        ph = [{"umaban": 1, "push": 0.3, "push2": 0.2}, {"umaban": 2, "push": -0.5, "push2": -0.1}, {"umaban": 3, "push": 0.0, "push2": -0.4},
              {"umaban": 4, "push": 0.0, "push2": 0.0}, {"umaban": 5, "push": 0.0, "push2": 0.0}]
        res = {"order": [1, 3, 2], "odds": {"1": 1.5, "2": 4.0, "3": 9.0, "4": 15.0, "5": 30.0}, "payout": {"3連複": {"1-2-3": 900}}}
        race = {"horses": hs, "result": res,
                "pred": {"verdict": "B", "horses": ph, "bets": [{"type": "3連複", "combos": [[1, 2, 3]], "unit": 100}]}, "settle": {"stake": 100, "ret": 900, "hit": True}}
        old = dict(race, pred=dict(race["pred"], horses=[{"umaban": h["umaban"]} for h in ph]))       # push の無い予想は数えない
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "days"))
            json.dump({"date": "20261115", "races": {"202605050811": race, "202605050812": old}}, open(os.path.join(tmp, "days", "20261115.json"), "w"))
            json.dump({"date": "20261108", "races": {"202605050811": race}}, open(os.path.join(tmp, "days", "20261108.json"), "w"))     # PUSH_FROM より前
            keep = K.OUT
            K.OUT = tmp
            PU._M["m"] = {"cuts": {"model": [-0.15, 0.0]}}
            try:
                out = K.push_history()
            finally:
                K.OUT = keep
                PU._M.clear()
        self.assertEqual(out, {"from": "20261115", "model": [[0, 0, 0], [1, 1, 900], [0, 0, 0]]})     # 1-2-3 の push2 の平均 -0.1 → ふつう

    def test_course_own(self):
        # 自前のコース傾向: コースごとの 実際の3着内 ÷ 頭数から見た見込み を、芝ダ全体の同じ値で割る(少ないうちは寄せる)
        import keiba_model as M
        def race(v, s, d, order, styles):
            hs = [{"umaban": u, "waku": u, "past": [{"pass": {"逃げ": [1], "先行": [2], "差し": [6], "追込": [10]}[styles.get(u, "先行")], "n": 12, "surface": s}] * 3}
                  for u in range(1, 9)]
            return {"center": "jra", "venue": v, "surface": s, "dist": d, "horses": hs, "result": {"order": order}}
        acc = {}
        for _ in range(40):
            M.course_add(acc, race("新潟", "芝", 1000, [8, 7, 6], {}))          # 外の馬番ばかり来るコース
            M.course_add(acc, race("東京", "芝", 1600, [1, 4, 8], {}))
        M.course_add(acc, dict(race("東京", "芝", 1600, [1, 2, 3], {}), center="nar"))     # 地方は数えない
        M.course_add(acc, race("東京", "障", 3000, [1, 2, 3], {}))                       # 障害は数えない
        jt = {"course": {"by": acc["course"]}}
        r = race("新潟", "芝", 1000, [], {})
        self.assertGreater(M.course_own(jt, r, "gate", "外"), 1.2)
        self.assertLess(M.course_own(jt, r, "gate", "内"), 0.8)
        self.assertGreater(M.course_own(jt, r, "waku", 8), M.course_own(jt, r, "waku", 1))
        self.assertEqual(M.course_own(jt, race("中山", "芝", 2000, [], {}), "gate", "外"), 1.0)   # 数えていないコースは芝全体(= 1)
        self.assertIsNone(M.course_own(jt, r, "gate", None))
        self.assertIsNone(M.course_own({}, r, "gate", "外"))
        self.assertIsNone(M.course_own(jt, race("新潟", "ダ", 1200, [], {}), "gate", "外"))      # ダートはまだ数えていない(30より少ない)
        self.assertEqual(acc["course"]["C|東京芝1600|all|all"], [120, 120.0])                 # 8頭立て: 1頭あたり見込み 3/8
        self.assertNotIn("C|東京障3000|all|all", acc["course"])
        # ふだんの脚質(同じ数なら新しい走り)・馬番の位置
        self.assertEqual(M.usual_style([{"pass": [9], "n": 10}, {"pass": [1], "n": 10}]), "追込")
        self.assertEqual(M.usual_style([{"pass": [1], "n": 10}, {"pass": [9], "n": 10}, {"pass": [9], "n": 10}]), "追込")
        self.assertIsNone(M.usual_style([{"pass": [], "n": 10}]))
        self.assertEqual([M.gate_of(u, 12) for u in (1, 4, 5, 8, 9, 12)], ["内", "内", "中", "中", "外", "外"])
        self.assertIsNone(M.gate_of(None, 12))

    def test_result_partial(self):
        # 結果が全頭そろっていない(発走 8分後の速報で上位5頭だけ)なら取り直す。そろっていれば取り直さない(2026-11-27)
        hs = [{"umaban": u} for u in range(1, 11)] + [{"umaban": 11, "scratched": True}]
        top5 = {"order": [3, 1, 4, 5, 9], "odds": {str(u): 2.0 + u for u in (3, 1, 4, 5, 9)}, "payout": {"単勝": {"3": 500}}}
        full = {"order": list(range(1, 10)), "odds": {str(u): 2.0 + u for u in range(1, 11)}, "payout": {}}
        self.assertTrue(K.result_partial({"horses": hs, "result": top5}))
        self.assertFalse(K.result_partial({"horses": hs, "result": full}))
        self.assertFalse(K.result_partial({"horses": hs, "result": dict(full, odds={str(u): 3.0 for u in range(1, 10)})}))   # 競走中止などで1頭欠け
        self.assertFalse(K.result_partial({"horses": hs}))                                    # 結果がまだ無い
        rc = {"horses": hs, "result": top5}
        self.assertTrue(K.take_result(rc, full))
        self.assertEqual(rc["result"]["payout"], {"単勝": {"3": 500}})                        # 払戻が無ければ前のを残す
        self.assertFalse(K.take_result(rc, {"order": [1], "odds": {}, "payout": {}}))

    def test_pc_notify_numbers(self):
        # PC の通知(pc/notify.js)の買い目の決め方の数字が keiba_logic と同じ(2026-11-27)
        js = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pc", "notify.js"), encoding="utf-8").read()
        m = re.search(r"const PRE = \{ pt: ([\d.]+), alpha: ([\d.]+) \};", js)
        self.assertEqual((float(m.group(1)), float(m.group(2))), (L.PRE["pt"], L.PRE["alpha"]))
        m = re.search(r"const OSHI2 = \{ x_q: \"([\d.]+)\", fav_q: \"([\d.]+)\", max_odds: ([\d.]+), fav_min_odds: ([\d.]+), margin: ([\d.]+) \};", js)
        self.assertEqual((m.group(1), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5))),
                         (L.OSHI2["x_q"], L.OSHI2["fav_q"], L.OSHI2["max_odds"], L.OSHI2["fav_min_odds"], L.OSHI2["margin"]))
        m = re.search(r"const FAVP = \{ x_q: \"([\d.]+)\", w_q: \"([\d.]+)\", max_odds: ([\d.]+) \};", js)
        self.assertEqual((m.group(1), m.group(2), float(m.group(3))), (L.FAVP["x_q"], L.FAVP["w_q"], L.FAVP["max_odds"]))

    def test_oshi2(self):
        # 後押しの買い目(2026-11-28〜): 1番人気の後押し(1着の式)が弱いレースで、2頭とも3着内の式の上5%の馬 × 2番人気(その馬が2番人気なら3番人気)
        od = {1: 2.5, 2: 4.0, 3: 6.0, 4: 12.0, 5: 25.0}
        p2 = {1: 0.5, 2: 0.3, 4: 0.2, 5: 0.4}
        pk = L.oshi2_picks({1: -0.5}, p2, od, -0.3, 0.15)
        self.assertEqual([(x["u"], x["mate"], x["fav"]) for x in pk], [(2, 3, 1), (4, 2, 1)])      # 5 は20倍超え
        self.assertEqual(L.oshi2_picks({1: 0.1}, p2, od, -0.3, 0.15), [])                          # 1番人気の後押しが弱くない
        self.assertEqual(L.oshi2_picks({1: -0.3}, p2, od, -0.3, 0.15)[0]["u"], 2)                   # ちょうど境目は弱いに入る
        self.assertEqual(L.oshi2_picks({}, p2, od, -0.3, 0.15), [])                                # 1番人気の後押しが無い
        self.assertEqual(L.oshi2_picks({1: -0.5}, {4: 0.2}, {1: 2, 4: 12}, -0.3, 0.15), [])        # 5頭いない
        self.assertEqual(L.oshi2_picks({1: -0.5}, p2, od, None, 0.15), [])
        self.assertEqual(L.oshi2_picks({1: -0.5}, p2, {**od, 1: 2.0}, -0.3, 0.15), [])       # 1番人気が2.0倍以下は買わない(2026-11-28)
        self.assertEqual(L.oshi2_picks({1: -0.5}, p2, {**od, 1: 2.1}, -0.3, 0.15), [])       # 5%の余裕(2026-12-30〜)で 2.1倍以下も
        self.assertEqual(len(L.oshi2_picks({1: -0.5}, p2, {**od, 1: 2.11}, -0.3, 0.15)), 2)
        self.assertEqual(len(L.oshi2_picks({1: -0.5}, p2, {**od, 1: 2.01}, -0.3, 0.15, margin=1)), 2)      # 前の決め方
        self.assertEqual([x["mate2"] for x in pk], [None, None])                               # 組の確率が無ければ足さない

    def test_oshi2_margin(self):
        # オッズの線に 5% の余裕: ぎりぎりの分は買わない。アプリ・PC の通知とも同じ答えになること
        p2 = {4: 0.2}; base = {1: 3.0, 2: 4.0, 3: 6.0, 4: 12.0, 5: 25.0}; A, W = {1: -0.5}, {1: -0.5, 2: -0.4}
        cs = [(A, p2, base, 1), (A, p2, {**base, 4: 19.0}, 1), (A, p2, {**base, 4: 19.1}, 0),        # x は 19.0倍以下
              (A, p2, {**base, 1: 3.9}, 0), (A, p2, {**base, 1: 4.0, 2: 4.2}, 1), (A, p2, {**base, 1: 4.0, 2: 4.1}, 0),   # 1・2番人気の差
              (W, p2, {**base, 1: 3.9}, 1), (W, {2: 0.2}, {**base, 1: 3.9}, 0),                    # 2番人気も弱ければ問わない(x が2番人気なら問う)
              (A, p2, {**base, 3: 4.1}, 0), (A, p2, {**base, 3: 4.2}, 1),                            # 相手(2番人気)と次の人気の差
              (A, {2: 0.2}, base, 1), (A, {2: 0.2}, {**base, 3: 11.9}, 0), (A, {2: 0.2}, {**base, 2: 5.9}, 1)]      # x が2番人気なら、相手は3番人気・次は4番人気
        for pw, q, od, n in cs:
            self.assertEqual(len(L.oshi2_picks(pw, q, od, -0.3, 0.15)), n, (pw, q, od))
        self.assertEqual(len(L.oshi2_picks(A, p2, {**base, 1: 3.9}, -0.3, 0.15, margin=1)), 1)
        import shutil, subprocess
        if shutil.which("node"):
            here = os.path.dirname(os.path.abspath(__file__)); html = open(os.path.join(here, "keiba", "index.html"), encoding="utf-8").read()
            fn = re.search(r"\nconst OSHI2 = .*?\n(?=//|const FAVP)", html, re.S).group(0) + re.search(r"\nfunction oshi2Picks\(.*?\n}\n", html, re.S).group(0)
            js = "const cs=" + json.dumps([c[:3] for c in cs]) + ";const N=require(" + json.dumps(os.path.join(here, "pc", "notify.js")) + ");const oshi2Mate2=()=>null;" + fn \
                + "\nconsole.log(JSON.stringify(cs.map(c=>[oshi2Picks(...c,-0.3,0.15).length,N.oshi2Picks(...c,-0.3,0.15).length])))"
            got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
            self.assertEqual(got, [[c[3]] * 2 for c in cs])

    def test_oshi2_mate2(self):
        # 足す相手(2026-12-07〜): x と組んだ「2頭とも3着内の式」の確率がいちばん高い馬(x・相手を除く)。ワイドだけ足す
        od = {1: 2.5, 2: 4.0, 3: 6.0, 4: 12.0, 5: 25.0}
        p2 = {1: 0.5, 2: 0.3, 4: 0.2, 5: 0.4}
        pp = {"1-2": 0.30, "2-3": 0.25, "2-4": 0.10, "1-4": 0.12, "3-4": 0.20, "4-5": 0.05, "4-9": 0.9}
        pk = L.oshi2_picks({1: -0.5}, p2, od, -0.3, 0.15, pp)
        # x=2(相手3): 2と組んだのは 1(0.30)・3(相手なので除く)・4(0.10) → 1。x=4(相手2): 3(0.20)・1(0.12)・5(0.05)・9(オッズの無い馬は除く) → 3
        self.assertEqual([(x["u"], x["mate"], x["mate2"]) for x in pk], [(2, 3, 1), (4, 2, 3)])
        self.assertEqual(L.oshi2_mate2({"1-2": 0.3, "2-3": 0.3}, 2, set()), 1)                 # 同じなら馬番の小さい方
        self.assertIsNone(L.oshi2_mate2({"1-2": 0.3}, 2, {1}))
        self.assertIsNone(L.oshi2_mate2(None, 2, set()))

    def test_oshi2_history(self):
        # 後押しの買い目の日ごとの成績 [日付, 頭数, 馬連の的中, 払戻, ワイドの的中, 払戻, 足したワイドの点数, 的中, 払戻, 後押しの馬の単勝の的中, 払戻]: PUSH_FROM より前は push_model.json の days2、
        # そこからは予想に入っている push・push2 と確定オッズ(pre なら発走前のオッズ)で数える
        import tempfile, keiba_push as PU
        hs = [{"umaban": u, "odds": o} for u, o in ((1, 2.5), (2, 5.0), (3, 4.0), (4, 15.0), (5, 30.0), (6, 12.0))]
        ph = [{"umaban": 1, "push": -0.5, "push2": 0.0}, {"umaban": 2, "push": 0.0, "push2": 0.3}, {"umaban": 3, "push": 0.0, "push2": 0.0},
              {"umaban": 4, "push": 0.0, "push2": 0.2}, {"umaban": 5, "push": 0.0, "push2": 0.5}, {"umaban": 6}]
        res = {"order": [2, 4, 9], "odds": {"1": 2.5, "2": 4.0, "3": 9.0, "4": 15.0, "5": 30.0, "6": 12.0},
               "payout": {"単勝": {"2": 400}, "馬連": {"2-4": 900}, "ワイド": {"2-4": 300, "3-4": 500}}}
        # 足す相手(2026-12-07〜)を決める組の確率: 土台の重みを logit(pt) だけにして、3連複の組の強さで決まるようにする
        tp = {"1-2": 0.5, "2-3": 0.4, "2-4": 0.3, "2-5": 0.1, "1-4": 0.2, "3-4": 0.25, "4-5": 0.05}
        wd = {k: [2.0, 3.0] for k in tp}
        race = {"horses": hs, "result": res, "pred": {"verdict": "見送り", "horses": ph},
                "trio_pair_final": tp, "wide_final": wd, "trio_pair": tp, "wide_odds": wd}
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "days"))
            json.dump({"date": "20261115", "races": {"202605050811": race}}, open(os.path.join(tmp, "days", "20261115.json"), "w"))
            keep = K.OUT
            K.OUT = tmp
            PU._M["m"] = {"cuts": {"win_top": {"0.2": -0.3}, "pair_top": {"0.95": 0.15}}, "pair_base": [0, 1, 0, 0, 0, 0, 0],
                          "days2": [["20261107", 3, 0, 0, 1, 400], ["20261115", 9, 9, 9, 9, 9]]}
            try:
                out, pre = K.oshi2_history(), K.oshi2_history(pre=True)
            finally:
                K.OUT = keep
                PU._M.clear()
        # 確定オッズ: 人気は 1・2・3・6・4・5。1番人気 1 の後押しが弱い。後押しの馬 2(相手は3番人気 3)・4(相手は2番人気 2)。5 は20倍超え
        # → 2-3(外れ)・2-4(馬連 900・ワイド 300)。足す相手は 2 と組んだ確率が高い 1(1-2 外れ)・4 と組んだ確率が高い 3(3-4 ワイド 500)。
        #   6 は後押しが無いので組の確率が無い
        # うしろの10個(2026-12-30〜)は、1番人気が 2.5倍(L.OSHI2_SPLIT)以下だった分。このレースは 2.5倍ちょうどなので、前の10個と同じ
        v = [2, 1, 900, 1, 300, 2, 1, 500, 1, 400]
        self.assertEqual(out, [["20261107", 3, 0, 0, 1, 400], ["20261115"] + v + v])
        # 発走前のオッズ: 2番人気は 3 → 後押しの馬 2(相手 3)・4(相手 3)→ 2-3(外れ)・3-4(ワイド 500)。
        #   足す相手は 2 には 1(外れ)、4 には 2(2-4 ワイド 300)
        v = [2, 0, 0, 1, 500, 2, 1, 300, 1, 400]
        self.assertEqual(pre, [["20261115"] + v + v])

    def test_oshi2_row(self):
        # 1頭分を日ごとの成績に足す。1番人気が 2.5倍以下ならうしろの10個にも。足す相手がいなければ 足したワイドの点数は 0
        row = ["20261115"] + [0] * 20
        L.oshi2_row(row, 900, 0, None, 0, 2.6)
        self.assertEqual(row[1:], [1, 1, 900, 0, 0, 0, 0, 0, 0, 0] + [0] * 10)
        L.oshi2_row(row, 0, 300, 500, 400, 2.5)
        self.assertEqual(row[1:], [2, 1, 900, 1, 300, 1, 1, 500, 1, 400, 1, 0, 0, 1, 300, 1, 1, 500, 1, 400])

    def test_push_days2_split(self):
        # push_model.json の日ごとの成績: 2.5倍以下の分は全体をこえない・頭数の合計は成績と同じくらい。発走前の見込みの分け方の頭数も合う
        m = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keiba", "push_model.json"), encoding="utf-8"))
        for r in m["days2"]:
            self.assertEqual(len(r), 21)
            self.assertTrue(all(0 <= b <= a for a, b in zip(r[1:11], r[11:])), r)
        pre = m["stats"]["oshi2"].get("pre")
        if pre:
            self.assertLessEqual(abs(pre["lo"][0] + pre["hi"][0] - pre["n"]), 1)
            self.assertEqual(len(pre["yr"]), len(m["stats"]["years"]))
    def test_favp_pick(self):
        # 1番人気に押があるときの1番人気の単勝(2026-12-21〜。候補): 押 = 2頭とも3着内の式が上5%(濃い 2)か、1着の式が上1割(薄い 1)
        od = {1: 3.0, 2: 2.5, 3: 6.0, 4: 12.0, 5: 25.0}
        self.assertEqual(L.favp_pick({2: 0.0}, {2: 0.2}, od, 0.14, 0.15), {"u": 2, "lv": 2, "odds": 2.5})
        self.assertEqual(L.favp_pick({2: 0.14}, {2: 0.1}, od, 0.14, 0.15)["lv"], 1)          # ちょうど境目は入る
        self.assertIsNone(L.favp_pick({2: 0.1, 1: 0.9}, {2: 0.1, 1: 0.9}, od, 0.14, 0.15))     # 押は2番人気だけ
        self.assertIsNone(L.favp_pick({}, {}, od, 0.14, 0.15))                                 # 後押しが無い
        self.assertEqual(L.favp_pick({"2": 0.2}, {}, {str(u): o for u, o in od.items()}, 0.14, 0.15)["u"], 2)   # 文字の馬番(確定オッズ)
        self.assertEqual(L.favp_pick({1: 0.2, 2: 0.2}, {}, {**od, 1: 2.5}, 0.14, 0.15)["u"], 1)   # 同じオッズなら馬番の小さい方
        self.assertIsNone(L.favp_pick({2: 0.2}, {}, {2: 2.5, 3: 4.0}, 0.14, 0.15))            # 5頭いない
        self.assertIsNone(L.favp_pick({2: 0.2}, {}, od, None, 0.15))
        # アプリの数字(index.html の FAVP)と同じ
        html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keiba", "index.html"), encoding="utf-8").read()
        m = re.search(r'const FAVP = \{x_q: "([\d.]+)", w_q: "([\d.]+)", max_odds: (\d+)\};', html)
        self.assertEqual((m.group(1), m.group(2), float(m.group(3))), (L.FAVP["x_q"], L.FAVP["w_q"], L.FAVP["max_odds"]))

    def test_favp_history(self):
        # 日ごとの成績 [日付, 点数, 的中, 払戻]: PUSH_FROM より前は push_model.json の days_fav、そこからは予想の push・push2 と確定オッズ(pre なら発走前のオッズ)
        import tempfile, keiba_push as PU
        hs = [{"umaban": u, "odds": o} for u, o in ((1, 2.5), (2, 3.0), (3, 6.0), (4, 9.0), (5, 20.0), (6, 30.0, ))]
        hs.append({"umaban": 7, "odds": 1.5, "scratched": True})
        ph = [{"umaban": 1, "push": 0.0, "push2": 0.0}, {"umaban": 2, "push": 0.2, "push2": 0.0}] + [{"umaban": u, "push": 0.0, "push2": 0.0} for u in (3, 4, 5, 6)]
        res = {"order": [2, 4, 1], "odds": {"1": 3.2, "2": 2.8, "3": 6.0, "4": 9.0, "5": 20.0, "6": 30.0}, "payout": {"単勝": {"2": 280}}}
        race = {"horses": hs, "result": res, "pred": {"verdict": "見送り", "horses": ph}}
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "days"))
            json.dump({"date": "20261115", "races": {"202605050811": race}}, open(os.path.join(tmp, "days", "20261115.json"), "w"))
            keep = K.OUT
            K.OUT = tmp
            PU._M["m"] = {"cuts": {"win_top": {"0.9": 0.14}, "pair_top": {"0.95": 0.15}},
                          "days_fav": [["20261107", 2, 1, 330], ["20261115", 9, 9, 9]]}
            try:
                out, pre = K.favp_history(), K.favp_history(pre=True)
            finally:
                K.OUT = keep
                PU._M.clear()
        # 確定オッズの1番人気は 2(薄い。1着 280円)。発走前のオッズの1番人気は 1(押なし。取消の 7 は数えない)→ 数えない
        self.assertEqual(out, [["20261107", 2, 1, 330], ["20261115", 1, 1, 280]])
        self.assertEqual(pre, [])

    def test_pair_probs(self):
        # 後押しの式の組の確率(keiba_push.pair_probs): 土台(オッズ)+ 2頭の後押し。後押しが大きいほど高い。式が無ければ {}
        import math
        import keiba_push as PU
        hs = [(1, 2.0), (2, 4.0), (3, 6.0), (4, 10.0), (5, 20.0), (6, 40.0)]
        tp = {"1-2": 0.6, "1-3": 0.5, "2-3": 0.3}
        wide = {"1-2": [1.5, 1.8], "1-3": [2.0, 2.5], "2-3": [4.0, 5.0]}
        p2 = {u: 0.0 for u in range(1, 7)}
        pb = [0.1, 1.0, 0.05, -0.5, -0.05, 0.02, 0.15]
        m = {"pair_base": pb}
        out = PU.pair_probs(hs, tp, wide, p2, m)
        self.assertEqual(set(out), {"1-2", "1-3", "2-3"})
        # 手で計算した値と同じ(土台の材料は train_push.build の BP と同じ並び)
        inv = {u: 1 / o for u, o in hs}; tot = sum(inv.values()); lq = {u: math.log(inv[u] / tot) for u in inv}
        mean = sum(lq.values()) / 6; sd = (sum((v - mean) ** 2 for v in lq.values()) / 6) ** 0.5
        zq = {u: (lq[u] - mean) / sd for u in lq}
        lg = lambda p: math.log(p / (1 - p))
        x0 = lg(0.75 * 0.6); xw = lg(min(0.775 / 1.65, 0.98))
        z = sum(w * x for w, x in zip(pb, [1, x0, x0 * x0, xw, xw * xw, zq[1] + zq[2], lq[1] + lq[2]]))
        self.assertAlmostEqual(out["1-2"], 1 / (1 + math.exp(-z)))
        up = PU.pair_probs(hs, tp, wide, {**p2, 1: 0.3}, m)
        self.assertGreater(up["1-2"], out["1-2"])
        self.assertEqual(PU.pair_probs(hs, tp, wide, {1: 0.1}, m), {})                     # 後押しの無い馬の組は出さない
        self.assertEqual(PU.pair_probs(hs, tp, wide, p2, {}), {})                          # 式(pair_base)が無い
        # 本番の式に pair_base がある(アプリの pushPairProbs が使う)
        pm = PU.load()
        if pm:
            self.assertEqual(len(pm.get("pair_base") or []), 7)
        # 発走前のオッズは発走の30分前より後に取ったものだけ
        rc = {"start": "10:05", "trio_pair_at": "2026-11-21T09:50:00+09:00"}
        self.assertTrue(K.pre_fresh("20261121", rc))
        self.assertFalse(K.pre_fresh("20261121", dict(rc, trio_pair_at="2026-11-21T09:30:00+09:00")))
        self.assertFalse(K.pre_fresh("20261121", dict(rc, trio_pair_at="2026-11-21T10:06:00+09:00")))

    def test_win_probs(self):
        # 後押しの式の1着の確率(keiba_push.win_probs。2026-11-29。アプリの期待値の表の単勝「後押し込み」)
        import math
        import keiba_push as PU
        hs = [(1, 2.0), (2, 4.0), (3, 6.0), (4, 10.0), (5, 20.0), (6, 40.0)]
        tp = {"1-2": 0.6, "1-3": 0.5, "2-3": 0.3, "4-5": 0.1}
        wide = {"1-2": [1.5, 1.8], "1-3": [2.0, 2.5], "2-3": [4.0, 5.0], "5-6": [30.0, 40.0]}
        p0 = {u: 0.0 for u in range(1, 7)}
        # 土台が log q だけ(重み1)・後押し0なら、単勝オッズの売れ方そのもの
        out = PU.win_probs(hs, tp, wide, p0, {"win_base": [1, 0, 0, 0, 0]})
        inv = {u: 1 / o for u, o in hs}; tot = sum(inv.values())
        for u in inv:
            self.assertAlmostEqual(out[u], inv[u] / tot)
        # 手で計算した値と同じ(土台の材料は train_push.build の BW と同じ並び)
        wb = [1.05, 0.01, -0.02, 0.03, 0.04]
        out = PU.win_probs(hs, tp, wide, {**p0, 3: 0.2}, {"win_base": wb})
        lq = {u: math.log(inv[u] / tot) for u in inv}
        ts = {1: 1.1, 2: 0.9, 3: 0.8, 4: 0.1, 5: 0.1}; ws = {1: 2 / 3.3 + 2 / 4.5, 2: 2 / 3.3 + 2 / 9, 3: 2 / 4.5 + 2 / 9, 5: 2 / 70, 6: 2 / 70}
        us = sorted(inv)
        zq = dict(zip(us, PU.zs([lq[u] for u in us])))
        zt = dict(zip(us, PU.zs([math.log(ts[u]) if u in ts else None for u in us])))
        zw = dict(zip(us, PU.zs([math.log(ws[u]) if u in ws else None for u in us])))
        sc = {u: sum(w * x for w, x in zip(wb, [lq[u], lq[u] ** 2, zq[u], zt[u], zw[u]])) + (0.2 if u == 3 else 0) for u in us}
        se = sum(math.exp(v) for v in sc.values())
        for u in us:
            self.assertAlmostEqual(out[u], math.exp(sc[u]) / se)
        self.assertAlmostEqual(sum(out.values()), 1.0)
        # 後押しが大きいほど高い。式・後押しが無ければ {}
        self.assertGreater(PU.win_probs(hs, tp, wide, {**p0, 3: 0.5}, {"win_base": wb})[3], out[3])
        self.assertEqual(PU.win_probs(hs, tp, wide, {}, {"win_base": wb}), {})
        self.assertEqual(PU.win_probs(hs, tp, wide, p0, {}), {})
        self.assertEqual(PU.win_probs(hs[:4], tp, wide, p0, {"win_base": wb}), {})        # 5頭いない
        self.assertEqual(PU.win_probs(hs, {}, wide, p0, {"win_base": wb}), {})            # 3連複が無い
        # 本番の式に win_base がある(アプリの pushWinProbs が使う)
        pm = PU.load()
        if pm:
            self.assertEqual(len(pm.get("win_base") or []), 5)

    def test_official_time(self):
        # netkeiba が付けた「何時何分のオッズか」を残す(2026-12-26)。取った時刻とは別
        self.assertEqual(K.official_time({"data": {"official_datetime": "2026-12-26 09:11:40", "odds": {}}}), "2026-12-26T09:11:40+09:00")
        for j in (None, {}, {"status": "limit", "data": ""}, {"data": {"official_datetime": None}}, {"data": {"official_datetime": "x"}}, []):
            self.assertIsNone(K.official_time(j))

    def test_jra_odds(self):
        # JRA公式のオッズのページ(2026-12-26〜)。見本は、ページの形だけをまねて作ったもの(数字は作りもの。pc/selftest.js と同じ)
        import keiba_jra as J
        from datetime import datetime
        now = datetime(2026, 12, 26, 10, 45, 7, tzinfo=K.JST)
        head = lambda t: '<div class="cell time"><strong>10時55分</strong></div><div class="cell time"><strong>' + t + '</strong></div>'
        row = lambda u, o: '<tr>\n<td class="waku" rowspan="1"><img alt="枠1白" /></td><td class="num">{}</td>\n<td class="odds_tan">{}</td><td class="odds_fuku"><span class="min">1.1</span></td></tr>'.format(u, o)
        win = head("10時43分現在オッズ") + "<table>" + row(1, "2.5") + row(2, "<strong>1,234.5</strong>") + row(3, "取消") + row(4, "2.5") + "</table>"
        self.assertEqual(J.parse_win(win), {1: (2.5, 1), 4: (2.5, 2), 2: (1234.5, 3)})
        c = lambda u, a, b: '<tr> <th scope="row">{}</th> <td class="odds"><span class="inner"><span class="min">{}</span><span class="cap">-</span><span class="max">{}</span></span></td></tr>'.format(u, a, b)
        wide = head("10時44分現在オッズ") + '<table class="basic narrow-xy wide"> <caption>2</caption> ' + c(4, "3.1", "3.4") + c(10, "1,020.0", "1,031.5") + c(11, "", "") + "</table>"
        self.assertEqual(J.parse_wide(wide), {"2-4": [3.1, 3.4], "2-10": [1020.0, 1031.5]})
        trio = head("最終オッズ") + '<table class="basic narrow-xy fuku3">\n<caption>1-4</caption><tr><th scope="row">10</th><td>15.2</td></tr><tr><th scope="row">11</th><td>取消</td></tr></table>'
        self.assertEqual(J.parse_trio(trio), {"1-4-10": 15.2})
        self.assertEqual([J.odds_time(x, now) for x in (win, trio, "", head("前日最終オッズ"))], ["2026-12-26T10:43:00+09:00", "2026-12-26T10:45:07+09:00", None, None])
        # 入口 → 開催日 → レース。リンクは1回だけたどる
        rid = "202609050705"
        links = "".join("doAction('/JRADB/accessO.html','pw15{}ouS309202605070520261226Z{}/A{}');".format(k, "99" if k == 7 else "", k) for k in (1, 5, 7))
        pages = {J.ENTRY: "'pw15orl00092026050720261226/84' 'pw15orl00062026050820261227/94'", "pw15orl00092026050720261226/84": links,
                 "pw151ouS309202605070520261226Z/A1": win, "pw155ouS309202605070520261226Z/A5": wide, "pw157ouS309202605070520261226Z99/A7": trio}
        seen = []
        s = J.Site(lambda c: seen.append(c) or pages.get(c, ""))
        o = s.odds(rid, "20261226", now)
        self.assertEqual((o["time"], len(o["win"]), len(o["wide"]), len(o["trio"])), ("2026-12-26T10:43:00+09:00", 3, 2, 1))
        s.odds(rid, "20261226", now)
        self.assertEqual((len(seen), seen.count(J.ENTRY)), (8, 1))
        self.assertIsNone(s.odds("202609050706", "20261226", now))          # そのレースのページが無い → netkeiba
        # 続けて取れなければ、もう見に行かない
        n = []
        def ng(c):
            n.append(c)
            raise __import__("requests").RequestException("x")
        s = J.Site(ng)
        for i in range(5):
            self.assertIsNone(s.odds("2026{:02d}050705".format(i + 1), "20261226", now))
        self.assertLessEqual(len(n), 2 * J.DOWN_AFTER)
        st = lambda h, m: datetime(2026, 12, 26, h, m, tzinfo=K.JST)
        self.assertEqual([J.near(x, now) for x in (st(10, 50), st(11, 45), st(11, 46), st(10, 45), None)], [True, True, False, False, False])

    def test_time_figures(self):
        # 過去のタイムの数値(keiba_time.py。2026-12-27〜): 馬場差・コース・斤量のちがう走りを、同じ物差しに直せるか(作りものの走りで)
        import random
        import keiba_time as T
        from datetime import date, timedelta
        rnd, rs, runs = random.Random(1), T.Runs(), {}
        power = {h: rnd.gauss(0, .5) for h in range(120)}                    # 馬の力(1kmあたり秒。+速い)
        course = {("東京", "芝", 1600): 58.5, ("中山", "芝", 2000): 60.5, ("中山", "ダ", 1800): 63.0}
        for k in range(150):
            d = date(2026, 1, 1) + timedelta(days=2 * k); v, s, m = list(course)[k % 3]; go = rnd.choice((-1.0, 0.0, 1.5))
            for rc in range(2):
                for u, h in enumerate(rnd.sample(range(120), 12), 1):
                    kin = rnd.choice((53.0, 55.0, 58.0)); t = (course[(v, s, m)] + go + T.KIN * (kin - 55) - power[h] + rnd.gauss(0, .1)) * m / 1000
                    runs.setdefault(h, []).insert(0, {"date": d.isoformat(), "venue": v, "surface": s, "dist": m, "baba": "良", "time": round(t, 1), "last3f": 35.0, "kinryo": kin,
                                                      "margin": 0.5, "rank": u, "n": 12, "umaban": u, "pass": [u], "cls": 2, "race_name": "1勝クラス{}".format(rc)})
        for h, xs in runs.items():
            for i in range(len(xs)):
                rs.add("20261224", xs[i:i + 5])
        horses = [{"umaban": h + 1, "kinryo": 55.0, "past": xs[:5]} for h, xs in runs.items() if len(xs) >= 5]
        races = {"x": {"center": "jra", "venue": "東京", "surface": "芝", "dist": 1600, "horses": horses}, "n": {"center": "nar", "venue": "高知", "surface": "ダ", "dist": 1400, "horses": horses}}
        t = T.day_table(rs, "20261225", races)
        self.assertEqual(list(t), ["x"])
        xs = [(x["t"], power[int(u) - 1]) for u, x in t["x"]["h"].items() if x["t"] is not None]
        ax, ay = sum(a for a, _ in xs) / len(xs), sum(b for _, b in xs) / len(xs)
        r = sum((a - ax) * (b - ay) for a, b in xs) / (sum((a - ax) ** 2 for a, _ in xs) * sum((b - ay) ** 2 for _, b in xs)) ** .5
        self.assertGreater(r, .95)                                           # 数値の並びが、本当の力の並びとほぼ同じ
        self.assertAlmostEqual(ax, 100, delta=3)                             # 1勝クラスの平均が 100
        self.assertAlmostEqual(t["x"]["a"] - 10.0, 58.5 + .17, delta=.6)     # 100 の馬の直したタイムが、東京芝1600 のふつう(1kmあたり)
        self.assertTrue(all(q[0] < "261225" and len(q) == 14 for x in t["x"]["h"].values() for q in x["r"]))
        # その日より後の走りは使わない
        early = T.figures(rs, "20260601")
        self.assertIsNone(early)                                             # seen(載った日)が後なので、まだ1つも無い
        self.assertEqual([T.total([100.0]), T.total([100.0, 50.0]), T.total([90.0, 100.0])], [100.0, (5 * 100 + 4 * 90) / 9, (5 * 90 + 4 * 100) / 9])
        # 斤量が重い馬は、そのぶん引く
        a = T.day_table(rs, "20261225", {"x": dict(races["x"], horses=[dict(h, kinryo=60.0) for h in horses])})
        u = next(u for u, x in t["x"]["h"].items() if x["t"] is not None)
        self.assertAlmostEqual(t["x"]["h"][u]["t"] - a["x"]["h"][u]["t"], 1.0, delta=.11)

    def test_time_load_jra_only(self):
        # 地方は含めない: 地方の出馬表の分も、中央の馬が地方で走った分も(2026-12-27)
        import gzip
        import tempfile
        import keiba_time as T
        run = lambda v, u: {"date": "2026-01-10", "venue": v, "surface": "ダ", "dist": 1400, "time": 86.0, "umaban": u, "n": 12, "race_name": "x", "cls": 2}
        with tempfile.TemporaryDirectory() as t:
            os.makedirs(t + "/past")
            with gzip.open(t + "/past/20260201.json.gz", "wt", encoding="utf-8") as g:
                json.dump({"202605010101": {"1": [run("東京", 1), run("高知", 2)]}, "202654020101": {"1": [run("高知", 3)]}}, g)
            self.assertEqual([r[1] for r in T.load(t, "20260301").rows], ["東京"])

    def test_use_jra(self):
        # JRA公式から取るレース(2026-12-26〜): 60分以内は全部。それより先は、その日の、買い目か候補があるか、もう JRA公式から取ったレースだけ
        import keiba_push as PU
        from datetime import datetime
        at = lambda h, m, dd=26: datetime(2026, 12, dd, h, m, tzinfo=K.JST)
        now, cuts = at(10, 0), PU.load()["cuts"]
        no = {"center": "jra", "horses": [{"umaban": u, "odds": 2.0 + u} for u in range(1, 9)],
              "pred": {"verdict": "見送り", "horses": [{"umaban": u, "push": 0.0, "push2": -9.0, "nr": 0.0} for u in range(1, 9)]}}
        no["pred"]["horses"][0]["push"] = (cuts["win_top"][L.OSHI2["fav_q"]] + cuts["win_top"][L.FAVP["w_q"]]) / 2
        self.assertFalse(K.has_picks(no))
        buy = dict(no, pred=dict(no["pred"], verdict="A"))
        fav = dict(no, pred=dict(no["pred"], horses=[dict(h, push2=cuts["pair_top"][L.FAVP["x_q"]]) if h["umaban"] == 1 else h for h in no["pred"]["horses"]]))
        self.assertTrue(K.has_picks(buy) and K.has_picks(fav))
        self.assertFalse(K.has_picks({}))
        go = lambda rc, st: K.use_jra(rc, st, now)
        self.assertEqual([go(no, at(10, 50)), go(no, at(13, 0)), go(buy, at(13, 0)), go(fav, at(13, 0)), go(dict(no, odds_by="JRA"), at(13, 0))], [True, False, True, True, True])
        self.assertEqual([go(buy, at(13, 0, 27)), go(buy, at(9, 50)), go(buy, None), go(dict(buy, center="nar"), at(13, 0))], [False] * 4)

    def test_jra_reader_same(self):
        # JRA公式のページの読み取りは、PC とアプリで同じ文字(片方だけ直さない)
        rx = re.compile(r"// ---- JRA公式のページの読み取り\(.*?// ---- JRA公式のページの読み取り ここまで ----", re.S)
        a, b = (rx.search(open(os.path.join(os.path.dirname(os.path.abspath(K.__file__)), f), encoding="utf-8").read())[0] for f in ("pc/odds.js", "keiba/index.html"))
        self.assertEqual(a, b)
        self.assertGreater(len(a), 2000)

    def test_apply_pc_odds_time(self):
        # 何時のオッズかが両方分かれば、それで比べる(取った時刻が新しくても、中身が古ければ入れない)
        s = lambda off: {"date": "20261226", "races": {"202605010101": {"at": "2026-12-26T10:03:00+09:00", "off": off, "by": "JRA", "odds": {"1": [2.5, 1]}, "wide": {"1-2": [2.0, 2.4]}, "tp": {"1-2": 0.3}}}}
        mk = lambda: {"races": {"202605010101": {"start": "10:05", "horses": [{"umaban": 1, "odds": 3.0, "ninki": 2}], "trio_pair_at": "2026-12-26T10:00:00+09:00", "odds_time": "2026-12-26T09:59:00+09:00", "odds_by": "JRA"}}}
        self.assertEqual(K.apply_pc_odds("20261226", mk(), s("2026-12-26T09:40:00+09:00")), 0)
        d = mk()
        self.assertEqual(K.apply_pc_odds("20261226", d, s("2026-12-26T10:02:00+09:00")), 1)
        self.assertEqual((d["races"]["202605010101"]["odds_time"], d["races"]["202605010101"]["odds_by"]), ("2026-12-26T10:02:00+09:00", "JRA"))

    def test_apply_pc_odds(self):
        # PC が取った発走前のオッズは、手元の分より新しく、発走より前に取ったものだけ入れる
        day = {"races": {
            "202605010101": {"start": "10:05", "horses": [{"umaban": 1, "odds": 3.0, "ninki": 2}, {"umaban": 2, "odds": 2.0, "ninki": 1}],
                             "trio_pair_at": "2026-11-14T09:40:00+09:00", "trio_pair": {"1-2": 0.1}, "wide_odds": {"1-2": [9, 9]}},
            "202605010102": {"start": "10:35", "horses": [{"umaban": 1}], "trio_pair_at": "2026-11-14T10:20:00+09:00", "trio_pair": {"1-2": 0.5}},
            "202605010103": {"start": "11:05", "horses": [{"umaban": 1}]}}}
        s = lambda at: {"at": at, "odds": {"1": [2.5, 1], "2": [4.1, 2]}, "wide": {"1-2": [2.0, 2.4]}, "tp": {"1-2": 0.3}, "trio": {"1-2-3": 5.0}}
        snap = {"date": "20261114", "races": {"202605010101": s("2026-11-14T10:03:00+09:00"),      # 新しい → 入れる
                                              "202605010102": s("2026-11-14T10:10:00+09:00"),      # 手元の方が新しい → そのまま
                                              "202605010103": s("2026-11-14T11:06:00+09:00"),      # 発走のあと → 入れない
                                              "209999999999": s("2026-11-14T10:00:00+09:00")}}     # その日に無いレース
        self.assertEqual(K.apply_pc_odds("20261114", day, snap), 1)
        r = day["races"]["202605010101"]
        self.assertEqual((r["trio_pair"], r["wide_odds"], r["trio_pair_at"], r["odds_src"], r["trio_odds"]),
                         ({"1-2": 0.3}, {"1-2": [2.0, 2.4]}, "2026-11-14T10:03:00+09:00", "PC", {"1-2-3": 5.0}))
        self.assertEqual([(h["odds"], h["ninki"]) for h in r["horses"]], [(2.5, 1), (4.1, 2)])
        self.assertEqual(day["races"]["202605010102"]["trio_pair"], {"1-2": 0.5})
        self.assertNotIn("trio_pair", day["races"]["202605010103"])
        self.assertEqual(K.apply_pc_odds("20261114", day, None), 0)

    def test_trio_pair_sums(self):
        # 2頭を含む3連複の組の 1/オッズ の合計。小さい組は保存しない
        to = {"1-2-3": 5.0, "1-2-4": 10.0, "1-3-4": 20.0, "2-3-4": 40.0, "1-2-10": 1000.0}
        self.assertEqual(K.trio_pair_sums(to), {"1-2": 0.301, "1-3": 0.25, "2-3": 0.225, "1-4": 0.15, "2-4": 0.125, "3-4": 0.075})
        self.assertEqual(K.trio_pair_sums({}), {})

    def test_wide_odds(self):
        # API(type=5)の形(取得の診断で見たもの)。キーは馬番2桁ずつ、値は [下限, 上限, 人気]
        j = {"status": "middle", "data": {"odds": {"5": {"0102": ["133.5", "134.8", "67"], "0310": ["2.1", "2.4", "1"],
                                                         "0405": ["---.-", "---.-", "**"]}}}}
        self.assertEqual(K.parse_wide_odds(j), {"1-2": [133.5, 134.8], "3-10": [2.1, 2.4]})
        self.assertEqual(K.parse_wide_odds(None), {})
        self.assertEqual(K.parse_wide_odds({"data": {"odds": []}}), {})

    def test_header_baba(self):
        """出馬表の見出しの馬場(2026-12-20。「馬場:」の無い今の形と、前の形)"""
        from bs4 import BeautifulSoup
        def hd(d1):
            html = '<div class="RaceName">2歳未勝利</div><div class="RaceData01">' + d1 + '</div><div class="RaceData02">2回 中山 1日目</div>'
            r = K.parse_header(BeautifulSoup(html, "html.parser"), "202606050601")
            return r["baba"], r["baba_yoho"], r["surface"], r["dist"]
        self.assertEqual(hd("09:50発走 / ダ1200m 右 / 重 / 直線:中向風"), ("重", False, "ダ", 1200))
        self.assertEqual(hd("16:25発走 / 芝1400m 右 A / 予報 稍 / 直線:弱横風"), ("稍", True, "芝", 1400))
        self.assertEqual(hd("15:30発走 / 芝2000m (右 A) / 不良"), ("不", False, "芝", 2000))
        self.assertEqual(hd("10:05発走 / ダ1800m (右) / 天候:晴 / 馬場:稍重"), ("稍", False, "ダ", 1800))
        self.assertEqual(hd("10:05発走 / ダ1800m 右 / 直線:中向風"), (None, False, "ダ", 1800))

    def test_past_skips_training_rows(self):
        oikiri = PAST_HTML.replace("</table>", """<tr class="OikiriDataHead3 HorseList">
<td class="Waku2">2</td><td class="Umaban">3</td><td class="Horse_Info">前走</td></tr></table>""")
        self.assertEqual(len(K.parse_past(oikiri)[3]), 1)

    def test_past(self):
        p = K.parse_past(PAST_HTML)
        self.assertIn(3, p)
        r = p[3][0]
        self.assertEqual((r["date"], r["venue"], r["rank"]), ("2026-09-20", "中山", 1))
        self.assertEqual((r["surface"], r["dist"], r["baba"], r["time"]), ("芝", 2200, "良", 131.8))
        r2 = K.parse_past(PAST_HTML.replace("芝2200 2:11.8 良", "芝1000 57.9 稍"))[3][0]
        self.assertEqual((r2["dist"], r2["time"], r2["baba"]), (1000, 57.9, "稍"))
        self.assertEqual((r["n"], r["umaban"], r["ninki"], r["kinryo"]), (15, 7, 2, 57.0))
        self.assertEqual(r["pass"], [3, 3, 2, 2])
        self.assertEqual(r["margin"], -0.2)
        self.assertEqual(r["cls"], 7)

    def test_result(self):
        r = K.parse_result(RESULT_HTML)
        self.assertEqual(r["order"], [3, 1, 9])
        self.assertEqual(r["payout"]["馬連"], {"1-3": 1230})
        self.assertEqual(r["payout"]["ワイド"], {"1-3": 400, "3-9": 900, "1-9": 700})
        self.assertEqual(r["payout"]["3連単"], {"3-1-9": 12340})
        self.assertEqual(r["payout"]["馬単"], {"3-1": 2560})                 # 馬単は着順どおり
        self.assertEqual(r["payout"]["複勝"], {"3": 170, "1": 120, "9": 310})   # 自分で買った券種の収支に使う
        self.assertEqual(r["payout"]["枠連"], {"1-2": 560})
        # ほかの買い方(参考): ◎3 ○1 なら馬連・馬単は的中、単勝は払戻表に無いので None
        self.assertEqual(K.alt_bets({"honmei": 3, "taikou": 1}, r), {"ワイド": 400, "馬連": 1230, "馬単": 2560, "単勝": None})
        self.assertEqual(K.alt_bets({"honmei": 1, "taikou": 3}, r)["馬単"], 0)  # 逆の順は外れ
        # 3連複◎○▲(▲=相手の1頭目)。払戻表に3連複が無ければ None
        self.assertIsNone(K.alt_bets({"honmei": 3, "taikou": 1, "aite": [9, 2]}, r)["3連複"])
        pay = {"payout": {"3連複": {"1-3-9": 2000}}}
        self.assertEqual(K.alt_bets({"honmei": 3, "taikou": 1, "aite": [9, 2]}, pay)["3連複"], 2000)
        self.assertEqual(K.alt_bets({"honmei": 3, "taikou": 1, "aite": [2, 9]}, pay)["3連複"], 0)
        self.assertEqual((r["ninki"]["3"], r["odds"]["3"]), (8, 15.8))

    def test_center(self):
        self.assertEqual(K.center_of("202605040811"), "jra")
        self.assertEqual(K.venue_of("202644101801"), "大井")


class Centers(unittest.TestCase):
    """2026-10-21 から中央だけ。一覧が取れない(メンテナンス)と開催が無い日を分ける"""

    def ids(self, pages):
        get, K.get = K.get, lambda url, params=None, as_json=False: pages.get(url.split("/")[2])
        try:
            return K.race_ids("20261025")
        finally:
            K.get = get

    def test_target_venues(self):
        # 高知のアプリ: 地方のうち KEIBA_NAR_VENUES の場だけ(高知 54 / 佐賀 55)
        old = (K.CENTERS, K.NAR_VENUES)
        try:
            K.CENTERS, K.NAR_VENUES = ("nar",), ("高知",)
            self.assertEqual([K.target(x) for x in ("202654110812", "202655110812", "202605040101")], [True, False, False])
            K.NAR_VENUES = ()
            self.assertTrue(K.target("202655110812"))
        finally:
            K.CENTERS, K.NAR_VENUES = old

    def test_jra_only(self):
        self.assertEqual(K.CENTERS, ("jra",))
        page = 'race_id=202605040811 race_id=202644102501 kaisai_id=2026441025'
        self.assertEqual(self.ids({"race.netkeiba.com": page, "nar.netkeiba.com": page}), ["202605040811"])

    def test_list_failure_is_not_empty_day(self):
        self.assertIsNone(self.ids({}))                                  # 503 などで取れない
        self.assertEqual(self.ids({"race.netkeiba.com": "<html></html>"}), [])   # 開催が無い日


class Weather(unittest.TestCase):
    """気象の材料(既定では使わないが、作り方は確かめておく)"""

    def test_feats(self):
        import datetime
        import keiba_weather as KW
        row = [[10 + i, 60, 1.0 if i < 2 else 0.0, 61 if i < 2 else 0] for i in range(10)]   # 8〜17時
        wx = {"hours": list(range(8, 18)), "data": {"東京": {"20261018": row, "20260801": [[30, 70, 0, 0]] * 10,
                                                          "20260105": [[5, 40, 0, 0]] * 10}}}
        self.assertEqual(KW.at(wx, "東京", "2026-10-18", "15:40"), (18, 60, 0, 2.0))   # 16時の値、朝からの雨 2mm
        self.assertEqual(KW.code_kind(61), 2)
        past = [{"venue": "東京", "date": "2026-08-01", "rank": 1, "n": 10},
                {"venue": "東京", "date": "2026-01-05", "rank": 10, "n": 10},
                {"venue": "大井", "date": "2026-01-06", "rank": 1, "n": 10}]       # 中央の外は数えない
        f = {}
        KW.feats(f, past, {"venue": "東京", "start": "15:40"}, datetime.date(2026, 10, 18), wx)
        self.assertEqual((f["wx_temp"], f["wx_n"]), (18, 2))
        self.assertAlmostEqual(f["wx_hot_rr"], 0.45)       # 暑い日は着順の比が平均より 0.45 良い
        self.assertAlmostEqual(f["wx_cold_rr"], -0.45)


class Speed(unittest.TestCase):
    def test_track_variant(self):
        """同じコースで、速い日に走った馬は馬場差の分だけ割り引かれる"""
        import keiba_speed as SP
        recs = []
        for day, shift in (("2026-05-01", 0.0), ("2026-05-02", -1.0)):     # 2日目は1kmあたり1秒速い馬場
            for i in range(30):
                recs.append({"date": day, "venue": "東京", "surface": "芝", "dist": 1600, "cls": 3,
                             "center": "jra", "margin": 0.5, "time": round(1.6 * (60 + shift) + (i % 5) * 0.1, 1),
                             "last3f": 34.0})
        tb = SP.fit(recs)
        slow = SP.figure({"date": "2026-05-01", "venue": "東京", "surface": "芝", "dist": 1600, "time": 96.0}, tb)
        fast = SP.figure({"date": "2026-05-02", "venue": "東京", "surface": "芝", "dist": 1600, "time": 94.4}, tb)
        self.assertAlmostEqual(slow, fast, delta=1.5)    # 1.6秒速いが、馬場差を引けばほぼ同じ指数
        # 表に無い日は、集めた走りから馬場差を足せる
        new = [dict(r, date="2026-05-03") for r in recs[30:]]
        SP.extend(tb, new)
        self.assertLess(tb["t"]["V"]["20260503|東京|芝"], -0.3)   # 基準は2日の真ん中なので約 -0.5


class Waku(unittest.TestCase):
    """枠の傾向(アプリの目安)。オッズの見込みとの差なので、オッズが同じ馬どうしなら内が来れば −、外が来れば +"""
    def rc(self, order, **k):
        return dict({"center": "jra", "venue": "中山", "surface": "芝", "result": {"order": order, "odds": {str(u): 10.0 for u in range(1, 11)}}}, **k)

    def test_race_value(self):
        self.assertAlmostEqual(WK.race_value(self.rc([1, 2, 3])), -1.05)       # 見込みは10頭とも 0.3
        self.assertAlmostEqual(WK.race_value(self.rc([10, 9, 8])), 1.05)
        self.assertIsNone(WK.race_value(self.rc([1, 2]))); self.assertIsNone(WK.race_value({"result": None}))

    def test_day_values(self):
        out = WK.day_values({"a": self.rc([1, 2, 3]), "b": self.rc([1, 3, 2]), "c": self.rc([1, 2, 3], center="nar"), "d": self.rc([10, 9, 8], surface="ダ"), "e": self.rc([], surface="ダ")})
        self.assertEqual({k: v[1] for k, v in out.items()}, {"中山芝": 2, "中山ダ": 1}); self.assertLess(out["中山芝"][0], -1.0); self.assertGreater(out["中山ダ"][0], 0.5)


class Concurrency(unittest.TestCase):
    def test_model_load_in_threads(self):
        """並列の予想で、モデルを読み終わる前の呼び出しが「モデルなし」にならない"""
        import keiba_model as KM
        if not os.path.exists(KM.MODEL_FILE):
            self.skipTest("モデルが無い")
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest("lightgbm が無い")
        saved = dict(KM._MODEL)
        KM._MODEL.update({"booster": None, "meta": None, "tried": False})
        try:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(8) as ex:
                got = list(ex.map(lambda _: KM.load()[0] is not None, range(16)))
            self.assertTrue(all(got))
        finally:
            KM._MODEL.update(saved)


class ModelFiles(unittest.TestCase):
    def test_model_files(self):
        """種を変えた何本かのモデル(meta["models"])を全部読む。古い形は keiba_model.txt の1本"""
        import keiba_model as KM
        self.assertEqual(KM.model_files({}), [KM.MODEL_FILE])
        fs = KM.model_files({"models": ["keiba_model.txt", "keiba_model_s2.txt"]})
        self.assertEqual([os.path.basename(f) for f in fs], ["keiba_model.txt", "keiba_model_s2.txt"])
        self.assertEqual(os.path.dirname(fs[1]), KM.HERE)
        fs = KM.model_files({"models": ["keiba_model.txt"], "topk": {"models": ["keiba_model_k1.txt", "keiba_model_k2.txt"]}})
        self.assertEqual([os.path.basename(f) for f in fs], ["keiba_model.txt", "keiba_model_k1.txt", "keiba_model_k2.txt"])

    def test_topk_probs(self):
        """1〜8着以内の確率で補正した3着内率: レースの合計が3・強い順は変わらない・どの率が高くても上がる・頭数が3以下なら全部 0.99"""
        import keiba_model as KM
        self.assertEqual(len(KM.TOPK_W), len(KM.TOPK) + 1)
        p = [.6, .45, .4, .3, .25, .2, .15, .1, .3, .25]
        a = KM.topk_probs([p] * 8)
        self.assertAlmostEqual(sum(a), 3, places=6)
        self.assertEqual(sorted(range(10), key=lambda i: -a[i]), sorted(range(10), key=lambda i: -p[i]))
        for j in range(8):                  # 5頭目の k着以内率だけを上げると、その馬の3着内率が上がり、ほかの馬は下がる
            q = [list(p) for _ in range(8)]
            q[j][4] = .5
            b = KM.topk_probs(q)
            self.assertGreater(b[4], a[4])
            self.assertLess(b[0], a[0])
            self.assertAlmostEqual(sum(b), 3, places=6)
        self.assertEqual(KM.topk_probs([[.9, .8, .7]] * 8), [.99] * 3)

    def test_topk_live(self):
        """当日の予想(probs)と過去の日の作り直し(train_model.wf_month)が同じ式を使う。topk が無いモデル(高知)は今までどおりの平均"""
        import keiba_model as KM
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy が無い")
        sys.path.insert(0, os.path.join(KM.HERE, "tools"))
        import train_model as T

        class B:
            def __init__(self, p):
                self.p = p

            def predict(self, X):
                return self.p[:len(X)]
        ps = [[.5, .4, .3, .35, .2, .6], [.6, .3, .3, .35, .3, .5]] + [[.1 * k + .02 * i for i in range(6)] for k in range(1, 8)]
        meta = {"features": ["a"], "l3f_norm": {}, "topk": {"k": list(KM.TOPK), "models": ["x"] * 7, "w": list(KM.TOPK_W)}}
        saved, rr = dict(KM._MODEL), KM.race_rows
        KM.race_rows = lambda *a, **k: [(u, {"a": 1}) for u in range(1, 7)]
        try:
            KM._MODEL.update({"booster": [B(p) for p in ps], "meta": meta, "tried": True})
            got = KM.probs({}, None, {})
            m = [(x + y) / 2 for x, y in zip(ps[0], ps[1])]
            self.assertAlmostEqual(sum(got.values()), 3, places=6)
            wf = T.wf_month([{"rid": "r", "u": u} for u in range(1, 7)], m, ps[2:])["r"]
            self.assertEqual({int(u): v for u, v in wf.items()}, {u: round(v, 4) for u, v in got.items()})
            KM._MODEL.update({"booster": [B(p) for p in ps[:2]], "meta": {"features": ["a"], "l3f_norm": {}}})
            old = KM.probs({}, None, {})
            for u, v in zip(range(1, 7), m):
                self.assertAlmostEqual(old[u], v * 3 / sum(m))
        finally:
            KM._MODEL.update(saved)
            KM.race_rows = rr


class CourseNar(unittest.TestCase):
    def test_nar_course(self):
        """地方のコース傾向(うまめし.com の記事から)を読める。距離が無ければ場全体"""
        c = L.course_of({"center": "nar", "venue": "園田", "surface": "ダ", "dist": 1400})
        if not c:
            self.skipTest("keiba_course_nar.json が無い")
        self.assertTrue(c["exact"])
        self.assertGreater(c["waku_idx"][8], c["waku_idx"][1])          # 園田1400は外枠有利
        v = L.course_of({"center": "nar", "venue": "園田", "surface": "ダ", "dist": 9999})
        self.assertFalse(v["exact"])
        self.assertIn("場全体", v["name"])
        self.assertTrue(v["waku_idx"])                                   # 場全体の枠も使う


class ArmLive(unittest.TestCase):
    """開催日の更新を、次にいつ起動するか(tools/arm_live.py)"""

    def setUp(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        import arm_live as A
        self.A = A

    def at(self, s):
        from datetime import datetime
        return datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=self.A.JST)

    def test_decide(self):
        d = self.A.decide
        days = [("20261121", "16:25"), ("20261122", "16:20"), ("20261123", "15:30"), ("20261128", "16:25")]
        self.assertEqual(d(self.at("202611220800"), days), "wait 202611220831")     # 朝: 8:31 まで待つ
        self.assertEqual(d(self.at("202611220816"), days), "now")                   # 15分前から すぐ
        self.assertEqual(d(self.at("202611221300"), days), "now")                   # 開催中
        self.assertEqual(d(self.at("202611221700"), days), "now")                   # 最後の発走 +40分まで
        self.assertEqual(d(self.at("202611221701"), days), "wait 202611230831")     # 終わったら 明日の 8:31
        self.assertEqual(d(self.at("202611231615"), days), "none")                  # 次の開催(土曜)は20時間より先
        self.assertEqual(d(self.at("202611272040"), days), "wait 202611280831")     # 金曜の夜に 土曜の分を予約
        self.assertEqual(d(self.at("202611290900"), days), "none")                  # 開催が無い

    def test_guard(self):
        g, now = self.A.guard, self.at("202611221000")
        t = now.timestamp()
        self.assertEqual(g("now", now, t - 5 * 60), "wait 202611221030")           # すぐ終わった回は 30分後に
        self.assertEqual(g("now", now, t - 3 * 3600), "now")
        self.assertEqual(g("now", now, 0), "now")                                   # 「競馬の予想」からは そのまま
        self.assertEqual(g("wait 202611230831", now, t - 60), "wait 202611230831")

    def test_race_days(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "days"))
            races = {"a": {"center": "jra", "venue": "東京", "start": "15:30"}, "b": {"center": "jra", "venue": "東京", "start": "16:10"},
                     "c": {"center": "nar", "venue": "高知", "start": "20:30"}}
            for name, rs in (("20261121", races), ("20261122", races), ("20261124", {"c": races["c"]}), ("20261125", {})):
                json.dump({"races": rs}, open(os.path.join(td, "days", name + ".json"), "w"))
            self.assertEqual(self.A.race_days(td, "20261122"), [("20261122", "16:10")])     # 中央だけ・今日から


PED_HTML = """<table class="Shutuba_Past5_Table"><tr class="HorseList">
<td class="Waku1 Txt_C">1</td><td class="Waku Txt_C">1</td><td class="CheckMark">x</td>
<td class="Horse_Info" data-sort-value="99999999" id="Horse_Info_Data"> <div class="fc"> <div class="Horse01 fc">ロードカナロア</div>
 <div class="Horse02"> <a href="https://db.netkeiba.com/horse/2021100130" target="_blank"> ロードフォアエース</a> </div>
 <div class="Horse03">イトワズマジック</div> <div class="Horse04">(War Front)</div>
 <div class="Horse05"><a href="https://db.netkeiba.com/trainer/result/recent/01061/">美浦・x</a></div></div></td>
<td class="Rest">休養</td></tr>
<tr class="HorseList OikiriDataHead1"><td class="Waku Txt_C">1</td><td>追い切り</td></tr>
<tr class="HorseList"><td class="Waku2 Txt_C">2</td><td class="Waku Txt_C">2</td><td>x</td>
<td class="Horse_Info"><div class="Horse01 fc">プリサイスエンド</div><div class="Horse02"><a href="/horse/2019102173">サノプリ</a></div>
<div class="Horse03">アニマートホウヨウ</div><div class="Horse04">(フサイチコンコルド)</div></td></tr></table>"""


class Ped(unittest.TestCase):
    """馬柱の馬の欄から血統(父・母・母父)を読む(2026-12-06)"""

    def test_parse(self):
        p = K.parse_ped(PED_HTML)
        self.assertEqual(p, {1: ["ロードカナロア", "イトワズマジック", "War Front"],
                             2: ["プリサイスエンド", "アニマートホウヨウ", "フサイチコンコルド"]})
        self.assertEqual(K.parse_ped(PAST_HTML), {})                 # 馬の欄が無い形(前の読み方のテスト)では空

    def test_put(self):
        from datetime import datetime
        rc = {"horses": [{"umaban": 1}, {"umaban": 2}, {"umaban": 3}]}
        K.put_ped(rc, K.parse_ped(PED_HTML), datetime(2026, 12, 6, 9, 0, tzinfo=K.JST))
        self.assertEqual(rc["horses"][0]["ped"][2], "War Front")
        self.assertNotIn("ped", rc["horses"][2])
        self.assertTrue(rc["ped_at"].startswith("2026-12-06T09:00"))
        # 過去走の読み方は変わらない(馬の欄があっても)
        self.assertEqual(set(K.parse_past(PED_HTML)), {1, 2})


RESULT_WT = """<table class="RaceTable01 RaceCommon_Table ResultRefund"><tr><th>着<br>順</th><th>枠</th><th>馬<br>番</th><th>馬名</th>
<th>タイム</th><th>馬体重<br>(増減)</th></tr>
<tr class="HorseList"><td>1</td><td>4</td><td>5</td><td>A</td><td>1:35.2</td><td class="Weight">486<small>(+4)</small></td></tr>
<tr class="HorseList"><td>2</td><td>1</td><td>1</td><td>B</td><td>1:35.3</td><td class="Weight">452(-10)</td></tr>
<tr class="HorseList"><td>3</td><td>6</td><td>8</td><td>C</td><td>1:35.5</td><td class="Weight">計不</td></tr></table>"""


class Nerai(unittest.TestCase):
    """狙い目(後押しとは別の式。2026-12-22)"""
    race = {"venue": "中山", "surface": "芝", "dist": 1600, "baba": "重", "cls": "未勝利", "horses": [
        {"umaban": 1, "waku": 1, "jockey": "A", "trainer": "美浦 X", "sex_age": "牡3", "ped": ["父1", "母1", "母父1"],
         "past": [{"venue": "中山", "surface": "芝", "dist": 1600, "rank": 2, "n": 10, "pass": [3, 8, 5]}, {"venue": "中山", "surface": "障", "dist": 1600, "rank": 1}]},
        {"umaban": 2, "waku": 3, "jockey": "B", "trainer": "美浦 X", "sex_age": "牝3",
         "past": [{"venue": "中山", "surface": "芝", "dist": 1600, "rank": 9, "n": 10, "pass": [5]}]},
        {"umaban": 3, "waku": 8, "jockey": "C", "trainer": "栗東 Y", "sex_age": "セ5", "ped": ["父2", None, "母父1"]}]}

    def test_feats_keys(self):
        import keiba_nerai as N
        hs = self.race["horses"]
        self.assertEqual(N.past_feats(hs[0], self.race), {"course_top3": 1, "course_miss": 0, "drop_last": 0.5})
        self.assertEqual(N.past_feats(hs[1], self.race), {"course_top3": 0, "course_miss": 1, "drop_last": None})
        self.assertEqual(N.past_feats(hs[2], self.race), {"course_top3": 0, "course_miss": 0, "drop_last": None})
        k = N.keys(self.race, hs[0], 70, 3)
        self.assertEqual(set(k), set(N.ENTS))
        self.assertEqual([k[e] for e in ("騎手", "父x芝ダ", "父x距離", "父x道悪", "厩舎x休み明け", "コースx枠", "条件x性", "場x芝ダx馬番")],
                         ["A", "父1|芝", "父1|1", "父1|w", "美浦 X|1", "中山|芝|1600|0", "芝|1|牡|未勝利", "中山|芝|1|0"])
        k = N.keys(self.race, hs[1], None, 3)                            # 血統が無い・初めて走る
        self.assertEqual([k["父"], k["母父"], k["父x芝ダ"], k["厩舎x休み明け"]], [None, None, None, "美浦 X|n"])

    def test_score_level(self):
        import keiba_nerai as N
        m = {"features": ["a", "course_top3"], "win": [1.0, 0.0], "ent_w": {"騎手": [0.5, 0.0], "父": [0.0, 1.0]},
             "ents": {"騎手": {"A": [0.1, 0], "B": [-0.1, 0]}, "父": {"父1": [0, 0.2]}}}
        rows = [(1, {"a": 1.0}), (2, {"a": 1.0}), (3, {"a": 1.0})]        # a はみんな同じ -> 0
        z = (1.5 ** .5)                                                   # -0.1・0(表に無い)・0.1 をそろえた値
        self.assertEqual(N.score(self.race, rows, m), {1: round(0.5 * z + 1, 4), 2: round(-0.5 * z, 4), 3: -1.0})
        self.assertEqual(N.score(self.race, [(9, {})], m), {})           # 出馬表に無い馬
        c = {"hi": 0.15, "lo": -0.28}
        self.assertEqual([N.level(v, o, c) for v, o in ((0.15, 20), (0.15, 20.1), (-0.28, 2), (0, 3), (None, 3), (0.2, None))], [1, 0, -1, 0, 0, 0])
        self.assertEqual(N.level(0.5, 3, None), 0)


class Cand(unittest.TestCase):
    """候補の買い目(3連複の期待値・押と狙の馬連。2026-12-23)"""
    od = {1: 2.0, 2: 4.0, 3: 8.0, 4: 16.0, 5: 60.0, 6: 30.0}
    m = {"b0": [[1, 0, 0, 0, 0]] * 3, "b1": [[1, 0, 0, 0, 0, 0, 0, 1]] * 3, "price": [0, -1, 0, 0.75]}
    tp = {"1-2": 0.4, "1-3": 0.3, "2-3": 0.2}
    wd = {"1-2": [2.0, 3.0], "1-3": [4.0, 5.0], "2-3": 9.0}

    def test_trio_probs(self):
        import itertools
        import keiba_cand as C
        X, B = {1: [0.5], 2: [0.0], 3: [-0.3], 4: [1.0], 5: [0.2]}, [[1.0], [0.5], [2.0]]
        p = C.trio_probs(X, B); self.assertEqual(len(p), 10); self.assertAlmostEqual(sum(p.values()), 1, places=9)
        w = [{u: math.exp(b[0] * x[0]) for u, x in X.items()} for b in B]; t = 0                # 着順を全部たしたのと同じ
        for i, j, k in itertools.permutations((1, 3, 4)):
            t += w[0][i] / sum(w[0].values()) * w[1][j] / (sum(w[1].values()) - w[1][i]) * w[2][k] / (sum(w[2].values()) - w[2][i] - w[2][j])
        self.assertAlmostEqual(p[1, 3, 4], t, places=12)

    def test_trio_picks(self):
        import keiba_cand as C
        z = dict.fromkeys(self.od, 0.0); a = lambda nr, **k: C.trio_picks(**dict({"odds": self.od, "tp": self.tp, "wide": self.wd, "push": z, "push2": z, "nr": nr, "model": self.m}, **k))
        self.assertEqual(a(z), [])                                       # 後押しも狙い目も 0 -> 期待値はみな 0.75
        xs = a({**z, 4: 1.0})
        self.assertTrue(xs and all(4 in x["c"] and x["ev"] >= 1.10 and x["est"] <= 100 for x in xs))
        self.assertEqual([x["ev"] for x in xs], sorted((x["ev"] for x in xs), reverse=True))
        self.assertEqual(a({**z, 4: None}), [])                    # 1頭でも点数が無い
        self.assertEqual([a({**z, 4: 1.0}, tp={}), a({**z, 4: 1.0}, wide=None)], [[], []])
        self.assertEqual(a({**z, 4: 1.0}, odds={u: self.od[u] for u in (1, 2, 3, 4)}), [])

    def test_trio_no_weak(self):
        # 「弱」の馬(5倍以下で狙い目が下2割)が入る組は出さない(2026-12-26)。5倍を超える馬・境目が無いときは外さない
        import keiba_cand as C
        z = dict.fromkeys(self.od, 0.0); nr = {**z, 2: -0.3, 3: -0.3, 4: 1.0}
        self.assertEqual(C.weak(self.od, nr, -0.28), {2}); self.assertEqual(C.weak(self.od, nr, None), set()); self.assertEqual(C.weak({**self.od, 2: 5.1}, nr, -0.28), set())
        a = lambda lo: C.trio_picks(self.od, self.tp, self.wd, z, z, nr, self.m, lo)
        al, xs = a(None), a(-0.28)
        self.assertTrue(any(2 in x["c"] for x in al) and any(3 in x["c"] for x in xs))
        self.assertEqual(xs, [x for x in al if 2 not in x["c"]])
        rc = {"pred": {"horses": [{"umaban": u, "push": 0.0, "push2": 0.9, "nr": nr[u]} for u in self.od]}, "horses": [{"umaban": u, "odds": o} for u, o in self.od.items()], "trio_pair": self.tp, "wide_odds": self.wd}
        tr, um = C.race_picks(rc, True, 0.1, 0.5, self.m, -0.28)
        self.assertEqual(tr, xs); self.assertEqual(um, [{"u": 4, "fav": 1}])
        js = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keiba", "index.html"), encoding="utf-8").read()
        m = re.search(r"const CAND = \{.*?min_ev: ([\d.]+), max_est: ([\d.]+), u_max: ([\d.]+), weak_odds: ([\d.]+)\};", js); pop = re.search(r"const NR_POP = (\d+);", js)
        self.assertEqual([float(v) for v in m.groups()], [C.CAND[k] for k in ("min_ev", "max_est", "u_max", "weak_odds")]); self.assertEqual(float(pop.group(1)), C.CAND["weak_odds"])

    def test_uma_picks_and_pays(self):
        import keiba_cand as C
        p2, nr = {1: 0.9, 2: 0.2, 3: 0.2, 4: 0.1, 5: 0.9, 6: 0.15}, {1: 0.9, 2: 0.2, 3: 0.1, 4: 0.9, 5: 0.9, 6: 0.16}
        um = C.uma_picks(self.od, p2, nr, 0.15, 0.16)                     # 1 = 1番人気・3 = 狙い目が弱い・4 = 後押しが弱い・5 = 50倍を超える
        self.assertEqual(um, [{"u": 2, "fav": 1}, {"u": 6, "fav": 1}])
        self.assertEqual(C.uma_picks(self.od, p2, nr, None, 0.16), [])
        rc = {"result": {"payout": {"馬連": {"1-6": 3210}, "3連複": {"1-2-6": 9990}}}}
        self.assertEqual(C.pays(rc, [{"c": (1, 2, 6)}, {"c": (1, 2, 3)}], um), ([9990, 0], [0, 3210]))

    def test_same_as_trainer(self):
        import numpy as np
        import keiba_cand as C
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        import train_cand as TC
        X = {u: [math.log(o)] for u, o in self.od.items()}; B = [[-1.0], [-0.8], [-0.6]]
        p = C.trio_probs(X, B); q = TC.trio_p(np.exp(np.array(B) @ np.array([X[u] for u in sorted(X)]).T)); us = sorted(X)
        for v, i, j, k in zip(q, *TC.trio_idx(len(us))):
            self.assertAlmostEqual(p[us[i], us[j], us[k]], v, places=12)


class NeraiShinba(unittest.TestCase):
    """見送るレース(新馬など)にも狙い目だけは付ける。確率・後押しは出さない(2026-12-22)"""
    def test_skipped_race(self):
        from unittest import mock
        import keiba_model as KM
        race = {"id": "202606050605", "center": "jra", "venue": "中山", "surface": "芝", "dist": 1600, "baba": "良", "name": "2歳新馬", "cls": 1,
                "horses": [{"umaban": i, "waku": (i + 1) // 2, "name": "馬%d" % i, "jockey": "J", "trainer": "T", "sex_age": "牡2", "kinryo": 56.0, "past": []} for i in range(1, 9)]}
        def fake(rc, out, rows):
            self.assertEqual([u for u, _ in rows], list(range(1, 9)))
            for h in out["horses"]:
                h["nr"] = 0.1
        with mock.patch("keiba_nerai.add", side_effect=fake) as m:
            p = L.predict(race, "20261220")
            self.assertEqual((p["verdict"], m.call_count), ("見送り", 1))
            self.assertIn("過去走のない馬", p["reason"])
            self.assertTrue(all(h["nr"] == 0.1 and "push" not in h and "p3" not in h for h in p["horses"]))
            L.predict(race, "20261220", use_model=False)                     # 学ぶときの材料作りでは呼ばない
            L.predict(dict(race, center="kochi"), "20261220")                 # 高知は出さない
            self.assertEqual(m.call_count, 1)


class CarryOver(unittest.TestCase):
    """出馬表を取り直しても、馬柱・オッズ・血統は消えない(2026-12-22。血統が消えていた)"""

    def test_carry(self):
        old = [{"umaban": 1, "past": [1], "odds": 2.5, "ninki": 1, "ped": ["父", "母", "母父"], "weight": None}, {"umaban": 2}]
        new = [{"umaban": 1, "weight": 480}, {"umaban": 2, "weight": 450}, {"umaban": 3}]
        K.carry_over(old, new)
        self.assertEqual(new[0], {"umaban": 1, "past": [1], "odds": 2.5, "ninki": 1, "ped": ["父", "母", "母父"], "weight": 480})
        self.assertEqual(new[1:], [{"umaban": 2, "weight": 450}, {"umaban": 3}])
        K.carry_over(None, new)                                        # 初めて取ったとき


class Weight(unittest.TestCase):
    """馬体重が1頭も入っていない終わったレースの馬体重を取り直す(2026-12-06)"""

    def test_parse_result(self):
        self.assertEqual(K.parse_result_weights(RESULT_WT), {5: (486, 4), 1: (452, -10)})
        # 見出しが無い形でも「486(+4)」のセルを探す
        self.assertEqual(K.parse_result_weights(RESULT_WT.replace("<th>馬体重<br>(増減)</th>", "")), {5: (486, 4), 1: (452, -10)})
        self.assertEqual(K.parse_result_weights("<html></html>"), {})

    def test_need_put(self):
        from datetime import datetime
        rc = {"horses": [{"umaban": 1}, {"umaban": 5}, {"umaban": 7, "scratched": True}]}
        self.assertTrue(K.need_weight(rc))
        n = K.put_weights(rc, {5: (486, 4), 9: (500, 0)}, datetime(2026, 12, 6, 9, 0, tzinfo=K.JST))
        self.assertEqual((n, rc["horses"][1]["weight"], rc["horses"][1]["wdiff"]), (1, 486, 4))
        self.assertFalse(K.need_weight(rc))
        self.assertTrue(rc["wt_at"].startswith("2026-12-06T09:00"))
        # 入っている体重は上書きしない
        K.put_weights(rc, {5: (400, 0)}, datetime(2026, 12, 6, tzinfo=K.JST))
        self.assertEqual(rc["horses"][1]["weight"], 486)
        self.assertFalse(K.need_weight({"horses": [{"umaban": 1}], "wt_none": True}))
        self.assertFalse(K.need_weight({"horses": []}))

    def test_refetch(self):
        """出馬表に体重が無ければ結果ページから。両方取れて体重が無ければ wt_none。取れなければ次にまわす"""
        from datetime import datetime
        from unittest import mock
        import contextlib, io
        card = "<html><body></body></html>"                     # 体重の無い出馬表
        races = {"202606050101": {"id": "202606050101", "horses": [{"umaban": 1}, {"umaban": 5}],
                                  "result": {"order": [5, 1, 8]}},
                 "202606050102": {"id": "202606050102", "horses": [{"umaban": 1}], "result": {"order": [1, 2, 3]}},
                 "202606050103": {"id": "202606050103", "horses": [{"umaban": 1}], "result": {"order": [1, 2, 3]}},
                 "202606050104": {"id": "202606050104", "horses": [{"umaban": 1}]}}          # 結果が無い(取りに行かない)
        day = {"races": races}
        asked = []

        def get(url, params=None, as_json=False):
            asked.append((url.rsplit("/", 1)[1], params["race_id"][-2:]))
            if params["race_id"].endswith("03"):
                return None                                          # 取れない
            if url.endswith("result.html"):
                return RESULT_WT if params["race_id"].endswith("01") else "<html></html>"
            return card
        with mock.patch.object(K, "load_day", return_value=day), mock.patch.object(K, "save_day"), \
                mock.patch.object(K, "get", side_effect=get), mock.patch.object(K, "target", return_value=True), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            K.refetch_weight("20261205", datetime(2026, 12, 6, tzinfo=K.JST))
        self.assertEqual([h.get("weight") for h in races["202606050101"]["horses"]], [452, 486])
        self.assertTrue(races["202606050102"]["wt_none"])
        self.assertNotIn("wt_none", races["202606050103"])
        self.assertNotIn(("shutuba.html", "04"), asked)
        self.assertIn("馬体重を取った 1 / 残り 1", out.getvalue())


class NetDown(unittest.TestCase):
    """netkeiba に繋がらないとき、続けて DOWN_AFTER 個取れなければ、その回の残りは取りに行かない(2026-12-05)"""

    def fetch(self, answers, urls):
        """answers: URLごとの返事(例外 or 状態コード)。取りに行ったURLの数と、get の返り値を返す"""
        import contextlib, io
        calls = []

        class R:
            def __init__(self, code):
                self.status_code, self.content = code, b"<html>ok</html>"

        class S:
            def get(self, url, params=None, timeout=None):
                calls.append(url)
                a = answers(url)
                if isinstance(a, Exception):
                    raise a
                return R(a)
        old = (K.sess, K.time.sleep, dict(K._NET))
        K.sess, K.time.sleep = (lambda: S()), (lambda sec: None)
        K._NET.update(fails=0, down=False)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                out = [K.get(u) for u in urls]
            return calls, out, K.net_down()
        finally:
            K.sess, K.time.sleep = old[0], old[1]
            K._NET.clear(); K._NET.update(old[2])

    def test_stops_after_consecutive_failures(self):
        n = K.DOWN_AFTER
        urls = ["https://x/{}".format(i) for i in range(n + 3)]
        calls, out, down = self.fetch(lambda u: K.requests.ConnectionError("x"), urls)
        self.assertTrue(down)
        self.assertEqual(out, [None] * len(urls))
        self.assertEqual(len(calls), n * 5)              # 1つ5回まで試す。繋がらないと決めた後は取りに行かない

    def test_success_resets(self):
        # 取れたURLがはさまれば数え直す(ときどき取れないだけでは止めない)
        urls = ["https://bad/{}".format(i) for i in range(K.DOWN_AFTER - 1)] + ["https://ok/"] + \
               ["https://bad/x{}".format(i) for i in range(K.DOWN_AFTER - 1)]
        calls, out, down = self.fetch(lambda u: 200 if "ok" in u else 503, urls)
        self.assertFalse(down)
        self.assertEqual(out[K.DOWN_AFTER - 1], "<html>ok</html>")
        # 404(ページが無い)は繋がっている
        calls, out, down = self.fetch(lambda u: 404, ["https://x/{}".format(i) for i in range(K.DOWN_AFTER + 2)])
        self.assertFalse(down)


if __name__ == "__main__":
    unittest.main()

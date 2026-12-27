#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
keiba.py -- 中央・地方の当日の全レースから「買うレース」だけを選び、買い目を出す

■ 取得(netkeiba)
  レース一覧 → 出馬表(枠・馬番・斤量・馬体重・馬場) → 馬柱(過去5走) → 単勝オッズ(人気)
  → 結果(着順・払戻)
■ 予想
  keiba_logic.py(規則 1〜30)。能力はオッズを見ずに作り、人気は最後に照らすだけ。
  発走を過ぎたレースの予想は書き換えない(成績をごまかさない)。
■ 出力
  keiba/data.json           … いまの日(アプリが読む。days/ の最新と同じ中身)
  keiba/days/YYYYMMDD.json  … 日別の予想と結果
  keiba/past/YYYYMMDD.json.gz … 馬柱(過去5走)。アプリは読まない。予想の作り直し用
  keiba/history.json        … 収支・条件別の回収率・負けパターン(規則 30)

使い方:
  python keiba.py                 # 本日(JST)。前日の結果が欠けていれば埋める
  python keiba.py --date 20261018
  python keiba.py --history-only  # days/ から history.json だけ作り直す
  python keiba.py --backfill-date 20261001
                                  # 過去の日を再現する(その日の馬柱で予想し、結果と照合)
"""

import argparse
import glob
import gzip
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests
from bs4 import BeautifulSoup

import keiba_final as FINAL
import keiba_jra as J
import keiba_logic as L
import keiba_model as KM
import keiba_speed as SP
import keiba_waku as WK

JST = timezone(timedelta(hours=9))
# 保存先。高知の最終レースのアプリは KEIBA_OUT=keiba/kochi(データ・予想・収支を中央と分ける)
OUT = os.environ.get("KEIBA_OUT", "keiba")
SITE = {"jra": "https://race.netkeiba.com", "nar": "https://nar.netkeiba.com"}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept-Language": "ja"}
WAIT = 0.4                 # 1リクエストごとの間隔(秒。スレッドごと)
WORKERS = 4                # 1日のレースを同時に取る数
DOWN_AFTER = 6             # 続けてこの数のURLが取れなければ netkeiba に繋がらないとみて、この回は残りを取りに行かない(次の更新でまた試す)
CARD_REFRESH = 50          # 出馬表(馬場・取消)を取り直す間隔(分)
WEIGHT_WAIT = 70           # 発走まで70分を切って馬体重がまだ無いレースは、更新のたびに出馬表を取り直す
                           # (馬体重は発走の約55分前に出る。60分おきの取り直しだと発表と入れ違いになり、馬体重なしの予想で発走することがあった)
ODDS_REFRESH = 20          # オッズを取り直す間隔(分)
ODDS_NEAR = (45, 5)        # 発走まで45分以内のレースは5分たっていれば取り直す(発走が近いオッズを残す。更新は10分ごと)
RESULT_AFTER = 8           # 発走から何分後に結果を見に行くか
# 発走 8分後の結果の画面は、上位の数頭(5頭)だけのことがある(2026-11-27 に気づいた。11/14〜 で多く、確定オッズも5頭分だけになっていた)。
# 全頭そろうまで、更新のたびに取り直す(1レース RESULT_TRY 回まで)。過去の日も REPAIR_DAYS 日さかのぼって直す(repair_results)
RESULT_TRY = 6
REPAIR_DAYS = 21
# 予想する中央・地方(2026-10-21: 中央だけに絞る。地方は取らない・予想しない・収支に出さない)
CENTERS = tuple(c for c in os.environ.get("KEIBA_CENTERS", "jra").split(",") if c)
# 地方のうち対象にする場(空なら全部)。高知の最終レースのアプリは KEIBA_NAR_VENUES=高知
NAR_VENUES = tuple(v for v in os.environ.get("KEIBA_NAR_VENUES", "").split(",") if v)
AHEAD_DAYS = 2             # 当日の更新で、何日先の開催まで出馬表を取って予想しておくか
PAST_VER = 3               # 馬柱の読み方を直したら上げる(発走前のレースは取り直す)。3: 走破タイムを足した

_TL = threading.local()


def sess():
    """スレッドごとのセッション(requests.Session はスレッド間で共有しない)"""
    s = getattr(_TL, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update(UA)
        _TL.s = s
    return s


# ---------------------------------------------------------------- 取得
# netkeiba に繋がらない間(2026-12-05 10:10〜13:20)は、1つのURLにやり直しで1分ほどかかり、1回の更新が1時間近くかかっていた
# (その間はオッズも馬体重も止まる)。続けて DOWN_AFTER 個取れなければ、この回の残りは取りに行かない。プロセスごとなので次の更新でまた試す
_NET = {"fails": 0, "down": False}
_NET_LOCK = threading.Lock()


def net_down():
    """この回は netkeiba に繋がらないと決めたか"""
    return _NET["down"]


def _net_note(ok, why=None):
    with _NET_LOCK:
        if ok:
            _NET["fails"] = 0
            return
        _NET["fails"] += 1
        if _NET["fails"] >= DOWN_AFTER and not _NET["down"]:
            _NET["down"] = True
            print("netkeiba に{}回続けて繋がらない(最後は {})。この回は残りを取りに行かない(次の更新でまた試す)".format(
                _NET["fails"], why), flush=True)


def get(url, params=None, as_json=False):
    """取れなければ None。混んでいる(429/403/5xx)ときは待ってやり直す。
    続けて DOWN_AFTER 個取れなければ、この回の残りはすぐ None を返す(net_down)"""
    why = None
    for attempt in range(5):
        if _NET["down"]:
            return None
        try:
            r = sess().get(url, params=params, timeout=30)
            time.sleep(WAIT)
            if r.status_code == 200:
                out = r.json() if as_json else decode(r.content)
                _net_note(True)
                return out
            if r.status_code == 404:
                _net_note(True)
                return None
            why = r.status_code
        except (requests.RequestException, ValueError) as e:
            why = type(e).__name__
        time.sleep(min(60, 2 ** attempt * 2) + random.random())
    if not _NET["down"]:                        # 繋がらないと決めた後は、やり直し中だった分も黙って終える
        print("取れない", url, params, why)
        _net_note(False, why)
    return None


def pmap(fn, items, workers=None):
    """items を並列に処理する(順番は保つ)"""
    items = list(items)
    n = min(workers or WORKERS, len(items))
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, items))


def decode(b):
    m = re.search(rb'charset=["\']?([A-Za-z0-9_\-]+)', b[:3000])
    if not m:
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            pass
    enc = m.group(1).decode() if m else "euc-jp"
    if enc.lower() in ("euc-jp", "eucjp", "x-euc-jp"):
        enc = "euc_jis_2004"
    try:
        return b.decode(enc, errors="replace")
    except LookupError:
        return b.decode("utf-8", errors="replace")


def center_of(rid):
    return "nar" if int(rid[4:6]) >= 30 else "jra"


def venue_of(rid):
    code = rid[4:6]
    return (L.NAR_CODE if center_of(rid) == "nar" else L.JRA_CODE).get(code)


def target(rid):
    """このアプリの対象のレースか(CENTERS の中央・地方。地方は NAR_VENUES があればその場だけ)"""
    c = center_of(rid)
    return c in CENTERS and (c != "nar" or not NAR_VENUES or venue_of(rid) in NAR_VENUES)


def race_ids(d):
    """その日の対象(CENTERS)のレースID。一覧が取れなかったら None(開催が無い日は [])"""
    ids, ok = set(), True
    if "jra" in CENTERS:
        t = get(SITE["jra"] + "/top/race_list_sub.html", {"kaisai_date": d})
        ok = ok and t is not None
        ids |= set(re.findall(r"race_id=(\d{12})", t or ""))
    if "nar" in CENTERS:
        # 地方は race_list_sub.html にレースIDと開催ID(kaisai_id)が載る(race_list.html には無い)
        t = get(SITE["nar"] + "/top/race_list_sub.html", {"kaisai_date": d})
        ok = ok and t is not None
        t = t or ""
        ids |= set(re.findall(r"race_id=(\d{12})", t))
        kids = sorted(set(re.findall(r"kaisai_id=(\d{10})", t)))
        for s in pmap(lambda kid: get(SITE["nar"] + "/top/race_list_sub.html",
                                      {"kaisai_id": kid, "kaisai_date": d}) or "", kids):
            ids |= set(re.findall(r"race_id=(\d{12})", s))
    # 地方のIDは日付(MMDD)を含む。別の日が混ざらないようにする
    out = []
    for rid in ids:
        if not venue_of(rid) or venue_of(rid) == "帯広" or not target(rid):   # ばんえいは対象外
            continue
        if center_of(rid) == "nar" and (rid[:4] != d[:4] or rid[6:10] != d[4:8]):
            continue
        if center_of(rid) == "jra" and rid[:4] != d[:4]:
            continue
        out.append(rid)
    return sorted(out) if ok else None


# ---------------------------------------------------------------- パース
def txt(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)) if el else ""


def num(s, typ=int):
    try:
        return typ(s)
    except (TypeError, ValueError):
        return None


def parse_header(soup, rid):
    center = center_of(rid)
    name = txt(soup.select_one(".RaceName"))
    d1 = L.nfkc(txt(soup.select_one(".RaceData01")))
    d2 = L.nfkc(txt(soup.select_one(".RaceData02")))
    race = {"id": rid, "center": center, "venue": venue_of(rid), "rno": int(rid[-2:]),
            "name": name, "cond": d2}
    m = re.search(r"(\d{1,2}:\d{2})\s*発走", d1)
    race["start"] = m.group(1).zfill(5) if m else None
    m = re.search(r"(芝|ダ|障)\D{0,4}?(\d{3,4})\s*m", d1)
    race["surface"], race["dist"] = (m.group(1), int(m.group(2))) if m else (None, None)
    m = re.search(r"\((右|左|直)", d1)
    vi = L.VENUES.get(race["venue"])
    race["direction"] = m.group(1) if m else (vi[1] if vi else None)
    race["slope"] = vi[2] if vi else None
    # 馬場。前は「天候:晴 / 馬場:良」。2026-10-26〜31 ごろから「ダ1200m 右 / 重 / 直線:中向風」「芝1400m 右 A / 予報 稍 / 直線:弱横風」の形
    # (「馬場:」「天候:」が無くなり、前日までは JRA の予報に「予報」が付く)で、10/31〜12/20 は取れずに全部良として計算していた
    m = re.search(r"馬場\s*:\s*(良|稍重|稍|重|不良|不)", d1)
    m2 = None if m else re.search(r"/\s*(予報\s*)?(良|稍重|稍|重|不良|不)\s*(?=/|$)", d1)
    race["baba"] = m.group(1)[0] if m else m2.group(2)[0] if m2 else None
    race["baba_yoho"] = bool(m2 and m2.group(1))            # 予報(当日の発表の前)
    m = re.search(r"天候\s*:\s*(晴|曇|小雨|雨|小雪|雪)", d1)
    race["tenko"] = m.group(1) if m else None
    grade = None
    for g, lv in (("Icon_GradeType1", 8), ("Icon_GradeType2", 7), ("Icon_GradeType3", 6)):
        if soup.select_one(".RaceName ." + g) or soup.select_one(".RaceName." + g):
            grade = lv
    race["cls"] = grade or L.class_level(name + " " + d2, center)
    return race


def parse_card(html, rid):
    soup = BeautifulSoup(html, "html.parser")
    race = parse_header(soup, rid)
    horses = []
    for tr in soup.select("tr.HorseList"):
        tds = tr.find_all("td")
        h = {}
        for td in tds:
            cl = " ".join(td.get("class") or [])
            t = txt(td)
            if re.search(r"\bWaku\d", cl) and "waku" not in h:
                h["waku"] = num(t)
            elif "Umaban" in cl:
                h["umaban"] = num(t)
            elif "Barei" in cl:
                h["sex_age"] = t
            elif "Jockey" in cl:
                h["jockey"] = t
            elif "Trainer" in cl:
                h["trainer"] = t
            elif "Weight" in cl:
                m = re.search(r"(\d{3})\s*\(([+-]?\d+)\)", t)
                if m:
                    h["weight"], h["wdiff"] = int(m.group(1)), int(m.group(2))
        # 斤量は性齢の次の列
        for i, td in enumerate(tds):
            if "Barei" in " ".join(td.get("class") or []) and i + 1 < len(tds):
                h["kinryo"] = num(txt(tds[i + 1]), float)
        a = tr.select_one(".HorseName a") or tr.select_one("a[href*='/horse/']")
        h["name"] = txt(a) or txt(tr.select_one(".HorseName"))
        m = re.search(r"/horse/(\w+)", a.get("href", "")) if a else None
        h["horse_id"] = m.group(1) if m else None
        rowtxt = txt(tr)
        h["scratched"] = bool(re.search(r"取消|除外|Cancel", rowtxt + " ".join(tr.get("class") or [])))
        if h.get("umaban"):
            horses.append(h)
    race["horses"] = horses
    race["n"] = sum(1 for h in horses if not h["scratched"])
    return race


def parse_past_cell(td):
    t = L.nfkc(txt(td))
    if not re.search(r"\d{4}\.\d{1,2}\.\d{1,2}", t):
        return None
    r = {}
    m = re.search(r"(\d{4})\.(\d{1,2})\.(\d{1,2})\s*([^\s\d]+)?", t)
    r["date"] = "{}-{:02d}-{:02d}".format(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    r["venue"] = L.venue_info(t[m.end(3):m.end(3) + 8])[0] or (m.group(4) or "")
    numel = td.select_one(".Num")
    rk = txt(numel) if numel else ""
    r["rank"] = num(L.nfkc(rk)) if rk else None
    r["race_name"] = txt(td.select_one(".Data02"))
    d5 = L.nfkc(txt(td.select_one(".Data05"))) or t
    m = re.search(r"(芝|ダ|障)\D{0,2}?(\d{3,4})", d5)
    if m:
        r["surface"], r["dist"] = m.group(1), int(m.group(2))
    m = re.search(r"(良|稍重|稍|重|不良|不)(?!\S*頭)", d5)
    r["baba"] = m.group(1)[0] if m else None
    # 走破タイム(秒)。「1:34.8」、1分を切るときは「57.9」のこともある
    m = re.search(r"(\d{1,2}):(\d{2}\.\d)", d5)
    if m:
        r["time"] = round(int(m.group(1)) * 60 + float(m.group(2)), 1)
    else:
        m = re.search(r"(?<![\d.:])(\d{2}\.\d)(?![\d])", d5.replace(r.get("surface", "") + str(r.get("dist", "")), ""))
        r["time"] = float(m.group(1)) if m else None
    d3 = L.nfkc(txt(td.select_one(".Data03"))) or t
    m = re.search(r"(\d+)頭", d3)
    r["n"] = int(m.group(1)) if m else None
    m = re.search(r"(\d+)番", d3)
    r["umaban"] = int(m.group(1)) if m else None
    m = re.search(r"(\d+)人", d3)
    r["ninki"] = int(m.group(1)) if m else None
    ks = re.findall(r"(\d{2}\.\d)", d3)
    r["kinryo"] = float(ks[-1]) if ks else None
    d6 = L.nfkc(txt(td.select_one(".Data06"))) or t
    m = re.search(r"(\d{1,2}(?:-\d{1,2})+)", d6)
    r["pass"] = [int(x) for x in m.group(1).split("-")] if m else []
    m = re.search(r"\((\d{2}\.\d)\)", d6)
    r["last3f"] = float(m.group(1)) if m else None
    d7 = L.nfkc(txt(td.select_one(".Data07")))
    m = re.search(r"\((-?\d+\.\d)\)", d7)
    r["margin"] = float(m.group(1)) if m else None
    if r["rank"] is None:
        m = re.search(r"(\d{1,2})着", t)
        r["rank"] = int(m.group(1)) if m else None
    r["cls"] = L.class_level(r["race_name"], (L.VENUES.get(r["venue"]) or ("jra",))[0])
    return r


def past_rows(soup):
    """馬柱の各馬の行 (馬番, tr)。追い切りの行(OikiriDataHead*)にも馬番があるが、過去走・血統は無いので飛ばす"""
    for tr in soup.select("tr.HorseList"):
        if any(c.startswith("Oikiri") for c in tr.get("class") or []):
            continue
        um = None
        for td in tr.find_all("td"):
            cl = td.get("class") or []
            # 馬番の列は "Umaban" か、数字の付かない "Waku"(枠の列は "Waku1" など)
            if any(c.startswith("Umaban") or c == "Waku" for c in cl):
                um = num(txt(td))
                break
        if um is None:
            ints = [num(txt(td)) for td in tr.find_all("td")[:3]]
            ints = [x for x in ints if x]
            um = ints[1] if len(ints) >= 2 else (ints[0] if ints else None)
        yield um, tr


def parse_ped(html):
    """馬番 -> [父, 母, 母父]。馬柱の馬の欄(Horse01 父・Horse02 馬名・Horse03 母・Horse04 (母父))。
    2026-12-06 から(血統を材料に試す。2022年のレースの馬柱にも同じ形で載っている)"""
    out = {}
    for um, tr in past_rows(BeautifulSoup(html, "html.parser")):
        info = tr.select_one(".Horse_Info") or tr
        f, m, mf = (txt(info.select_one(".Horse0{}".format(k))) for k in (1, 3, 4))
        mf = re.sub(r"^[(（]\s*|\s*[)）]$", "", mf)
        if um and (f or m or mf):
            out[um] = [f or None, m or None, mf or None]
    return out


def put_ped(rc, ped, now):
    """parse_ped の結果を各馬に入れる(h["ped"])。取ったことを ped_at に残す"""
    for h in rc.get("horses") or []:
        if h["umaban"] in ped:
            h["ped"] = ped[h["umaban"]]
    rc["ped_at"] = now.isoformat(timespec="seconds")


CARRY = ("past", "odds", "ninki", "ped")          # ped = 血統。2026-12-22 まで無くて、馬体重を待つ取り直しのたびに消えていた


def carry_over(old, new):
    """出馬表を取り直したとき、出馬表に無いもの(馬柱・オッズ・血統)を前の馬から引き継ぐ(馬番で合わせる)"""
    keep = {h["umaban"]: h for h in old or []}
    for h in new:
        o = keep.get(h["umaban"]) or {}
        for k in CARRY:
            if k in o:
                h[k] = o[k]


def parse_past(html):
    """馬番 -> 過去走(新しい順)"""
    soup = BeautifulSoup(html, "html.parser")
    out = {}
    for um, tr in past_rows(soup):
        runs = []
        for td in tr.find_all("td"):
            cl = " ".join(td.get("class") or [])
            if "Past" in cl or "Rest" in cl:
                r = parse_past_cell(td)
                if r:
                    runs.append(r)
        if um and (runs or um not in out):
            out[um] = runs
    return out


def parse_odds_form(html):
    """odds_get_form.html(単勝)。馬番は「馬名の前にある最後の数字の列」(中央は 枠・馬番、地方は 人気・馬番)"""
    out = {}
    soup = BeautifulSoup(html, "html.parser")
    for tr in soup.select("tr"):
        tds = tr.find_all("td")
        um = nk = o = None
        for td in tds:
            cl = td.get("class") or []
            t = L.nfkc(txt(td))
            if "Horse_Name" in cl:
                break
            if "Ninki" in cl:
                nk = num(t)
            elif re.fullmatch(r"\d{1,2}", t):
                um = int(t)
        for td in tds:
            cl = td.get("class") or []
            t = L.nfkc(txt(td))
            if "Odds" in cl and re.fullmatch(r"\d+\.\d", t):
                o = float(t)
            elif "Ninki" in cl or "Popular_Ninki" in cl:
                nk = num(t) or nk
        if um and o:
            out[um] = (o, nk)
    return out


JRA = J.Site()             # JRA公式のオッズ(発走60分以内と、買い目か候補があるレース。keiba_jra.py)
ODDS_TIME = {}             # レース -> netkeiba が付けた「何時何分のオッズか」(official_datetime。ワイド・3連複の API から)


def official_time(j):
    """API の返事の official_datetime -> ISO(日本時間)。無ければ None。action=init は netkeiba が最後に保存した数字を返すだけなので、
    取った時刻より何十分も古いことがある(2026-12-26 に確かめた。tools/odds_fresh.py・README「オッズ更新で取れるのは、いつのオッズか」)"""
    d = (j or {}).get("data") if isinstance(j, dict) else None
    m = re.match(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)$", str(d.get("official_datetime") or "")) if isinstance(d, dict) else None
    return "{}T{}+09:00".format(*m.groups()) if m else None


def fetch_odds(rid):
    """馬番 -> (単勝オッズ, 人気)。発売前は空"""
    c = center_of(rid)
    html = get(SITE[c] + "/odds/odds_get_form.html", {"type": "b1", "race_id": rid})
    out = parse_odds_form(html) if html else {}
    if not out and c == "jra":
        j = get(SITE[c] + "/api/api_get_jra_odds.html",
                {"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json",
                 "race_id": rid, "type": "1", "action": "init", "compress": "0"}, as_json=True)
        try:
            for k, v in j["data"]["odds"]["1"].items():
                o, nk = num(v[0], float), num(v[2])
                if o:
                    out[int(k)] = (o, nk)
        except (TypeError, KeyError, IndexError, AttributeError):
            pass
    # 人気が無ければオッズの低い順
    if out and not all(nk for _, nk in out.values()):
        ranked = sorted(out, key=lambda u: out[u][0])
        out = {u: (out[u][0], i + 1) for i, u in enumerate(ranked)}
    return out


def parse_wide_odds(j):
    """API(type=5)の返事から "小さい馬番-大きい馬番" -> [下限, 上限](ワイドのオッズ)。発売前・取れないときは空"""
    out = {}
    try:
        for k, v in j["data"]["odds"]["5"].items():
            a, b = int(k[:2]), int(k[2:4])
            lo, hi = num(v[0], float), num(v[1], float)
            if lo:
                out["{}-{}".format(min(a, b), max(a, b))] = [lo, hi or lo]
    except (TypeError, KeyError, IndexError, AttributeError, ValueError):
        return {}
    return out


def fetch_wide_odds(rid):
    """ワイドのオッズ(中央だけ)。アプリで期待値を出すのに使う"""
    if center_of(rid) != "jra":
        return {}
    j = get(SITE["jra"] + "/api/api_get_jra_odds.html",
            {"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json",
             "race_id": rid, "type": "5", "action": "init", "compress": "0"}, as_json=True)
    ODDS_TIME[rid] = official_time(j)
    return parse_wide_odds(j)


def parse_trio_odds(j, pair=None):
    """API(type=7)の返事から "小さい順の馬番-…" -> 3連複のオッズ。pair(◎, ○)があれば、その2頭を含む組だけ(◎-○-x)"""
    out = {}
    try:
        for k, v in j["data"]["odds"]["7"].items():
            us = sorted(int(k[i:i + 2]) for i in (0, 2, 4))
            if pair and not set(pair) <= set(us):
                continue
            o = num(str(v[0]).replace(",", ""), float)
            if o:
                out["-".join(map(str, us))] = o
    except (TypeError, KeyError, IndexError, AttributeError, ValueError):
        return {}
    return out


def fetch_trio_odds(rid, pair):
    """3連複◎-○-x のオッズ(中央だけ)。アプリの買い目に出す"""
    if center_of(rid) != "jra":
        return {}
    j = get(SITE["jra"] + "/api/api_get_jra_odds.html",
            {"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json",
             "race_id": rid, "type": "7", "action": "init", "compress": "0"}, as_json=True)
    return parse_trio_odds(j, pair)


TRIO_PAIR_MIN = 0.003     # これより小さい組(ワイドで 250倍くらいから上)は保存しない


def trio_pair_sums(to):
    """3連複の全部の組のオッズ -> "小さい馬番-大きい馬番" -> その2頭を含む組の 1/オッズ の合計。
    3連複の市場が見ている「2頭とも3着内」の強さ(0.75 を掛けると確率の見込み)。ワイドのオッズ(見込みは 0.775/オッズ)と比べる。
    3連複の市場の方がワイドより正確で、3連複が高く見ているのにワイドで売れていない組は回収率が高い(tools/experiments/trio_vs_wide.py)"""
    s = {}
    for k, o in to.items():
        us = k.split("-")
        if len(us) == 3 and o and o > 1.0:
            for a, b in ((0, 1), (0, 2), (1, 2)):
                key = us[a] + "-" + us[b]
                s[key] = s.get(key, 0.0) + 1.0 / o
    return {k: round(v, 5) for k, v in s.items() if v >= TRIO_PAIR_MIN}


def fetch_trio_all(rid):
    """3連複の全部の組のオッズ(中央だけ)"""
    if center_of(rid) != "jra":
        return {}
    j = get(SITE["jra"] + "/api/api_get_jra_odds.html",
            {"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json",
             "race_id": rid, "type": "7", "action": "init", "compress": "0"}, as_json=True)
    ODDS_TIME[rid] = official_time(j) or ODDS_TIME.get(rid)
    return parse_trio_odds(j)


PAY = {"Tansho": ("単勝", 1), "Fukusho": ("複勝", 1), "Wakuren": ("枠連", 2), "Umaren": ("馬連", 2),
       "Wide": ("ワイド", 2), "Umatan": ("馬単", 2), "Fuku3": ("3連複", 3), "Tan3": ("3連単", 3)}
ORDERED = ("馬単", "3連単")      # 着順どおりの組で払い戻す券種


def parse_result(html):
    """着順・払戻・人気。列は見出し(着順・馬番・人気・単勝)から探す(中央と地方で行の class が違う)"""
    soup = BeautifulSoup(html, "html.parser")
    rows, ninki, odds = [], {}, {}
    table = soup.select_one("table.RaceTable01") or soup.select_one("#All_Result_Table")
    col = {"rank": 0, "umaban": 2, "ninki": None, "odds": None}
    if table:
        head = table.find("tr")
        ths = [L.nfkc(txt(th)).replace(" ", "") for th in head.find_all(["th", "td"])] if head else []   # 「着<br>順」
        for i, t in enumerate(ths):
            if t.startswith("着順"):
                col["rank"] = i
            elif t.startswith("馬番"):
                col["umaban"] = i
            elif t.startswith("人気"):
                col["ninki"] = i
            elif t.startswith("単勝") or t.startswith("オッズ"):
                col["odds"] = i
    for tr in (table.find_all("tr") if table else []):
        tds = tr.find_all("td")
        if len(tds) <= max(col["rank"], col["umaban"]):
            continue
        rk, um = num(L.nfkc(txt(tds[col["rank"]]))), num(L.nfkc(txt(tds[col["umaban"]])))
        if not um:
            continue
        if rk:
            rows.append((rk, um))
        # 人気と単勝オッズ(過去の日の再現で「人気」に使う)
        for key, store, pat, typ in (("ninki", ninki, r"\d{1,2}", int), ("odds", odds, r"\d+\.\d", float)):
            cells = [tds[col[key]]] if col[key] is not None and col[key] < len(tds) else \
                [td for td in tds if "Odds" in (td.get("class") or [])]
            for td in cells:
                t = L.nfkc(txt(td))
                if re.fullmatch(pat, t):
                    store[str(um)] = typ(t)
                    break
    order = [u for _, u in sorted(set(rows))]
    pay = {}
    for tr in soup.select("table.Payout_Detail_Table tr"):
        cl = " ".join(tr.get("class") or [])
        key = next((k for k in PAY if k in cl.split()), None)
        if not key:
            continue
        typ, k = PAY[key]
        res = tr.select_one("td.Result")
        nums = [int(x) for x in (txt(s) for s in res.select("span")) if x.isdigit()] if res else []
        if not nums and res:
            nums = [int(x) for x in re.findall(r"\d+", txt(res))]
        yen = [int(x.replace(",", "")) for x in re.findall(r"([\d,]+)円", txt(tr.select_one("td.Payout")))]
        combos = [nums[i:i + k] for i in range(0, len(nums) - k + 1, k)]
        d = {}
        for c, y in zip(combos, yen):
            c = c if typ in ORDERED else sorted(c)
            d["-".join(str(x) for x in c)] = y
        pay[typ] = d
    return {"order": order, "payout": pay, "ninki": ninki, "odds": odds}


# ---------------------------------------------------------------- 1日分
def load(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return default


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def day_path(d):
    return "{}/days/{}.json".format(OUT, d)


def past_path(d):
    return "{}/past/{}.json.gz".format(OUT, d)


def load_day(d):
    """日別ファイルに馬柱(別ファイル)を戻す"""
    day = load(day_path(d), {"date": d, "races": {}})
    try:
        with gzip.open(past_path(d), "rt", encoding="utf-8") as f:
            past = json.load(f)
    except Exception:
        past = {}
    for rid, rc in day["races"].items():
        pm = past.get(rid) or {}
        for h in rc.get("horses") or []:
            if "past" not in h and str(h["umaban"]) in pm:
                h["past"] = pm[str(h["umaban"])]
    return day


def save_day(d, day):
    """馬柱は別ファイル(gz)へ。アプリが読む日別ファイルは軽くしておく"""
    past, slim = {}, dict(day, races={})
    for rid, rc in day["races"].items():
        r2 = dict(rc)
        if "horses" in rc:
            r2["horses"] = []
            for h in rc["horses"]:
                h2 = dict(h)
                runs = h2.pop("past", None)
                if runs is not None:
                    past.setdefault(rid, {})[str(h["umaban"])] = runs
                r2["horses"].append(h2)
        slim["races"][rid] = r2
    save(day_path(d), slim)
    if past:
        os.makedirs(os.path.dirname(past_path(d)), exist_ok=True)
        tmp = past_path(d) + ".tmp"
        with gzip.GzipFile(tmp, "wb", mtime=0) as f:      # 中身が同じなら同じバイト列(差分を出さない)
            f.write(json.dumps(past, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode())
        os.replace(tmp, past_path(d))
    return slim


def start_dt(d, hhmm):
    if not hhmm:
        return None
    return datetime.strptime(d + hhmm, "%Y%m%d%H:%M").replace(tzinfo=JST)


def minutes_since(iso, now):
    if not iso:
        return 1e9
    return (now - datetime.fromisoformat(iso)).total_seconds() / 60


_WF = {}
_WF_LOCK = threading.Lock()


def past_probs(rid, d):
    """過去の日の予想に使う確率。先の結果を知ったモデルで過去の成績をよく見せないため、
    1) その月より前だけで学んだモデル(keiba/model_wf.json.gz)があればそれ
    2) 今のモデルが学んだ期間より後の日なら今のモデル(None を返すと predict が使う)
    3) どちらでもなければ手作りの評価(False)"""
    with _WF_LOCK:                      # 並列に呼ばれるので、読み終わるまで他を待たせる
        if "end" not in _WF:
            try:
                with gzip.open(os.path.join(OUT, "model_wf.json.gz"), "rt", encoding="utf-8") as f:
                    _WF["wf"] = json.load(f)["probs"]
            except (OSError, ValueError, KeyError):
                _WF["wf"] = {}
            try:
                _WF["end"] = json.load(open(KM.META_FILE, encoding="utf-8")).get("data_end", "")
            except (OSError, ValueError):
                _WF["end"] = ""
    pw = _WF["wf"].get(rid)
    if pw:
        return {int(u): v for u, v in pw.items()}
    if _WF["end"] and d > _WF["end"]:
        return None
    return False


def refetch_past(d, now):
    """その日のレースの馬柱だけを今の読み方で取り直す(予想・結果はそのまま)"""
    day = load_day(d)
    iso_d = d[:4] + "-" + d[4:6] + "-" + d[6:]

    def one(rid):
        rc = day["races"][rid]
        if (not rc.get("horses") or rc.get("past_ver") == PAST_VER or venue_of(rid) == "帯広"
                or not target(rid)):
            return 0
        html = get(SITE[center_of(rid)] + "/race/shutuba_past.html", {"race_id": rid})
        if not html:
            return 0
        past = parse_past(html)
        if not past:
            return 0
        for h in rc["horses"]:
            h["past"] = [r for r in past.get(h["umaban"], []) if (r.get("date") or "") < iso_d]
        rc["past_ver"] = PAST_VER
        return 1
    n = sum(pmap(one, sorted(day["races"])))
    save_day(d, day)
    left = sum(1 for r in day["races"].values() if r.get("horses") and r.get("past_ver") != PAST_VER
               and venue_of(r["id"]) != "帯広" and target(r["id"]))
    print("{} 馬柱を取り直した {} / 残り {}".format(d, n, left), flush=True)


def refetch_ped(d, now):
    """その日のレースの血統(父・母・母父)だけを馬柱から取る(予想・結果・馬柱はそのまま)"""
    day = load_day(d)

    def one(rid):
        rc = day["races"][rid]
        if not rc.get("horses") or rc.get("ped_at") or venue_of(rid) == "帯広" or not target(rid):
            return 0
        html = get(SITE[center_of(rid)] + "/race/shutuba_past.html", {"race_id": rid})
        ped = parse_ped(html) if html else None
        if not ped:
            return 0
        put_ped(rc, ped, now)
        return 1
    n = sum(pmap(one, sorted(day["races"])))
    save_day(d, day)
    left = sum(1 for r in day["races"].values() if r.get("horses") and not r.get("ped_at")
               and venue_of(r["id"]) != "帯広" and target(r["id"]))
    print("{} 血統を取った {} / 残り {}".format(d, n, left), flush=True)


def parse_result_weights(html):
    """結果ページの馬体重 -> {馬番: (体重, 増減)}。列は見出しの「馬体重」「馬番」で探す(見出しが無ければ「486(+2)」の形のセル)"""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.select_one("table.RaceTable01") or soup.select_one("#All_Result_Table")
    out = {}
    if not table:
        return out
    head = table.find("tr")
    ths = [L.nfkc(txt(th)).replace(" ", "") for th in head.find_all("th")] if head else []
    cu = next((i for i, t in enumerate(ths) if t.startswith("馬番")), 2)
    cw = next((i for i, t in enumerate(ths) if t.startswith("馬体重")), None)
    for tr in table.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) <= cu:
            continue
        um = num(L.nfkc(txt(tds[cu])))
        if not um:
            continue
        cells = [tds[cw]] if cw is not None and cw < len(tds) else tds
        for td in cells:
            m = re.fullmatch(r"(\d{3})\s*\(([+-]?\d+)\)", L.nfkc(txt(td)).replace(" ", ""))
            if m:
                out[um] = (int(m.group(1)), int(m.group(2)))
                break
    return out


def need_weight(rc):
    """出走する馬がいるのに、馬体重が1頭も入っていないレースか(取り直しても無かったレース wt_none は除く)"""
    hs = [h for h in rc.get("horses") or [] if not h.get("scratched")]
    return bool(hs) and not rc.get("wt_none") and not any(h.get("weight") for h in hs)


def put_weights(rc, wts, now):
    """取り直した馬体重 {馬番: (体重, 増減)} を、まだ体重の無い馬に入れる。入れた頭数"""
    n = 0
    for h in rc.get("horses") or []:
        if h.get("umaban") in wts and not h.get("weight"):
            h["weight"], h["wdiff"] = wts[h["umaban"]]
            n += 1
    if n:
        rc["wt_at"] = now.isoformat(timespec="seconds")
    return n


def repair_baba(now, days=10):
    """馬場が入っていない終わったレース(中央)の馬場を、出馬表を取り直して見出しから入れる(2026-12-20)。
    出馬表の見出しの形が変わって 2026-10-31〜12-20 は馬場が取れていなかった(parse_header)。直近 days 日だけ見る
    (それより前は tools/backfill_baba.py で後の馬柱から埋めた)。予想・結果はそのまま。見出しに馬場が無ければ baba_none を付けて次からは取りに行かない"""
    for k in range(days, -1, -1):
        d = (now - timedelta(days=k)).strftime("%Y%m%d")
        if not os.path.exists(day_path(d)):
            continue
        day = load_day(d)
        miss = [rid for rid, rc in sorted(day["races"].items())
                if center_of(rid) == "jra" and target(rid) and not rc.get("baba") and not rc.get("baba_none")
                and len((rc.get("result") or {}).get("order") or []) >= 3]
        if not miss:
            continue

        def one(rid):
            html = get(SITE[center_of(rid)] + "/race/shutuba.html", {"race_id": rid})
            if not html:
                return 0
            hd, rc = parse_header(BeautifulSoup(html, "html.parser"), rid), day["races"][rid]
            if not hd.get("baba"):
                rc["baba_none"] = True
                return 0
            rc["baba"], rc["baba_yoho"], rc["baba_src"] = hd["baba"], hd["baba_yoho"], "出馬表(後で)"
            return 1
        n = sum(pmap(one, miss))
        save_day(d, day)
        print("{} 馬場を入れた {} / {}".format(d, n, len(miss)), flush=True)


def refetch_weight(d, now):
    """その日の終わったレースのうち、馬体重が1頭も入っていないもの(2026-10〜12月に発走前に出馬表を取り直さなかった分)の
    馬体重だけを取る。出馬表を見て、無ければ結果ページの馬体重の列から。予想・結果・ほかの欄はそのまま(予想は当時の記録として残す)。
    両方とも取れたのに体重が無ければ wt_none を付けて、次からは取りに行かない"""
    day = load_day(d)

    def one(rid):
        rc = day["races"][rid]
        if (not need_weight(rc) or venue_of(rid) == "帯広" or not target(rid)
                or len((rc.get("result") or {}).get("order") or []) < 3):
            return 0
        site = SITE[center_of(rid)]
        html = get(site + "/race/shutuba.html", {"race_id": rid})
        wts = {h["umaban"]: (h["weight"], h["wdiff"]) for h in parse_card(html, rid)["horses"] if h.get("weight")} if html else {}
        html2 = None
        if not wts:
            html2 = get(site + "/race/result.html", {"race_id": rid})
            wts = parse_result_weights(html2) if html2 else {}
        if not wts:
            if html and html2:
                rc["wt_none"] = True
            return 0
        return int(put_weights(rc, wts, now) > 0)
    n = sum(pmap(one, sorted(day["races"])))
    save_day(d, day)
    left = sum(1 for r in day["races"].values() if need_weight(r) and venue_of(r["id"]) != "帯広" and target(r["id"])
               and len((r.get("result") or {}).get("order") or []) >= 3)
    print("{} 馬体重を取った {} / 残り {}".format(d, n, left), flush=True)


def result_partial(rc):
    """結果が全頭そろっていない(上位の数頭だけ)か。単勝の確定オッズの数で見る(競走中止の馬もオッズはある)"""
    res = rc.get("result") or {}
    if len(res.get("order") or []) < 3:
        return False
    n = sum(1 for h in rc.get("horses") or [] if not h.get("scratched"))
    return n >= 5 and sum(1 for v in (res.get("odds") or {}).values() if v) < n - 1


def take_result(rc, new):
    """取り直した結果を入れる(払戻が無ければ前のを残す)。照合もやり直す"""
    if not new or len(new["order"]) < 3:
        return False
    if not new.get("payout") and (rc.get("result") or {}).get("payout"):
        new["payout"] = rc["result"]["payout"]
    rc["result"] = new
    if rc.get("pred"):
        rc["settle"] = L.settle(rc["pred"], new)
    return True


def repair_results(now, days=REPAIR_DAYS):
    """この REPAIR_DAYS 日の、結果が全頭そろっていないレースを取り直す(1レース RESULT_TRY 回まで。ふつうの更新で毎回見る)"""
    today_s = now.strftime("%Y%m%d"); fixed = 0
    for f in sorted(glob.glob(OUT + "/days/*.json"))[-(days + 3):]:
        d = os.path.basename(f)[:8]
        if d >= today_s or d < (now - timedelta(days=days)).strftime("%Y%m%d"):
            continue
        day = load(f, None)
        todo = [rid for rid, rc in ((day or {}).get("races") or {}).items()
                if result_partial(rc) and rc.get("result_try", 0) < RESULT_TRY and venue_of(rid) != "帯広" and target(rid)]
        if not todo:
            continue

        def one(rid):
            rc = day["races"][rid]
            html = get(SITE[center_of(rid)] + "/race/result.html", {"race_id": rid})
            if html or not net_down():          # 繋がらない回は数えない
                rc["result_try"] = rc.get("result_try", 0) + 1
            return int(take_result(rc, parse_result(html) if html else None) and not result_partial(rc))
        n = sum(pmap(one, todo))
        save_day(d, day)
        fixed += n
        print("{} 全頭そろっていない結果を取り直した {} / {}".format(d, n, len(todo)), flush=True)
    return fixed


def refetch_result(d, now):
    """結果(払戻)を今の読み方で取り直す。馬単・複勝の払戻が無い・全頭そろっていない日に使う(予想はそのまま、照合はやり直す)。
    複勝は 2026 年の途中まで払戻を残していなかった(2026-11-27 に取り直す)"""
    day = load_day(d)

    def one(rid):
        rc = day["races"][rid]
        res = rc.get("result") or {}
        if not res or ({"馬単", "複勝"} <= set(res.get("payout") or {}) and not result_partial(rc)) or venue_of(rid) == "帯広" or not target(rid):
            return 0
        html = get(SITE[center_of(rid)] + "/race/result.html", {"race_id": rid})
        new = parse_result(html) if html else None
        if not new or len(new["order"]) < 3 or not new["payout"]:
            return 0
        rc["result"] = new
        if rc.get("pred"):
            rc["settle"] = L.settle(rc["pred"], new)
        return 1
    n = sum(pmap(one, sorted(day["races"])))
    save_day(d, day)
    left = sum(1 for r in day["races"].values() if r.get("result") and "馬単" not in (r["result"].get("payout") or {})
               and venue_of(r["id"]) != "帯広" and target(r["id"]))
    print("{} 結果を取り直した {} / 残り {}".format(d, n, left), flush=True)


def refetch_odds(d, now):
    """ワイドの確定オッズ(wide_final)を取る。過去の日の期待値を確かめるため(予想・結果はそのまま)"""
    day = load_day(d)

    def one(rid):
        rc = day["races"][rid]
        if center_of(rid) != "jra" or not rc.get("result") or rc.get("wide_final"):
            return 0
        wf = fetch_wide_odds(rid)
        if not wf:
            return 0
        rc["wide_final"] = wf
        return 1
    n = sum(pmap(one, sorted(day["races"])))
    if n:
        save_day(d, day)
    left = sum(1 for r in day["races"].values() if center_of(r["id"]) == "jra" and r.get("result") and not r.get("wide_final"))
    print("{} ワイドの確定オッズ {} / 残り {}".format(d, n, left), flush=True)


def refetch_trio_pairs(d, now):
    """3連複の確定オッズから、2頭の組ごとの強さ(trio_pair_final)を取る。ワイドの確定オッズとのずれを確かめるため(予想・結果はそのまま)"""
    day = load_day(d)

    def one(rid):
        rc = day["races"][rid]
        if center_of(rid) != "jra" or not rc.get("result") or rc.get("trio_pair_final"):
            return 0
        tp = trio_pair_sums(fetch_trio_all(rid))
        if not tp:
            return 0
        rc["trio_pair_final"] = tp
        return 1
    n = sum(pmap(one, sorted(day["races"])))
    if n:
        save_day(d, day)
    left = sum(1 for r in day["races"].values() if center_of(r["id"]) == "jra" and r.get("result") and not r.get("trio_pair_final"))
    print("{} 3連複の組ごとの強さ {} / 残り {}".format(d, n, left), flush=True)


TRIO_FINAL_P1 = 0.70     # 3連複の確定オッズを取るのは、◎の確率がこれ以上のレースだけ(オッズで絞る買い方を確かめるため)


def trio_target(rc):
    """3連複◎-○-x の確定オッズ(trio_final)を取るレースか。(◎, ○) か None"""
    p = rc.get("pred") or {}
    if center_of(rc["id"]) != "jra" or not rc.get("result") or rc.get("trio_final") or not p.get("model"):
        return None
    h, t = p.get("honmei"), p.get("taikou")
    p1 = next((x.get("p3") or 0 for x in p.get("horses") or [] if x["umaban"] == h), 0)
    return (h, t) if h and t and p1 >= TRIO_FINAL_P1 else None


def refetch_trio(d, now):
    """3連複◎-○-x の確定オッズ(trio_final)を取る。3連複のオッズで絞る買い方を確かめるため(予想・結果はそのまま)"""
    day = load_day(d)

    def one(rid):
        pair = trio_target(day["races"][rid])
        if not pair:
            return 0
        to = fetch_trio_odds(rid, pair)
        if not to:
            return 0
        day["races"][rid]["trio_final"] = to
        return 1
    n = sum(pmap(one, sorted(day["races"])))
    if n:
        save_day(d, day)
    left = sum(1 for r in day["races"].values() if trio_target(r))
    print("{} 3連複の確定オッズ {} / 残り {}".format(d, n, left), flush=True)


def final_rno(races):
    """その日の対象のレースの最終レースの番号(高知の最終レースのアプリで使う)"""
    return max([r.get("rno") or 0 for r in races.values() if target(r["id"])] or [0])


def apply_final(rc, races):
    """高知の最終レースなら、最終レース用の確率と印に置き換える(keiba_final。式は OUT/final_model.json。
    当日は出馬表のオッズ、過去の日は確定オッズ。オッズが無ければそのまま)"""
    if not rc.get("pred") or rc.get("rno") != final_rno(races):
        return
    model = FINAL.load(OUT)
    if not model:
        return
    odds = {h["umaban"]: h.get("odds") for h in rc.get("horses") or [] if h.get("odds")}
    res_odds = (rc.get("result") or {}).get("odds") or {}
    if rc["pred"].get("src") == "backfill" and res_odds:
        odds = {int(u): v for u, v in res_odds.items() if v}
    FINAL.apply(rc, rc["pred"], model, odds)


def predict_past(rc, d, today):
    pr = past_probs(rc["id"], d)
    if pr is False:
        return L.predict(rc, today, use_model=False)
    return L.predict(rc, today, probs=pr)


def has_picks(rc):
    """買い目か候補があるレースか(前の更新の予想とオッズで見る)。モデル・後押しの買い目・1番人気の単勝(候補)・押と狙の馬連(候補)。
    アプリの hasPicks と同じ(3連複の期待値の候補は発走30分以内だけなので、見なくてよい)"""
    import keiba_cand as C
    import keiba_nerai as N
    import keiba_push as PU
    p = rc.get("pred") or {}
    if p.get("verdict") in ("A", "B"):
        return True
    hs = p.get("horses") or []
    pw, p2 = {h["umaban"]: h.get("push") for h in hs}, {h["umaban"]: h.get("push2") for h in hs}
    od = {h["umaban"]: h.get("odds") for h in rc.get("horses") or [] if not h.get("scratched")}
    cuts = (PU.load() or {}).get("cuts") or {}
    win, pair, nc = cuts.get("win_top") or {}, cuts.get("pair_top") or {}, ((N.load(N.APP_FILE) or {}).get("cuts") or {}).get("hi")
    return bool(L.oshi2_picks(pw, p2, od, win.get(L.OSHI2["fav_q"]), pair.get(L.OSHI2["x_q"]))
                or L.favp_pick(pw, p2, od, win.get(L.FAVP["w_q"]), pair.get(L.FAVP["x_q"]))
                or C.race_picks(rc, False, pair.get(C.CAND["x_q"]), nc)[1])


def use_jra(rc, st, now):
    """オッズを JRA公式から取るレースか(中央・発走前・その日のレース)。発走60分以内は全部、それより先は買い目か候補があるレースだけ(2026-12-26〜)。
    一度 JRA公式から取ったレースは、買い目が消えてもそのまま(取り先が行ったり来たりすると、買い目が出たり消えたりする)"""
    if st is None or rc.get("center") != "jra":
        return False
    return J.near(st, now) or (now < st and st.date() == now.date() and (rc.get("odds_by") == "JRA" or has_picks(rc)))


def run_day(d, now, backfill=False):
    """1日分を進める。
    ふつう(当日) … 発走前は出馬表・馬柱・オッズを取って予想を作り直し、発走後は固定して結果を照合
    backfill(過去の日) … 予想の無いレースは、その日の出馬表と馬柱(そのレースより前の走)で予想を作る。
                         人気は結果ページの確定人気。記録には「再現」と印を付けて当日の予想と分ける"""
    day = load_day(d)
    races = day["races"]
    if not races or minutes_since(day.get("list_at"), now) > (10 ** 8 if backfill else 180):
        ids = race_ids(d)
        print("{} レース一覧 {}".format(d, "取れない" if ids is None else "{}件".format(len(ids))))
        if ids is not None:
            day["list_at"] = now.isoformat(timespec="seconds")
        for rid in ids or []:
            races.setdefault(rid, {"id": rid})
    today = datetime.strptime(d, "%Y%m%d").date()
    iso_d = today.isoformat()

    def one(rid):
        """1レース分(レースごとに独立しているので並列に回せる)"""
        rc = races[rid]
        if venue_of(rid) == "帯広" or not target(rid):
            return
        st = start_dt(d, rc.get("start"))
        started = st is not None and now >= st
        site = SITE[center_of(rid)]
        need_pred = not started or (backfill and not rc.get("pred"))
        # 出馬表(馬場・取消・馬体重は朝から変わるので発走前は取り直す)
        no_wt = (st is not None and st - now <= timedelta(minutes=WEIGHT_WAIT)
                 and not any(h.get("weight") for h in rc.get("horses") or []))
        if need_pred and (not rc.get("horses") or
                          (not started and (no_wt or minutes_since(rc.get("card_at"), now) > CARD_REFRESH))):
            html = get(site + "/race/shutuba.html", {"race_id": rid})
            if html:
                new = parse_card(html, rid)
                if new["horses"]:
                    carry_over(rc.get("horses"), new["horses"])
                    rc.update(new)
                    rc["card_at"] = now.isoformat(timespec="seconds")
                    st = start_dt(d, rc.get("start"))
                    started = st is not None and now >= st
        if not rc.get("horses"):
            return
        # 馬柱(過去5走)は1回だけ。そのレースより前の走だけを使う。血統(父・母・母父)も同じページから(無ければ1回だけ取り直す)
        if need_pred and (rc.get("past_ver") != PAST_VER or not rc.get("ped_at")):
            html = get(site + "/race/shutuba_past.html", {"race_id": rid})
            if html:
                past = parse_past(html)
                for h in rc["horses"]:
                    h["past"] = [r for r in past.get(h["umaban"], []) if (r.get("date") or "") < iso_d]
                if past:
                    rc["past_at"] = now.isoformat(timespec="seconds")
                    rc["past_ver"] = PAST_VER
                    put_ped(rc, parse_ped(html), now)
        # オッズ(人気)。予想には使わず、最後に照らすだけ
        near = st is not None and st - now <= timedelta(minutes=ODDS_NEAR[0])
        if not started and not backfill and minutes_since(rc.get("odds_at"), now) > (ODDS_NEAR[1] if near else ODDS_REFRESH):
            ODDS_TIME.pop(rid, None)
            # 発走60分以内と、買い目か候補があるレースは JRA公式から(2026-12-26〜。netkeiba は何十分も古いことがある)。取れなければ netkeiba
            jo = JRA.odds(rid, d, datetime.now(JST)) if use_jra(rc, st, now) else None
            # JRA公式が取れず、netkeiba の数字が前に JRA公式から取った分より古ければ、前の分のまま
            keep = False
            if not jo and rc.get("odds_by") == "JRA" and rc.get("odds_time"):
                fetch_wide_odds(rid)
                keep = (ODDS_TIME.get(rid) or "") <= rc["odds_time"]
            od = jo["win"] if jo else {} if keep else fetch_odds(rid)
            if od:
                for h in rc["horses"]:
                    if h["umaban"] in od:
                        h["odds"], h["ninki"] = od[h["umaban"]]
                rc["odds_at"] = now.isoformat(timespec="seconds")
                wo = jo["wide"] if jo else fetch_wide_odds(rid)
                if wo:
                    rc["wide_odds"] = wo
            # 3連複の全部の組のオッズ(中央)。2頭の組ごとの強さを残す(発走前のワイドのオッズとのずれを後で確かめる)。
            # 単勝より先に前日発売のオッズが出ていることがあるので、単勝が取れなくても取る
            ta = jo["trio"] if jo else {} if keep else fetch_trio_all(rid)
            if ta:
                tp = trio_pair_sums(ta)
                if tp:
                    rc["trio_pair"] = tp
                    rc["trio_pair_at"] = now.isoformat(timespec="seconds")
                # 買うレースは3連複◎-○-x のオッズも(前の更新の予想の◎○で。買い目のオッズとしてアプリに出す)
                p0 = rc.get("pred") or {}
                if p0.get("verdict") in ("A", "B") and p0.get("honmei") and p0.get("taikou"):
                    pair = {p0["honmei"], p0["taikou"]}
                    to = {k: v for k, v in ta.items() if pair <= {int(x) for x in k.split("-")}}
                    if to:
                        rc["trio_odds"] = to
            if (od or ta) and center_of(rid) == "jra":
                rc["odds_time"] = jo["time"] if jo else ODDS_TIME.get(rid)          # 取った時刻(odds_at)ではなく、いつのオッズか
                rc["odds_by"] = "JRA" if jo else "netkeiba"
                rc.pop("odds_src", None)
        # 結果(全頭そろっていなければ、更新のたびに RESULT_TRY 回まで取り直す)
        again = rc.get("result") and result_partial(rc) and rc.get("result_try", 0) < RESULT_TRY
        if st and now >= st + timedelta(minutes=RESULT_AFTER) and (not rc.get("result") or again):
            html = get(site + "/race/result.html", {"race_id": rid})
            if again and (html or not net_down()):     # 繋がらない回は数えない
                rc["result_try"] = rc.get("result_try", 0) + 1
            res = parse_result(html) if html else None
            if res and len(res["order"]) >= 3 and (not again or len(res.get("odds") or {}) >= len((rc["result"].get("odds") or {}))):
                if not res.get("payout") and (rc.get("result") or {}).get("payout"):
                    res["payout"] = rc["result"]["payout"]
                rc["result"] = res
                if not rc.get("wide_final"):
                    wf = fetch_wide_odds(rid)            # ワイドの確定オッズ(期待値を後で確かめるため)
                    if wf:
                        rc["wide_final"] = wf
                if not rc.get("trio_pair_final"):
                    tp = trio_pair_sums(fetch_trio_all(rid))      # 3連複の確定オッズから、組ごとの強さ
                    if tp:
                        rc["trio_pair_final"] = tp

    def two(rid):
        """予想。当日は発走後に固定。過去の日は予想が無いときだけ作る(人気は確定人気)"""
        rc = races[rid]
        if venue_of(rid) == "帯広" or not target(rid) or not rc.get("horses"):
            return
        st = start_dt(d, rc.get("start"))
        started = st is not None and now >= st
        if not started and not backfill and rc.get("past_at"):
            rc["pred"] = L.predict(rc, today)
            rc["pred"]["src"] = "live"
            apply_final(rc, races)
            rc["pred_at"] = now.isoformat(timespec="seconds")
        elif backfill and not rc.get("pred") and rc.get("past_at"):
            res = rc.get("result") or {}
            for h in rc["horses"]:
                u = str(h["umaban"])
                if not h.get("ninki") and u in (res.get("ninki") or {}):
                    h["ninki"] = res["ninki"][u]
                    h["odds"] = (res.get("odds") or {}).get(u)
            rc["pred"] = predict_past(rc, d, today)
            rc["pred"]["src"] = "backfill"
            apply_final(rc, races)
            rc["pred_at"] = now.isoformat(timespec="seconds")
        if rc.get("result") and rc.get("pred"):
            rc["settle"] = L.settle(rc["pred"], rc["result"])

    pmap(one, sorted(races, key=lambda k: (races[k].get("start") or "", k)))      # 発走が近い順(JRA公式は1つずつ取るので、近いレースを先に)
    if not backfill:
        merge_pc_odds(d, day)             # PC が取った発走前のオッズ(あれば。この更新より新しい分だけ)
    # 馬場差の表に無い日(前回の学習より後の日)を、この日の全レースの馬柱から足してから予想する
    SP.extend(SP.load(), [r for rc in races.values() for h in rc.get("horses") or [] for r in h.get("past") or []],
              KM.center_of)
    pmap(two, sorted(races))
    if backfill:
        # 結果が取れないレース(中止・取得失敗)は2回試したらあきらめる
        todo = []
        for r in races.values():
            if venue_of(r["id"]) == "帯広" or not target(r["id"]) or r.get("result"):
                continue
            if not net_down():                  # 繋がらない回は数えない
                r["tries"] = r.get("tries", 0) + 1
            if r.get("tries", 0) < 2:
                todo.append(r["id"])
        # 開催の無い日(一覧は取れて対象のレースが0件)も済みにする
        day["complete"] = (bool(races) or bool(day.get("list_at"))) and not todo
    day["updated"] = now.isoformat(timespec="seconds")
    return save_day(d, day)


# ---------------------------------------------------------------- 収支と分析(規則 30)
def dist_band(dd):
    if not dd:
        return "?"
    return "〜1400m" if dd <= 1400 else ("1500〜1800m" if dd <= 1800 else "1900m〜")


def field_band(n):
    return "〜10頭" if (n or 0) <= 10 else ("11〜14頭" if n <= 14 else "15頭〜")


def g12_band(g):
    """◎と○の確率の差(買う基準は15%以上)"""
    return "?" if g is None else "〜15%" if g < 0.15 else "15〜25%" if g < 0.25 else "25〜40%" if g < 0.40 else "40%〜"


def bet_key(b):
    return b["type"] + ("(◎飛び保険)" if "飛" in b["role"] else "")


def alt_bets(p, res):
    """同じ◎○で、買い方を変えて1点100円で買っていたらの払戻(参考)。払戻表にその券種が無ければ None
    3連複 ◎-○-▲(中央の今の買い方。▲は相手の1頭目) / ワイド ◎-○ / 馬連 ◎-○ / 馬単 ◎→○ / 単勝 ◎"""
    pay = res.get("payout") or {}
    h, t = p.get("honmei"), p.get("taikou")
    if not h or not t:
        return {}
    pair = "-".join(str(x) for x in sorted((h, t)))
    keys = {"ワイド": pair, "馬連": pair, "馬単": "{}-{}".format(h, t), "単勝": str(h)}
    a = (p.get("aite") or [None])[0]
    if a:
        keys["3連複"] = "-".join(str(x) for x in sorted((h, t, a)))
    return {typ: ((pay.get(typ) or {}).get(k, 0) * L.UNIT // 100 if typ in pay else None) for typ, k in keys.items()}


# アプリの収支に出す最初の日。これより前の日は学習用に取り込んだもの(モデルの月ごとの確率が無い)
HISTORY_FROM = "20240101"


PC_SNAP = "https://raw.githubusercontent.com/honda1986/keeeiba-app/odds-live/snap/{}.json"


def apply_pc_odds(d, day, snap):
    """PC が取った発走前のオッズ(pc/odds.js が odds-live ブランチの snap/日付.json に置く)を、その日のレースに入れる。
    レースごとに、PC の分が手元の分(この更新が取った分)より新しく、発走より前に取ったものなら入れ替える。入れ替えた数を返す。
    GitHub の時刻指定が遅れてこの更新が発走に間に合わなくても、発走前のオッズが記録に残る(pc/README.md)"""
    n = 0
    for rid, s in ((snap or {}).get("races") or {}).items():
        rc = (day.get("races") or {}).get(rid)
        st = start_dt(d, rc.get("start")) if rc else None
        try:
            at = datetime.fromisoformat(s.get("at") or "")
            cur = datetime.fromisoformat(rc.get("trio_pair_at") or rc.get("odds_at") or "2000-01-01T00:00:00+09:00") if rc else None
            # 何時のオッズかが両方分かれば、それで比べる(取った時刻が新しくても、中身は古いことがある)
            older = datetime.fromisoformat(s["off"]) <= datetime.fromisoformat(rc["odds_time"]) if rc and s.get("off") and rc.get("odds_time") else at <= cur if rc else True
        except (ValueError, AttributeError):
            continue
        if not rc or center_of(rid) != "jra" or st is None or at > st or older or not s.get("wide") or not s.get("tp"):
            continue
        for h in rc.get("horses") or []:
            o = (s.get("odds") or {}).get(str(h.get("umaban")))
            if o:
                h["odds"], h["ninki"] = o[0], o[1]
        rc["wide_odds"], rc["trio_pair"] = s["wide"], s["tp"]
        rc["trio_pair_at"] = rc["odds_at"] = s["at"]
        rc["odds_src"] = "PC"
        rc["odds_time"], rc["odds_by"] = s.get("off"), s.get("by") or "netkeiba"
        if s.get("trio"):
            rc["trio_odds"] = s["trio"]
        n += 1
    return n


def merge_pc_odds(d, day):
    """その日の PC のオッズを取って入れる(中央だけ。無ければ何もしない)"""
    if "jra" not in CENTERS:
        return 0
    snap = get(PC_SNAP.format(d), as_json=True)
    if not snap or snap.get("date") != d:
        return 0
    n = apply_pc_odds(d, day, snap)
    if n:
        print("PC の発走前のオッズを入れた", n, "レース")
    return n


def pre_fresh(d, rc):
    """発走前の組の強さ(trio_pair)が、発走の L.PRE["fresh"] 分前より後に取ったものか(アプリの preFresh と同じ)"""
    st = start_dt(d, rc.get("start"))
    try:
        at = datetime.fromisoformat(rc.get("trio_pair_at") or "")
    except ValueError:
        return False
    return st is not None and 0 <= (st - at).total_seconds() / 60 <= L.PRE["fresh"]


PUSH_FROM = "20261115"        # 予想に後押し(push・push2)が入り始めた日


def oshi2_history(pre=False):
    """後押しの買い目(2026-11-28〜。L.oshi2_picks: 1番人気の後押しが弱いレースで、後押し〈2頭とも3着内の式〉が上5%の馬 × 2番人気 の
    馬連とワイド。2026-12-07 から、足す相手〈x と組んだ2頭とも3着内の式の確率がいちばん高い馬〉のワイドも)の日ごとの成績
    [日付, 頭数, 馬連の的中, 馬連の払戻, ワイドの的中, ワイドの払戻, 足したワイドの点数, 的中, 払戻,
    後押しの馬〈x〉の単勝の的中, 払戻](点数は 頭数×2 + 足したワイドの点数。単勝は買い目ではなく「単勝で買っていたら」の目安で、点数 = 頭数)。
    PUSH_FROM より前の日は push_model.json の days2(その年を除いて作った式で再現)、PUSH_FROM からは予想に入っている push・push2 で数える。
    人気と20倍以下は確定オッズ(pre なら発走前に最後に取ったオッズ。PUSH_FROM からの日だけ)で決める。
    足す相手の組の確率(keiba_push.pair_probs)も同じ: 確定オッズ(単勝・3連複の組の強さ trio_pair_final・ワイド wide_final)、
    pre なら発走前に取ったオッズ(keiba_push.race_pair_probs)"""
    import keiba_push as PU
    m = PU.load()
    cuts = (m or {}).get("cuts") or {}
    fcut, xcut = (cuts.get("win_top") or {}).get(L.OSHI2["fav_q"]), (cuts.get("pair_top") or {}).get(L.OSHI2["x_q"])
    if not m or fcut is None or xcut is None or "jra" not in CENTERS:
        return []
    out = [] if pre else [r for r in m.get("days2") or [] if r[0] < PUSH_FROM]
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < PUSH_FROM:
            continue
        day = load(f, None)
        row = [(day or {}).get("date")] + [0] * 10
        for rid, rc in ((day or {}).get("races") or {}).items():
            res = rc.get("result") or {}
            if center_of(rid) != "jra" or not target(rid) or len(res.get("order") or []) < 3:
                continue
            hs = (rc.get("pred") or {}).get("horses") or []
            pw = {h["umaban"]: h.get("push") for h in hs}; p2 = {h["umaban"]: h.get("push2") for h in hs}
            gone = {h["umaban"] for h in rc.get("horses") or [] if h.get("scratched")}
            pay = res.get("payout") or {}
            od = res.get("odds") if not (pre or result_partial(rc)) else {h["umaban"]: h.get("odds") for h in rc.get("horses") or [] if not h.get("scratched")}
            if not L.oshi2_picks(pw, p2, od, fcut, xcut):
                continue
            pp = oshi2_pair_probs(rc, od, gone, p2, m, pre)
            for pk in L.oshi2_picks(pw, p2, od, fcut, xcut, pp):
                if pk["u"] in gone or pk["mate"] in gone:
                    continue
                key = "-".join(str(x) for x in sorted((pk["u"], pk["mate"])))
                vu, vw = (pay.get("馬連") or {}).get(key, 0), (pay.get("ワイド") or {}).get(key, 0)
                row[1] += 1; row[2] += vu > 0; row[3] += vu; row[4] += vw > 0; row[5] += vw
                vt = (pay.get("単勝") or {}).get(str(pk["u"]), 0)
                row[9] += vt > 0; row[10] += vt
                if pk["mate2"] is not None:
                    v2 = (pay.get("ワイド") or {}).get("-".join(str(x) for x in sorted((pk["u"], pk["mate2"]))), 0)
                    row[6] += 1; row[7] += v2 > 0; row[8] += v2
        if row[1]:
            out.append(row)
    return out


def favp_history(pre=False):
    """1番人気に押があるときの1番人気の単勝(2026-12-21〜。候補。L.favp_pick)の日ごとの成績 [日付, 点数, 的中, 払戻(100円あたりの合計)]。
    PUSH_FROM より前の日は push_model.json の days_fav(その年を除いて作った式で再現。tools/train_push.py)、PUSH_FROM からは予想に入っている push・push2。
    1番人気は確定オッズ(全頭そろっていなければ発走前のオッズ。pre なら発走前に最後に取ったオッズ。PUSH_FROM からの日だけ)。
    境目は push_model.json の cuts(アプリの「押」のマークと同じ)"""
    import keiba_push as PU
    m = PU.load()
    cuts = (m or {}).get("cuts") or {}
    wcut, xcut = (cuts.get("win_top") or {}).get(L.FAVP["w_q"]), (cuts.get("pair_top") or {}).get(L.FAVP["x_q"])
    if not m or wcut is None or xcut is None or "jra" not in CENTERS:
        return []
    out = [] if pre else [r for r in m.get("days_fav") or [] if r[0] < PUSH_FROM]
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < PUSH_FROM:
            continue
        day = load(f, None)
        row = [(day or {}).get("date"), 0, 0, 0]
        for rid, rc in ((day or {}).get("races") or {}).items():
            res = rc.get("result") or {}
            tan = (res.get("payout") or {}).get("単勝")
            if center_of(rid) != "jra" or not target(rid) or len(res.get("order") or []) < 3 or not tan:
                continue
            hs = (rc.get("pred") or {}).get("horses") or []
            pw = {h["umaban"]: h.get("push") for h in hs}; p2 = {h["umaban"]: h.get("push2") for h in hs}
            od = res.get("odds") if not (pre or result_partial(rc)) else {h["umaban"]: h.get("odds") for h in rc.get("horses") or [] if not h.get("scratched")}
            pk = L.favp_pick(pw, p2, od, wcut, xcut)
            if not pk or pk["u"] in {h["umaban"] for h in rc.get("horses") or [] if h.get("scratched")}:
                continue
            v = tan.get(str(pk["u"]), 0)
            row[1] += 1; row[2] += v > 0; row[3] += v
        if row[1]:
            out.append(row)
    return out


def oshi2_pair_probs(rc, od, gone, p2, model, pre=False):
    """後押しの買い目の足す相手を決める組の確率(keiba_push.pair_probs)。終わったレースは確定オッズ(od・trio_pair_final・wide_final)、
    pre なら発走前に取ったオッズ(単勝・trio_pair・wide_odds)。取消の馬は除く。アプリの oshi2PairProbs と同じ"""
    import keiba_push as PU
    if pre:
        return PU.race_pair_probs(rc, model=model)
    hs = [(int(u), o) for u, o in (od or {}).items() if int(u) not in gone]
    return PU.pair_probs(hs, rc.get("trio_pair_final") or {}, rc.get("wide_final") or {}, p2, model)


def oshi_history(pre=False):
    """前の後押しの買い目(2026-11-15〜11-27。今は oshi2_history。history.json には入れない)(馬連: 後押しが上5%の馬 × 1番人気。L.oshi_picks)の日ごとの成績 [日付, 点数, 的中, 払戻(100円あたりの合計)]。
    PUSH_FROM より前の日は keiba/push_model.json の days(その年を除いて作った式で再現したもの。tools/train_push.py)、
    PUSH_FROM からは予想に入っている後押し(push)で数える。どちらも人気と単勝20倍以下は確定オッズで決める。
    pre なら、人気と20倍以下を発走前に最後に取ったオッズ(日別ファイルの horses の odds。PC が取った分も入る)で決める
    (実際に買える買い目の成績。2026-11-27〜。PUSH_FROM からの日だけ)"""
    import keiba_push as PU
    m = PU.load()
    if not m or "jra" not in CENTERS:
        return []
    out = [] if pre else [r for r in m.get("days") or [] if r[0] < PUSH_FROM]
    cut = ((m.get("cuts") or {}).get("win_top") or {}).get(L.OSHI["q"])
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < PUSH_FROM:
            continue
        day = load(f, None)
        row = [(day or {}).get("date"), 0, 0, 0]
        for rid, rc in ((day or {}).get("races") or {}).items():
            res = rc.get("result") or {}
            if center_of(rid) != "jra" or not target(rid) or len(res.get("order") or []) < 3:
                continue
            push = {h["umaban"]: h.get("push") for h in (rc.get("pred") or {}).get("horses") or []}
            gone = {h["umaban"] for h in rc.get("horses") or [] if h.get("scratched")}
            pay = (res.get("payout") or {}).get("馬連") or {}
            # 人気は確定オッズで決める。確定オッズが全頭そろっていない(取り直し待ち)ときと pre のときは、発走前のオッズで
            od = res.get("odds") if not (pre or result_partial(rc)) else {h["umaban"]: h.get("odds") for h in rc.get("horses") or [] if not h.get("scratched")}
            for pk in L.oshi_picks(push, od, cut):
                if pk["u"] in gone or pk["fav"] in gone:
                    continue
                v = pay.get("-".join(str(x) for x in sorted((pk["u"], pk["fav"]))), 0)
                row[1] += 1; row[2] += v > 0; row[3] += v
        if row[1]:
            out.append(row)
    return out


NERAI_FROM = "20261223"       # 予想に狙い目(nr)が入り始めた日


def nerai_history(pre=False):
    """狙い目(keiba_nerai.py。後押しとは別の式)の印が付いた馬を単勝・複勝で買ったときの日ごとの成績。
    [日付, 強い馬の数, 1着, 単勝の払戻, 3着内, 複勝の払戻, 弱い馬の数, 1着, 単勝の払戻](払戻は100円あたりの合計)。
    NERAI_FROM より前の日は nerai_model.json の days(その年を除いて作った式で再現。tools/train_nerai.py)、NERAI_FROM からは予想に入っている nr。
    20倍以下は確定オッズ(pre なら発走前に最後に取ったオッズ。NERAI_FROM からの日だけ)で決める。境目は nerai_model.json の cuts(アプリの「狙」と同じ)"""
    import keiba_nerai as N
    m = N.load(N.APP_FILE)
    if not m or "jra" not in CENTERS:
        return []
    out = [] if pre else [r for r in m.get("days") or [] if r[0] < NERAI_FROM]
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < NERAI_FROM:
            continue
        day = load(f, None)
        row = [(day or {}).get("date")] + [0] * 8
        for rid, rc in ((day or {}).get("races") or {}).items():
            res = rc.get("result") or {}
            order, pay = res.get("order") or [], res.get("payout") or {}
            if center_of(rid) != "jra" or not target(rid) or len(order) < 3 or not pay.get("単勝") or not pay.get("複勝"):
                continue
            gone = {h["umaban"] for h in rc.get("horses") or [] if h.get("scratched")}
            od = res.get("odds") if not (pre or result_partial(rc)) else {h["umaban"]: h.get("odds") for h in rc.get("horses") or []}
            od = {int(u): o for u, o in (od or {}).items()}
            for h in (rc.get("pred") or {}).get("horses") or []:
                u = h["umaban"]
                lv = 0 if u in gone else N.level(h.get("nr"), od.get(u), m.get("cuts"))
                if lv:
                    k = 1 if lv == 1 else 6
                    row[k] += 1; row[k + 1] += order[0] == u; row[k + 2] += pay["単勝"].get(str(u), 0)
                    if lv == 1:
                        row[4] += u in order[:3]; row[5] += pay["複勝"].get(str(u), 0)
        if row[1] or row[6]:
            out.append(row)
    return out


def cand_history():
    """候補の買い目(keiba_cand.py。2026-12-23〜。記録を取る段階)の日ごとの成績 [日付, 3連複の点数, 的中, 払戻, 馬連の点数, 的中, 払戻](払戻は100円あたりの合計)。
    NERAI_FROM より前の日は cand_model.json の days(その年を除いて作った式・確定オッズで再現。tools/train_cand.py)、
    NERAI_FROM からは、予想に入っている後押し・狙い目と、発走前に最後に取ったオッズで選んだ分(実際に買える買い目。3連複は発走の30分前より後のオッズだけ)。アプリの candOf と同じ"""
    import keiba_cand as C
    import keiba_nerai as N
    import keiba_push as PU
    m, pm, nm = C.load(), PU.load(), N.load(N.APP_FILE)
    if not m or "jra" not in CENTERS:
        return []
    out = [r for r in m.get("days") or [] if r[0] < NERAI_FROM]
    xc, nc = (((pm or {}).get("cuts") or {}).get("pair_top") or {}).get(C.CAND["x_q"]), ((nm or {}).get("cuts") or {}).get("hi")
    nl = ((nm or {}).get("cuts") or {}).get("lo")
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < NERAI_FROM:
            continue
        day = load(f, None)
        row = [(day or {}).get("date")] + [0] * 6
        for rid, rc in ((day or {}).get("races") or {}).items():
            res = rc.get("result") or {}
            if center_of(rid) != "jra" or not target(rid) or len(res.get("order") or []) < 3:
                continue
            for j, vs in enumerate(C.pays(rc, *C.race_picks(rc, pre_fresh(day["date"], rc), xc, nc, m, nl))):
                row[1 + 3 * j] += len(vs); row[2 + 3 * j] += sum(v > 0 for v in vs); row[3 + 3 * j] += sum(vs)
        if row[1] or row[4]:
            out.append(row)
    return out


def push_history():
    """モデルの買い目の、後押しの強さ(弱い・ふつう・強い)ごとの成績。予想に push が入った日からの記録。
    -> {"from": 最初の日, "model": [[点数, 的中, 払戻] × 3]}(払戻は100円あたり)。
    強さ = 買い目の馬の push2 の平均を、keiba/push_model.json の cuts.model で分ける(アプリの pushOf と同じ)"""
    import keiba_push as PU
    out = {"from": None, "model": [[0, 0, 0] for _ in range(3)]}
    m = PU.load()
    if not m or "jra" not in CENTERS:
        return out
    cut = (m.get("cuts") or {}).get("model")
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < PUSH_FROM:
            continue
        day = load(f, None)
        for rid, rc in ((day or {}).get("races") or {}).items():
            res = rc.get("result") or {}
            pr = rc.get("pred") or {}
            ph = {h["umaban"]: h for h in pr.get("horses") or [] if h.get("push2") is not None}
            if center_of(rid) != "jra" or not target(rid) or len(res.get("order") or []) < 3 or not ph:
                continue
            out["from"] = out["from"] or day["date"]
            stl = rc.get("settle") or {}
            us = sorted({u for b in pr.get("bets") or [] for c in b.get("combos") or [] for u in c})
            if pr.get("verdict") in ("A", "B") and stl.get("stake") and us and all(u in ph for u in us):
                lv = PU.level(sum(ph[u]["push2"] for u in us) / len(us), cut)
                if lv is not None:
                    t = out["model"][lv]
                    pay = stl.get("ret", 0) * 100 / stl["stake"]
                    t[0] += 1; t[1] += pay > 0; t[2] += pay
    return out


def build_history():
    """日別ファイルから、期間で絞れる形の成績を作る。
    days  … 日ごとの合計と、印・負けパターンの集計(アプリが期間で足し合わせる)
    races … 買ったレース1件ずつ(条件・券種ごとの投資と払戻)"""
    days, races, waku = [], [], []
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < HISTORY_FROM:
            continue
        day = load(f, None)
        if not day:
            continue
        d = day["date"]
        waku += [[d, k, *v] for k, v in WK.day_values(day.get("races", {})).items()]      # 枠の傾向(アプリの目安)
        # stats は「出どころ(live=当日 / backfill=再現)|中央/地方」ごとに分ける(アプリで絞り込む)
        row = {"date": d, "races": 0, "buy": 0, "settled": 0, "stake": 0, "ret": 0, "hit": 0,
               "src": [], "stats": {}, "races_c": {}, "buy_c": {}}
        for rid, rc in sorted(day.get("races", {}).items()):
            p = rc.get("pred")
            if not p or not target(rid):
                continue
            row["races"] += 1
            center = "中央" if rc.get("center") == "jra" else "地方"
            row["races_c"][center] = row["races_c"].get(center, 0) + 1
            src = p.get("src", "live")
            if src not in row["src"]:
                row["src"].append(src)
            order = (rc.get("result") or {}).get("order") or []
            # 印と消しの成績(見送りも含めて精度を見る)
            if len(order) >= 3:
                sx = row["stats"].setdefault(src + "|" + center, {"marks": {}, "tags": {}, "base": [0, 0]})
                for h in p.get("horses", []):
                    rk = L.rank_of(order, h["umaban"])
                    if rk is None:
                        continue
                    m = sx["marks"].setdefault(h.get("mark") or "無", [0, 0, 0])
                    m[0] += 1
                    m[1] += rk == 1
                    m[2] += rk <= 3
                    sx["base"][0] += 1
                    sx["base"][1] += rk <= 3
                    for t in {re.sub(r"\(.*?\)", "", x["t"]) for x in h["minus"] if x["p"] <= -2}:
                        tg = sx["tags"].setdefault(t, [0, 0])
                        tg[0] += 1
                        tg[1] += rk <= 3
            if p.get("verdict") == "見送り":
                continue
            row["buy"] += 1
            row["buy_c"][center] = row["buy_c"].get(center, 0) + 1
            s = rc.get("settle")
            if not s:
                continue
            row["settled"] += 1
            row["stake"] += s["stake"]
            row["ret"] += s["ret"]
            row["hit"] += 1 if s["hit"] else 0
            bt = {}
            for b in p.get("bets", []):
                x = bt.setdefault(bet_key(b), [0, 0, 0])
                x[0] += len(b["combos"]) * b["unit"]
                x[1] += b.get("ret", 0)
                x[2] += 1 if b.get("hit") else 0
            races.append({
                "date": d, "id": rid, "venue": rc.get("venue"), "rno": rc.get("rno"),
                "center": center, "src": src,
                "verdict": p["verdict"],
                "surface": {"芝": "芝", "ダ": "ダート"}.get(rc.get("surface"), "?"),
                "dist": dist_band(rc.get("dist")), "field": field_band(rc.get("n")),
                "baba": "道悪" if (rc.get("baba") or "良") in L.HEAVY else "良・稍",
                "g12": g12_band(p.get("gap12")), "pace": (p.get("pace") or {}).get("pace", "?"),
                "stake": s["stake"], "ret": s["ret"], "hit": s["hit"],
                "hr": s.get("honmei_rank"), "tr": s.get("taikou_rank"), "bets": bt,
                "alt": alt_bets(p, rc.get("result") or {})})
        days.append(row)
    hist = {"updated": datetime.now(JST).isoformat(timespec="seconds"), "unit": L.UNIT,
            "days": days, "races": races, "oshi2": oshi2_history(), "oshi2_pre": oshi2_history(pre=True), "favp": favp_history(), "favp_pre": favp_history(pre=True), "nerai": nerai_history(), "nerai_pre": nerai_history(pre=True), "cand": cand_history(), "push": push_history(), "waku": waku}
    save(OUT + "/history.json", hist)
    return hist


# ---------------------------------------------------------------- 診断(取得がおかしいとき)
def diag(d):
    """netkeiba の応答の形をログに出す。何も保存しない。"""
    def raw(url, params=None):
        try:
            r = sess().get(url, params=params, timeout=30)
            time.sleep(WAIT)
            return r.status_code, r.content
        except requests.RequestException as e:
            return type(e).__name__, b""

    def rows(html, sel="tr.HorseList", k=4):
        soup = BeautifulSoup(html, "html.parser")
        trs = soup.select(sel)
        print("   {} 行 / table {}".format(len(trs), [(" ".join(t.get("class") or []), len(t.select("tr")))
                                                    for t in soup.select("table")][:6]))
        for tr in trs[:k] + trs[-1:]:
            print("   tr.class={}".format(tr.get("class")))
            for td in tr.find_all("td")[:7]:
                print("     td.class={} | {}".format(td.get("class"), txt(td)[:70]))

    print("==== 地方の一覧", d)
    for path, prm in (("/top/race_list.html", {"kaisai_date": d}),
                      ("/top/race_list_sub.html", {"kaisai_date": d})):
        st, b = raw(SITE["nar"] + path, prm)
        t = decode(b)
        print(" {} {} {}B race_id={} kaisai_id={}".format(path, st, len(b),
              len(set(re.findall(r"race_id=(\d{12})", t))), sorted(set(re.findall(r"kaisai_id=(\d+)", t)))[:8]))
        print("  links:", sorted(set(re.findall(r'href="([^"]*race[^"]*)"', t)))[:12])
    def show_baba(rid, label):
        """出馬表の見出し(RaceData01)と「馬場」の前後(2026-12-20。10/31 から馬場・天候が取れなくなっていたのを調べる)"""
        st, b = raw(SITE[center_of(rid)] + "/race/shutuba.html", {"race_id": rid})
        t = decode(b)
        sp = BeautifulSoup(t, "html.parser")
        print("==== {} 出馬表の見出し {} status {} {}B".format(label, rid, st, len(b)))
        print("   RaceData01:", L.nfkc(txt(sp.select_one(".RaceData01")))[:240])
        for w in ("馬場", "天候"):
            i = t.find(w)
            print("   {}の前後:".format(w), t[max(0, i - 300):i + 300].replace("\n", " ") if i >= 0 else "無い")
        print("   parse_header:", {k: v for k, v in parse_header(sp, rid).items() if k in ("start", "surface", "dist", "baba", "tenko")})

    print("==== 中央の一覧", d)
    ids = race_ids(d) or []
    print(" ", len(ids), ids[:3], ids[-3:])
    jra = [x for x in ids if center_of(x) == "jra"]
    nar = [x for x in ids if center_of(x) == "nar"]
    nar = [x for x in nar if venue_of(x) != "帯広"]
    for rid in jra[:1] + jra[-1:]:
        show_baba(rid, "この日")
    for rid in (jra[:1] + nar[:1]):
        c = center_of(rid)
        print("==== 馬柱", rid)
        st, b = raw(SITE[c] + "/race/shutuba_past.html", {"race_id": rid})
        print("  status", st, len(b))
        rows(decode(b))
        print("==== オッズ", rid)
        api = "/api/api_get_jra_odds.php" if c == "jra" else "/api/api_get_nar_odds.php"
        for prm in ({"pid": api.split("/")[-1][:-4], "input": "UTF-8", "output": "json",
                     "race_id": rid, "type": "1", "action": "update"},
                    {"pid": api.split("/")[-1][:-4], "input": "UTF-8", "output": "json",
                     "race_id": rid, "type": "1", "action": "init", "compress": "0"}):
            st, b = raw(SITE[c] + api, prm)
            print("  {} {} {}B {}".format(prm["action"], st, len(b), decode(b)[:300].replace("\n", " ")))
        # ワイド(type=5)。期待値を出すため
        st, b = raw(SITE[c] + "/api/api_get_jra_odds.html",
                    {"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json", "race_id": rid,
                     "type": "5", "action": "init", "compress": "0"})
        print("  ワイド type=5 {} {}B {}".format(st, len(b), decode(b)[:600].replace("\n", " ")))
        try:
            j = json.loads(decode(b))
            od = (j.get("data") or {}).get("odds") or {}
            print("   odds のキー", list(od), {k: list(v.items())[:4] for k, v in od.items() if isinstance(v, dict)})
        except Exception as e:
            print("   JSON にならない", type(e).__name__, e)
        for path in ("/odds/index.html", "/race/shutuba.html"):
            st, b = raw(SITE[c] + path, {"type": "b1", "race_id": rid})
            t = decode(b)
            print("  {} {} {}B".format(path, st, len(b)))
            print("   api:", sorted(set(re.findall(r'[\w/.:-]*(?:api|odds_get|jsonp?)[\w/.:-]*\.(?:php|html|json)', t)))[:15])
            for m in list(re.finditer(r"(api_get_[a-z_]+|odds_get_form|getOdds|OddsData)", t))[:4]:
                print("   ctx:", t[max(0, m.start() - 160):m.end() + 160].replace("\n", " "))
            soup = BeautifulSoup(t, "html.parser")
            for el in soup.select("[id^=odds-], td.Popular, td.Odds, span.Odds")[:4]:
                print("   cell:", el.name, el.get("id"), el.get("class"), txt(el)[:40])
        for path in ("/odds/odds_get_form.html",):
            st, b = raw(SITE[c] + path, {"type": "b1", "race_id": rid})
            soup = BeautifulSoup(decode(b), "html.parser")
            print("  {} {} {}B".format(path, st, len(b)))
            for tr in soup.select("tr")[:3]:
                print("   tr:", [(td.get("class"), txt(td)[:20]) for td in tr.find_all("td")][:8])
    # 3連複(type=7)のオッズの形(◎○▲の組のオッズをアプリに出すため)。今日のレースと、終わったレース(確定オッズ)
    for rid in jra[:1] + ["202608040811"]:
        st, b = raw(SITE["jra"] + "/api/api_get_jra_odds.html",
                    {"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json", "race_id": rid,
                     "type": "7", "action": "init", "compress": "0"})
        print("==== 3連複 type=7", rid, st, len(b), decode(b)[:500].replace("\n", " "))
        try:
            j = json.loads(decode(b))
            od = (j.get("data") or {}).get("odds") or {}
            print("   status", j.get("status"), "odds のキー", list(od), {k: (len(v), list(v.items())[:5]) for k, v in od.items() if isinstance(v, dict)})
        except Exception as e:
            print("   JSON にならない", type(e).__name__, e)
    # 終わったレースのワイドのオッズ(確定オッズ)が取れるか
    for rid in ("202608040811", "202408050611", "202205010111"):
        st, b = raw(SITE["jra"] + "/api/api_get_jra_odds.html",
                    {"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json", "race_id": rid,
                     "type": "5", "action": "init", "compress": "0"})
        try:
            j = json.loads(decode(b))
            w = parse_wide_odds(j)
            print("==== 過去のワイド", rid, st, "status", j.get("status"), "組", len(w), list(w.items())[:3],
                  "時刻", (j.get("data") or {}).get("official_datetime"))
        except Exception as e:
            print("==== 過去のワイド", rid, st, type(e).__name__, decode(b)[:200].replace("\n", " "))
    # 前日(過去のレース)が取れるか
    y = (datetime.strptime(d, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
    yid = race_ids(y) or []
    print("==== 前日", y, len(yid), "レース")
    for rid in [x for x in yid if center_of(x) == "jra"][-1:] + [x for x in yid if center_of(x) == "nar"][-1:]:
        pass
    for rid in [x for x in yid if center_of(x) == "nar"][:1] + [x for x in yid if center_of(x) == "jra"][:1]:
        c = center_of(rid)
        print("==== 結果", rid)
        st, b = raw(SITE[c] + "/race/result.html", {"race_id": rid})
        html = decode(b)
        print("  status", st, len(b))
        rows(html, "table.RaceTable01 tr.HorseList, #All_Result_Table tr.HorseList", 2)
        tr0 = BeautifulSoup(html, "html.parser").select_one("table.RaceTable01 tr.HorseList")
        if tr0:
            print("   全列:", [(td.get("class"), txt(td)[:16]) for td in tr0.find_all("td")])
        soup = BeautifulSoup(html, "html.parser")
        for tr in soup.select("table.Payout_Detail_Table tr")[:9]:
            print("   pay", tr.get("class"), "|", txt(tr)[:90])
        print("  parse_result:", json.dumps(parse_result(html), ensure_ascii=False)[:400])
        st, b = raw(SITE[c] + "/race/shutuba.html", {"race_id": rid})
        card = parse_card(decode(b), rid)
        print("  過去レースの出馬表:", st, len(card["horses"]), "頭", card.get("start"), card.get("baba"))
        st, b = raw(SITE[c] + "/race/shutuba_past.html", {"race_id": rid})
        past = parse_past(decode(b))
        print("  過去レースの馬柱:", st, len(past), "頭", {u: [r["date"] for r in v[:2]] for u, v in list(past.items())[:4]})
        ped = parse_ped(decode(b))
        print("  過去レースの血統:", len(ped), "頭", list(ped.items())[:3])
        soup = BeautifulSoup(decode(b), "html.parser")
        h1 = soup.select_one(".Horse01")
        print("  Horse01 の数", len(soup.select(".Horse01")), "/ tr.HorseList", len(soup.select("tr.HorseList")),
              "/ 外側", [(p.name, " ".join(p.get("class") or [])) for p in h1.parents][:5] if h1 else None)


def main():
    global WAIT, WORKERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--history-only", action="store_true")
    ap.add_argument("--diag", action="store_true", help="取得の診断をログに出す(保存しない)")
    ap.add_argument("--backfill-date", help="過去の日 YYYYMMDD を再現する")
    ap.add_argument("--backfill-range", nargs=2, metavar=("START", "END"),
                    help="START〜END(YYYYMMDD)の日を新しい日から順に再現する。済んだ日は飛ばす")
    ap.add_argument("--backfill-dates", help="再現する日をカンマ区切りで(並列ジョブ用)")
    ap.add_argument("--workers", type=int, help="1日のレースを同時に取る数")
    ap.add_argument("--refetch-past", action="store_true",
                    help="--backfill-dates の日の馬柱だけを今の読み方で取り直す(予想はそのまま)")
    ap.add_argument("--refetch-result", action="store_true",
                    help="--backfill-dates の日の結果(払戻)だけを今の読み方で取り直す(予想はそのまま)")
    ap.add_argument("--refetch-trio", action="store_true",
                    help="--backfill-dates の日の、◎70%以上のレースの3連複◎-○-x の確定オッズだけを取る(予想・結果はそのまま)")
    ap.add_argument("--refetch-trio-pairs", action="store_true",
                    help="--backfill-dates の日の、3連複の確定オッズから出した組ごとの強さだけを取る(予想・結果はそのまま)")
    ap.add_argument("--refetch-ped", action="store_true",
                    help="--backfill-dates の日の、血統(父・母・母父)だけを馬柱から取る(予想・結果はそのまま)")
    ap.add_argument("--refetch-weight", action="store_true",
                    help="--backfill-dates の日の、馬体重が1頭も入っていない終わったレースの馬体重だけを取る(予想・結果はそのまま)")
    ap.add_argument("--refetch-odds", action="store_true",
                    help="--backfill-dates の日のワイドの確定オッズだけを取る(予想・結果はそのまま)")
    ap.add_argument("--no-history", action="store_true", help="history.json を作らない(並列ジョブ用)")
    ap.add_argument("--repredict", action="store_true",
                    help="再現の予想を今のロジックで作り直す(保存済みの馬柱を使う。取得しない)")
    a = ap.parse_args()
    if a.diag:
        diag(a.date or datetime.now(JST).strftime("%Y%m%d"))
        return
    now = datetime.now(JST)
    today_s = now.strftime("%Y%m%d")
    if a.backfill_date or a.backfill_range or a.backfill_dates:
        # 過去の日はまとめて取るので、レースを並列に取る(混んだら get が待ってやり直す)
        WAIT = 0.15
        WORKERS = a.workers or 8
    elif a.workers:
        WORKERS = a.workers
    if a.repredict:
        repredict()
    elif a.backfill_date or a.backfill_range or a.backfill_dates:
        if a.backfill_dates:
            dates = sorted({x for x in re.split(r"[,\s]+", a.backfill_dates) if x}, reverse=True)
        else:
            start, end = a.backfill_range or (a.backfill_date, a.backfill_date)
            dates, d0 = [], datetime.strptime(end, "%Y%m%d")
            while d0.strftime("%Y%m%d") >= start:
                dates.append(d0.strftime("%Y%m%d"))
                d0 -= timedelta(days=1)
        fails = 0
        for d in dates:
            if fails >= 2:
                # 一覧が続けて取れないのは netkeiba のメンテナンスなど。残りは次の再現にまわす
                print("{} から先は取らない(レース一覧が{}日続けて取れない。メンテナンス中?)".format(d, fails))
                break
            if (a.refetch_past or a.refetch_result or a.refetch_odds or a.refetch_trio or a.refetch_trio_pairs or a.refetch_ped
                    or a.refetch_weight):
                if d < today_s:
                    (refetch_past if a.refetch_past else refetch_result if a.refetch_result
                     else refetch_trio if a.refetch_trio else refetch_trio_pairs if a.refetch_trio_pairs
                     else refetch_ped if a.refetch_ped else refetch_weight if a.refetch_weight else refetch_odds)(d, datetime.now(JST))
                continue
            if d >= today_s:
                print("{} は今日以降なので再現しません".format(d))
            elif load(day_path(d), {}).get("complete"):
                print("{} は済み".format(d))
            else:
                t0 = time.time()
                day = run_day(d, datetime.now(JST), backfill=True)
                fails = 0 if day.get("list_at") or day["races"] else fails + 1
                show(day)
                rs = [r for r in day["races"].values() if venue_of(r["id"]) != "帯広"]
                print("  {:.0f}秒 / 出馬表なし {} / 馬柱なし {} / 結果なし {}".format(
                    time.time() - t0, sum(1 for r in rs if not r.get("horses")),
                    sum(1 for r in rs if r.get("horses") and not r.get("past_at")),
                    sum(1 for r in rs if not r.get("result"))), flush=True)
    elif a.date and a.date < today_s:
        # 過去の日を指定されたら再現として扱う(当日用の data.json は書き換えない)
        WAIT, WORKERS = 0.15, a.workers or 8
        show(run_day(a.date, now, backfill=True))
    elif not a.history_only:
        d = a.date or now.strftime("%Y%m%d")
        # 前日の結果が欠けていれば先に埋める
        y = (datetime.strptime(d, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
        if os.path.exists(day_path(y)) and not load(day_path(y), {}).get("complete"):
            run_day(y, now, backfill=True)
        day = run_day(d, now)
        save(OUT + "/data.json", day)
        show(day)
        # この数週間の、結果が全頭そろっていないレースを取り直す(発走 8分後の速報で上位だけのことがある)
        try:
            repair_results(now)
        except Exception as e:                 # 直せなくても、ふつうの更新は続ける
            print("結果の取り直しに失敗(次の更新でまたやる):", e)
        try:
            repair_baba(now)
        except Exception as e:
            print("馬場の取り直しに失敗(次の更新でまたやる):", e)
        # 中央の出馬表は木・金に出る(土曜は木曜、日曜は金曜)。明日・明後日の開催も先に予想しておく
        for k in range(1, AHEAD_DAYS + 1):
            nd = (datetime.strptime(d, "%Y%m%d") + timedelta(days=k)).strftime("%Y%m%d")
            ahead = run_day(nd, now)
            if ahead["races"]:
                show(ahead)
        time_figures([d] + [(datetime.strptime(d, "%Y%m%d") + timedelta(days=k)).strftime("%Y%m%d") for k in range(1, AHEAD_DAYS + 1)])
    if not a.no_history:
        build_history()


def time_figures(days):
    """過去のタイムを同じ条件に直した数値(keiba_time.py。アプリの「タイムの数値」)。馬柱がそろった日・変わった日だけ作る。作れなくても更新は続ける"""
    if "jra" not in CENTERS:
        return
    import keiba_time as KT
    for d in days:
        try:
            if os.path.exists(day_path(d)) and KT.update(OUT, d, load_day(d)["races"]):
                print("タイムの数値を作った", d)
        except Exception as e:
            print("タイムの数値を作れなかった(次の更新でまたやる):", d, type(e).__name__, e)


def repredict():
    """「再現」の予想を、保存してある出馬表と馬柱から今のロジックで作り直す(取得はしない)。
    当日の予想(live)は書き換えない。ロジックを変えたあとに過去の日の成績を見直すため"""
    n = 0
    today_s = datetime.now(JST).strftime("%Y%m%d")
    for f in sorted(glob.glob(OUT + "/days/*.json")):
        d = os.path.basename(f)[:8]
        if d >= today_s:              # 当日はふつうの更新に任せる
            continue
        day = load_day(d)
        today = datetime.strptime(d, "%Y%m%d").date()
        changed = False
        for rc in day["races"].values():
            p = rc.get("pred")
            if (not rc.get("horses") or not rc.get("past_at") or (p and p.get("src") != "backfill")
                    or not target(rc["id"])):
                continue
            rc["pred"] = predict_past(rc, d, today)
            rc["pred"]["src"] = "backfill"
            apply_final(rc, day["races"])
            if rc.get("result"):
                rc["settle"] = L.settle(rc["pred"], rc["result"])
            n += 1
            changed = True
        if changed:
            save_day(d, day)
            show(day)
    print("作り直した予想", n)


def show(day):
    rs = day["races"].values()
    buy = sum(1 for r in rs if (r.get("pred") or {}).get("verdict") in ("A", "B"))
    st = sum((r.get("settle") or {}).get("stake", 0) for r in rs)
    rt = sum((r.get("settle") or {}).get("ret", 0) for r in rs)
    print("{} 全{}レース / 買い {}レース / 投資 {} 払戻 {}".format(day["date"], len(day["races"]), buy, st, rt))


if __name__ == "__main__":
    main()

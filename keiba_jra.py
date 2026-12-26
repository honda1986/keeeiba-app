# -*- coding: utf-8 -*-
"""JRA公式サイトのオッズ(単勝・ワイド・3連複)を読む(2026-12-26〜)。

netkeiba の API は、最後に保存した数字を返すだけで何十分も古いことがある。JRA公式のページは発走30分前からは1〜2分前の数字だった
(README「オッズ更新で取れるのは、いつのオッズか」)。発走が WITHIN 分以内のレースと、買い目か候補があるレース(keiba.use_jra)は、こちらから取る。取れなければ netkeiba に戻す。

・ページは https://www.jra.go.jp/JRADB/accessO.html に cname を POST すると返る(Shift_JIS)。cname の終わりの2けたは計算で作らず、
  入口(ENTRY)→ 開催日 → レース と、ページのリンクをたどって読む。リンクは1日の間は同じなので、覚えておいて使い回す
・見に行く回数を少なくする: 1つずつ・間を WAIT 秒あける・続けて取れなければその回はもう見に行かない
・pc/odds.js と keiba/index.html に同じ読み方がある(test_keiba.py と pc/selftest.js が同じ見本で確かめる)"""
import re
import threading
import time
from datetime import timedelta

import requests

URL = "https://www.jra.go.jp/JRADB/accessO.html"
ENTRY = "pw15oli00/6D"
WITHIN = 60                # 発走までこの分以内のレースは全部取る(それより先は、買い目か候補があるレースだけ。keiba.use_jra)
WAIT = 0.5                 # 1リクエストごとの間隔(秒)
DOWN_AFTER = 2             # 続けてこの数だけ取れなければ、このプロセスではもう見に行かない
KINDS = {"1": "win", "5": "wide", "7": "trio"}


def day_links(html):
    """入口のページ -> {"年月日+場コード": cname}"""
    return {m[2] + m[1]: m[0] for m in re.finditer(r"pw15orl00(\d{2})\d{8}(\d{8})/\w\w", html or "")}


def race_links(html):
    """開催日のページ -> {(レースID, "win"/"wide"/"trio"): cname}。レースIDは netkeiba と同じ 年+場+回+日+R"""
    out = {}
    for m in re.finditer(r"pw15([157])ouS3(\d{2})(\d{4})(\d{2})(\d{2})(\d{2})\d{8}Z(?:99)?/\w\w", html or ""):
        out.setdefault((m[3] + m[2] + m[4] + m[5] + m[6], KINDS[m[1]]), m[0])
    return out


def _txt(s):
    return re.sub(r"<[^>]+>", "", s or "").replace(",", "").strip()


def _odds(s):
    t = _txt(s)
    return float(t) if re.fullmatch(r"\d+(\.\d+)?", t) and float(t) > 0 else None


def parse_win(html):
    """単勝: 馬番 -> (オッズ, 人気)。人気はオッズの低い順(同じなら馬番の小さい方)。取消の馬は入らない"""
    od = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html or "", re.S):
        n = re.search(r'<td class="num[^"]*">(.*?)</td>', tr, re.S)
        o = re.search(r'<td class="odds_tan[^"]*">(.*?)</td>', tr, re.S)
        v = _odds(o[1]) if o else None
        if n and _txt(n[1]).isdigit() and v:
            od[int(_txt(n[1]))] = v
    return {u: (od[u], i + 1) for i, u in enumerate(sorted(od, key=lambda u: (od[u], u)))}


def _tables(html, cls):
    """見出し(軸の馬番)と、行(相手の馬番, 中身)"""
    for tb in re.findall(r'<table class="[^"]*\b' + cls + r'\b[^"]*">(.*?)</table>', html or "", re.S):
        cap = re.search(r"<caption[^>]*>(.*?)</caption>", tb, re.S)
        ax = [int(x) for x in re.findall(r"\d+", _txt(cap[1]))] if cap else []
        for m in re.finditer(r"<th[^>]*>(.*?)</th>\s*<td[^>]*>(.*?)</td>", tb, re.S):
            if _txt(m[1]).isdigit():
                yield ax, int(_txt(m[1])), m[2]


def parse_wide(html):
    """ワイド: "小さい馬番-大きい馬番" -> [下限, 上限]"""
    out = {}
    for ax, u, td in _tables(html, "wide"):
        lo, hi = (re.search(r'<span class="' + c + r'">(.*?)</span>', td, re.S) for c in ("min", "max"))
        lo, hi = _odds(lo[1]) if lo else None, _odds(hi[1]) if hi else None
        if len(ax) == 1 and lo:
            out["{}-{}".format(*sorted((ax[0], u)))] = [lo, hi or lo]
    return out


def parse_trio(html):
    """3連複: "小さい順の馬番-…" -> オッズ"""
    out = {}
    for ax, u, td in _tables(html, "fuku3"):
        v = _odds(td)
        if len(ax) == 2 and v:
            out["-".join(map(str, sorted(ax + [u])))] = v
    return out


def odds_time(html, now):
    """「10時29分現在オッズ」-> ISO(日本時間)。発売を締め切った後の「最終オッズ」は、見た時刻 now。どちらも無ければ None"""
    for c in re.findall(r'<div class="cell time">(.*?)</div>', html or "", re.S):        # 発走時刻も同じ形の欄に入っている
        t = _txt(c)
        x = re.fullmatch(r"(\d{1,2})時(\d{1,2})分現在オッズ", t)
        if x:
            return now.replace(hour=int(x[1]), minute=int(x[2]), second=0, microsecond=0).isoformat(timespec="seconds")
        if t == "最終オッズ":
            return now.isoformat(timespec="seconds")
    return None


class Site:
    """1回の更新の間、リンクを覚えておいて、1つずつ取る"""

    def __init__(self, post=None):
        self.post, self.links, self.days, self.tried = post or self._post, {}, None, set()
        self.bad, self.lock, self.s = 0, threading.Lock(), requests.Session()

    def _post(self, cname):
        r = self.s.post(URL, data={"cname": cname}, timeout=20, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"})
        time.sleep(WAIT)
        if r.status_code != 200:
            raise requests.RequestException("HTTP {}".format(r.status_code))
        return r.content.decode("cp932", "replace")

    def page(self, cname):
        if self.bad >= DOWN_AFTER or not cname:
            return None
        for i in range(2):
            try:
                t = self.post(cname)
                self.bad = 0
                return t
            except requests.RequestException as e:
                why = "{} {}".format(type(e).__name__, str(e)[:80])
        self.bad += 1
        print("JRA公式のオッズが取れない", why, "(この回の残りは netkeiba から取る)" if self.bad >= DOWN_AFTER else "", flush=True)
        return None

    def odds(self, rid, day, now):
        """レース rid(day = 開催日 YYYYMMDD)の {"win", "wide", "trio", "time"}。単勝・ワイドのどちらかが取れなければ None(netkeiba から取る)"""
        with self.lock:
            key = day + rid[4:6]
            if (rid, "win") not in self.links and key not in self.tried:
                self.tried.add(key)
                if self.days is None:
                    self.days = day_links(self.page(ENTRY))
                self.links.update(race_links(self.page(self.days.get(key))))
            got, ts = {}, []
            for k, f in (("win", parse_win), ("wide", parse_wide), ("trio", parse_trio)):
                h = self.page(self.links.get((rid, k)))
                got[k] = f(h)
                if got[k]:
                    ts.append(odds_time(h, now))
                elif k != "trio":
                    return None
            if None in ts:             # 何時のオッズか分からない(前日発売など)
                return None
            return dict(got, time=min(ts))


def near(st, now):
    """発走 st まで WITHIN 分以内(発走前)か"""
    return st is not None and timedelta(0) <= st - now <= timedelta(minutes=WITHIN)

"""オッズの取り先(netkeiba)が、いまの数字を返しているかを確かめる(2026-12-26。読むだけで、何も保存しない)。
同じレースを1分おきに、取り方を変えて取り、netkeiba が付けた「何時何分のオッズか」(official_datetime)と数字を並べる。
  python tools/odds_fresh.py [回数] [レースの数]
GitHub では「取得の診断」(keiba_diag.yml)の mode=odds で動く"""
import hashlib, json, os, sys, time
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import requests
import keiba as K

JST = timezone(timedelta(hours=9))
API = "https://race.netkeiba.com/api/api_get_jra_odds.html"
WAYS = [("init", {"action": "init", "compress": "0"}), ("init+時刻", {"action": "init", "compress": "0", "_": "t"}), ("update", {"action": "update", "compress": "0"})]


def main():
    n, k = int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 3
    now = datetime.now(JST); day = K.load(os.path.join(K.OUT, "days", now.strftime("%Y%m%d") + ".json"), None) or {}
    rs = sorted((r for r in (day.get("races") or {}).values() if r.get("center") == "jra" and r.get("start") and r["start"] > now.strftime("%H:%M")), key=lambda r: r["start"])[:k]
    s = requests.Session(); s.headers["User-Agent"] = "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Mobile Safari/537.36"
    for i in range(n):
        t0 = time.time()
        for r in rs:
            fav = [h["umaban"] for h in sorted((h for h in r["horses"] if h.get("odds")), key=lambda h: h["odds"])[:4]]
            for nm, p in WAYS:
                q = dict({"pid": "api_get_jra_odds", "input": "UTF-8", "output": "json", "race_id": r["id"], "type": "1"}, **p)
                if "_" in q:
                    q["_"] = str(int(time.time() * 1000))
                try:
                    x = s.get(API, params=q, timeout=15); j = x.json(); d = j.get("data") if isinstance(j.get("data"), dict) else {}; o = (d.get("odds") or {}).get("1") or {}
                    print(datetime.now(JST).strftime("%H:%M:%S"), r["venue"], r["rno"], r["start"], nm, x.status_code, "status", j.get("status"), "時刻", d.get("official_datetime"), "回", j.get("update_count"), "理由", j.get("reason"), {u: (o.get("%02d" % u) or [None])[0] for u in fav},
                          hashlib.md5(json.dumps(o, sort_keys=True).encode()).hexdigest()[:6], {h: v for h, v in x.headers.items() if h.lower() in ("age", "cache-control", "x-cache", "expires", "last-modified")}, "" if o else str(j)[:200], flush=True)
                except Exception as e:
                    print(r["venue"], r["rno"], nm, "失敗", type(e).__name__, str(e)[:100], flush=True)
                time.sleep(0.5)
        if i < n - 1:
            time.sleep(max(0, 60 - (time.time() - t0)))


if __name__ == "__main__":
    main()

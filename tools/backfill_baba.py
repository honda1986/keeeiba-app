"""出馬表から馬場が取れていなかった日の馬場を埋める(2026-12-20)。

netkeiba の出馬表の見出しが「天候:晴 / 馬場:良」から「ダ1200m 右 / 重 / 直線:中向風」の形に変わり(2026-10-26〜31 ごろ)、
2026-10-31〜12-20 は馬場が取れずに全部良として予想・学び直しをしていた(keiba.parse_header は 12/20 に直した)。
学び直し(tools/train_model.py は日別ファイルのレースの馬場を材料にする)のために、終わったレースの馬場を埋める:
  1) そのレースに出た馬の、後のレースの馬柱で、日付と競馬場が同じ走りの馬場(いちばん多いもの)。馬が一度に走るのは1レースなので、その走りがこのレース
  2) 1) で埋まらなければ、同じ日・同じ競馬場・同じ芝ダで馬場の分かっているレースのうち、発走がいちばん近いレースの馬場
埋めたレースには baba_src("馬柱" / "同じ日")を付ける。予想(pred)はその日に出したまま作り直さない。

  python tools/backfill_baba.py [最初の日 YYYYMMDD] [最後の日 YYYYMMDD]   (既定 20261026 〜 昨日)
"""
import collections
import glob
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import keiba as K  # noqa: E402

iso = lambda d: "{}-{}-{}".format(d[:4], d[4:6], d[6:8])


def main():
    jst = datetime.now(timezone(timedelta(hours=9)))
    frm = sys.argv[1] if len(sys.argv) > 1 else "20261026"
    to = sys.argv[2] if len(sys.argv) > 2 else (jst - timedelta(days=1)).strftime("%Y%m%d")
    days = sorted(os.path.basename(f)[:8] for f in glob.glob(K.OUT + "/days/*.json"))
    # (馬, 日付) -> (競馬場, 馬場)。後の日の馬柱から
    idx = {}
    for d in days:
        if d <= frm:
            continue
        for rc in K.load_day(d)["races"].values():
            for h in rc.get("horses") or []:
                for r in h.get("past") or []:
                    if h.get("horse_id") and r.get("baba") and iso(frm) <= (r.get("date") or "") <= iso(to):
                        idx[(h["horse_id"], r["date"])] = (r.get("venue"), r["baba"])
    tot = collections.Counter()
    for d in days:
        if not frm <= d <= to:
            continue
        day = K.load_day(d)
        miss = [rc for rid, rc in sorted(day["races"].items()) if K.center_of(rid) == "jra" and not rc.get("baba")]
        if not miss:
            continue
        c = collections.Counter()
        for rc in miss:
            v = collections.Counter(b for h in rc.get("horses") or []
                                    for ven, b in [idx.get((h.get("horse_id"), iso(d)), (None, None))] if b and ven == rc.get("venue"))
            if v:
                rc["baba"], rc["baba_src"] = v.most_common(1)[0][0], "馬柱"
                c["馬柱"] += 1
        mins = lambda rc: int(rc["start"][:2]) * 60 + int(rc["start"][3:5]) if rc.get("start") else 0
        for rc in miss:
            if rc.get("baba"):
                continue
            same = [x for x in day["races"].values() if x.get("baba") and x is not rc
                    and x.get("venue") == rc.get("venue") and x.get("surface") == rc.get("surface")]
            if same:
                rc["baba"], rc["baba_src"] = min(same, key=lambda x: abs(mins(x) - mins(rc)))["baba"], "同じ日"
                c["同じ日"] += 1
        c["残り"] = sum(1 for rc in miss if not rc.get("baba"))
        if c["馬柱"] or c["同じ日"]:
            K.save_day(d, day)
        print(d, len(miss), "レース", dict(c), dict(collections.Counter(rc.get("baba") for rc in miss)), flush=True)
        tot.update(c)
    print("合計", dict(tot))


if __name__ == "__main__":
    main()

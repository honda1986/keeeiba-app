"""後押しの式の作り方を比べるための表を1回だけ作る(push_better.py が使う。2026-12-22)
  KEIBA_CACHE=/path/to/dataset.pkl TAB=/path/to/tab.pkl python tools/experiments/push_tab.py   # 2分ほど
train_push.build の D(今の64個 + push_course_drop.py の3つ)に、馬ごとの元の値 RAW・着順 pos・レースの条件 RC を足して、
info は払戻・着順・オッズ・買い目だけにして保存する"""
import os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import train_model as T
import train_push as TP
import keiba_push as PU
NEW = ("course_top3", "course_miss", "drop_last")


def new_feats(h, race):
    """push_course_drop.py と同じ"""
    past = [r for r in (h.get("past") or []) if r.get("surface") != "障"][:5]
    same = [r for r in past if r.get("venue") == race.get("venue") and r.get("surface") == race.get("surface") and r.get("dist") == race.get("dist")]
    t3 = sum(1 for r in same if r.get("rank") and r["rank"] <= 3)
    f = {"course_top3": t3, "course_miss": len(same) if not t3 else 0, "drop_last": None}
    if past:
        ps, n = past[0].get("pass") or [], past[0].get("n") or 0
        if len(ps) >= 2 and n >= 2:
            f["drop_last"] = max(0, max(ps[i + 1] - ps[i] for i in range(len(ps) - 1))) / n
    return f


t0 = time.time()
races = T.load_races(); rows = pickle.load(open(T.CACHE, "rb"))[1]
hs = {(rc["id"], h["umaban"]): new_feats(h, rc) for d, rc in races if rc.get("center") == "jra" for h in rc["horses"]}
rows = [r for r in rows if r["f"].get("center") == 0]
for r in rows:
    r["f"].update(hs.get((r["rid"], r["u"])) or {})
del hs
D = TP.build(rows, races)
f = {(r["rid"], r["u"]): r["f"] for r in rows}
keys = [(rid, int(u)) for rid, a, n in zip(D["rid"], np.concatenate([[0], np.cumsum(D["sizes"])[:-1]]), D["sizes"]) for u in D["H"]["u"][a:a + n]]
raw = [nm for nm in D["names"] if "=" not in nm] + ["style", "sex"]
D["raw"] = raw; D["RAW"] = np.array([[np.nan if PU.num(f[k].get(nm)) is None else PU.num(f[k].get(nm)) for nm in raw] for k in keys], dtype=np.float32)
rc = ("surface", "dist", "cls_now", "n", "venue", "baba", "age")
D["RC"] = {c: np.array([-1.0 if PU.num(f[k].get(c)) is None else PU.num(f[k].get(c)) for k in keys]) for c in rc}
pos = []
for rid, n in zip(D["rid"], D["sizes"]):
    o = {u: i + 1 for i, u in enumerate(D["info"][rid]["result"]["order"])}
    pos += [o.get(u, 99) for _, u in keys[len(pos):len(pos) + n]]
D["pos"] = np.array(pos)
D["info"] = {rid: {"result": {k: D["info"][rid]["result"].get(k) for k in ("order", "odds", "payout")}, **{k: D["info"][rid].get(k) for k in ("pred", "settle")}} for rid in D["rid"]}
pickle.dump(D, open(os.environ["TAB"], "wb"), protocol=4)
print("保存 {}R {}頭 評価値 {} ({:.0f}秒)".format(len(D["rid"]), len(pos), len(D["names"]), time.time() - t0))

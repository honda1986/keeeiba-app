"""狙い目・後押しの使い方の実験(use_marks.py・use_ev.py)が使う、馬ごと・レースごとの小さい表を作る(2026-12-22)
  KEIBA_CACHE=/path/to/cache.pkl BASE=/path/to/dir EST=/path/to/est.npz python tools/experiments/use_base.py push   … 後押し・払戻・人気(base.pkl)
  KEIBA_CACHE=/path/to/cache.pkl BASE=/path/to/dir python tools/experiments/use_base.py nerai  … 狙い目の点数(nr.npy)
2つは別々に回せる(どちらも2分ほど)。点数はどれも、その年を除いて作った式のもの。
うしろに prior を付けると、前の年までの成績だけで作った式の点数(2024年から。base_prior.pkl・nr_prior.npy。2024〜2026年のレースだけ)"""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
OUT = os.environ["BASE"]; PRIOR = sys.argv[2:3] == ["prior"]

if sys.argv[1] == "nerai":
    import train_nerai as TN
    import keiba_nerai as N
    for k in ("FILE", "APP_FILE", "PAST_FILE"):               # 本物のファイルは書き換えない
        setattr(N, k, os.path.join(OUT, k + ".json"))
    sys.argv = sys.argv[:1] + ["--prior"] * PRIOR
    D, w = TN.main()
    np.save(os.path.join(OUT, "nr_prior.npy" if PRIOR else "nr.npy"), w[D["hyear"] >= "2024"] if PRIOR else w)
else:
    import train_model as T
    import train_push as TP
    races = T.load_races(); rows = pickle.load(open(T.CACHE, "rb"))[1]
    D = TP.build(rows, races, log=lambda *a: None); del rows, races
    if not PRIOR:
        w, q, _, _ = TP.loyo(D, log=lambda *a: None)
    else:                                                     # train_push.loyo と同じ式を、前の年までで作る
        h, p, Z = D["H"], D["P"], D["Z"]; ZP = Z[p["ia"]] + Z[p["ib"]]; kb = D["BP"].shape[1]; w = np.zeros(len(Z)); q = np.zeros(len(Z)); yr = np.array(D["year"])
        for y in ("2024", "2025", "2026"):
            te, tr, tp = D["hyear"] == y, D["hyear"] < y, D["pyear"] < y
            w[te] = Z[te] @ TP.fit_win(D["BW"][tr], Z[tr], h["win"][tr], D["sizes"][yr < y]); q[te] = Z[te] @ TP.fit_pair(D["BP"][tp], ZP[tp], p["y"][tp], full=True)[kb:]
    h = D["H"]; info = [D["info"][r] for r in D["rid"]]
    out = {"rid": D["rid"], "date": D["date"], "year": np.array(D["year"]), "sizes": np.array(D["sizes"]), "u": h["u"].astype(int), "odds": h["odds"], "win": h["win"], "BW": D["BW"], "w": w, "q": q,
                 "p3": np.load(os.environ["EST"])["p3"], "order": [i["result"]["order"] for i in info], "pay": [i["result"].get("payout") or {} for i in info],
                 "surface": [i.get("surface") for i in info], "dist": [i.get("dist") for i in info], "name": [i.get("name") or "" for i in info]}
    if PRIOR:
        hk, rk = D["hyear"] >= "2024", np.array(D["year"]) >= "2024"
        out = {k: (v[hk] if len(v) == len(hk) else v[rk]) if isinstance(v, np.ndarray) else [x for x, a in zip(v, rk) if a] for k, v in out.items()}
    pickle.dump(out, open(os.path.join(OUT, "base_prior.pkl" if PRIOR else "base.pkl"), "wb"))

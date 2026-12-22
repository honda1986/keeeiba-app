"""use_marks.py・use_ev.py の結果を全部の条件で並べ、同じ関門を機械的に通して残る形だけを出す(2026-12-22)
関門: A 確定オッズで選んで 1→2→3 を通る  B 発走1分前のオッズ(再現)で選んで 5年 100%以上・大きい払戻3つを除いて100%以上・どの年も90%以上
      C 前の年までの成績だけの点数で 100%以上・どの年も90%以上  D B と C を同時に(1分前のオッズ + 前の年まで)で 100%以上・どの年も90%以上   E 10分前のオッズ(再現)でも 100%以上"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import use_marks as M
D = os.environ["BASE"]; pk = lambda f: pickle.load(open(os.path.join(D, f), "rb"))
ok = lambda roi, ex, yr, x=True: roi >= 100 and np.nanmin(yr) >= 90 and (not x or ex >= 100)


def report(name, rows):
    st = {}
    for r in rows:
        f = r["A"], r["B"], r["C"], r["D"]; st.setdefault(all(f), []).append(r)
    c = lambda k: sum(all(r[x] for x in k) for r in rows); L = st.get(True, [])
    print("■ {}: 並べた形 {} → A {} → A・B {} → A・B・C {} → A〜D {} → 10分前でも100%以上 {}".format(name, len(rows), c("A"), c("AB"), c("ABC"), c("ABCD"), sum(r["E"] for r in L)))
    for r in sorted(L, key=lambda r: -r["v"][3]):
        print("  {} {}  5年 {:.0f}点 | 確定 {:.0f}% ・1分前 {:.0f}% ・前年まで {:.0f}% ・1分前+前年まで {:.0f}%(大3除く {:.0f}%)・10分前 {:.0f}%".format("◎" if r["E"] else "○", r["n"], r["pts"], *r["v"]))


R = {k: pk("marks%s.pkl" % k) for k in ("", "1", "10", "_prior", "_prior1")}; S = M.select(R[""]); C3 = set(map(tuple, M.rule5(R[""], M.confirm(R[""], S)))); rows = []
for c in M.CO:
    a = {k: v[c, "全"] for k, v in R.items()}
    for i, k in enumerate(M.KEYS):
        if not a[""]["n"][i] >= 300:
            continue
        g = lambda q, x=True: bool(ok(a[q]["roi"][i], a[q]["ex"][i], a[q]["yr"][:, i][np.isfinite(a[q]["yr"][:, i])], x)) if np.isfinite(a[q]["roi"][i]) else False
        rows.append(dict(n=" ".join((c,) + tuple(k)), pts=a[""]["n"][i], A=(c, i) in C3, B=g("1"), C=g("_prior", False), D=g("_prior1", False), E=a["10"]["roi"][i] >= 100, v=[a[q]["roi"][i] for q in ("", "1", "_prior", "_prior1")] + [a["_prior1"]["ex"][i], a["10"]["roi"][i]]))
report("印で決める形(use_marks.py)", rows)
L = lambda fs: [{(c[0], c[1], c[2]): c for c in pk("ev_%s.pkl" % f)} for f in fs]; Q = {"": L(["both_"]), "1": L(["both_1_%d" % i for i in range(3)]), "10": L(["both_10_%d" % i for i in range(3)]), "p": L(["both_prior_"]), "p1": L(["both_prior_1_%d" % i for i in range(2)])}; rows = []
for k, c in Q[""][0].items():
    m = {}
    for q, ds in Q.items():
        v = [d[k] for d in ds if k in d]
        m[q] = (np.mean([x[5] for x in v]), np.mean([x[6] for x in v]), np.mean([x[9] for x in v], axis=0)[2 if q[:1] == "p" else 0:]) if v else (0, 0, np.zeros(1))
    rows.append(dict(n="{} 期待値≧{} 払戻の見積もり≦{}倍".format(k[0], k[1], "なし" if k[2] > 1e8 else int(k[2])), pts=c[3], A=c[10] and c[11] and c[12], B=ok(*m["1"]), C=ok(*m["p"], False), D=ok(*m["p1"], False), E=m["10"][0] >= 100, v=[m[q][0] for q in ("", "1", "p", "p1")] + [m["p1"][1], m["10"][0]]))
report("期待値で選ぶ形(use_ev.py)", rows)

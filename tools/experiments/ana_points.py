"""穴狙いは、買い目の点数を増やせば届くか(中央 2022〜2026年。後押しはその年を除いて作った式。払戻・人気・オッズは確定。2026-12-21)
  KEIBA_CACHE=/path/to/cache.pkl python tools/experiments/ana_points.py

荒れそうなレースで ◎○▲ から広げる形は wide_chaos.py で確かめた(60〜80%)。ここでは中穴の馬(後押しが濃い馬)を軸に、相手を増やす。
軸(先に決めた):
  A 後押しの買い目の x(1番人気の後押しが下2割・1番人気 2.0倍より上のレースの、1番人気でない・単勝20倍以下・濃い馬)
  B 濃い 中穴(単勝10倍より上〜20倍以下。どのレースでも。1番人気が弱いかは問わない)
広げ方(先に決めた。相手は人気の順。軸は除く):
  馬連・ワイド 軸から流し: 1番人気を外して 1・2・3・4・5頭 / 1番人気も入れて 上から 3・5頭 / 全部の馬
  3連複 軸1頭流し: 1番人気を外した上から 3頭(3点)・4頭(6点)・5頭(10点) / 1番人気も入れて 3・4・5頭 / 全部の組
  3連複 軸と相手1頭(1番人気を外したいちばん上 = 今の相手)の2頭軸: 3頭目を上から 3頭・5頭・全部
入れる決まり(「押」の使い方・穴狙いの実験と同じ): 5年の合計で回収率 100%以上・どの年も 90%以上・大きい払戻3つを除いても 100%以上・300点以上。
  1点100円。1頭あたりの「どれかが当たる率」と、1頭あたりの損益(円)も出す。多くの候補を並べるので、1つだけ当てはまっても偶然のことがある
最後に、当日の予想(PUSH_FROM からの記録)で、軸も相手も発走前のオッズで選んだときを出す(確定オッズで選んだときと並べる)
結果(README「穴狙いの点数を増やしたら」): 当たる回数は増えるが、広げるほど回収率は下がる(軸 A 馬連 125% → 87%・ワイド 112% → 90%)。入れない"""
import glob, os, pickle, sys, time
from collections import defaultdict
from itertools import combinations
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
YS = ("2022", "2023", "2024", "2025", "2026")


def key(*us):
    return "-".join(str(x) for x in sorted(us))


def forms(u, pop, pay):
    """軸 u・人気順 pop・払戻 pay -> [(広げ方, 点数, [当たった組の払戻])]。払戻の無い券種は出さない"""
    fav = pop[0]
    ex = [v for v in pop if v not in (u, fav)]; al = [v for v in pop if v != u]
    out = []
    for t in ("馬連", "ワイド"):
        p = pay.get(t)
        if not p:
            continue
        for nm, vs in [("1番人気を外して{}頭".format(k), ex[:k]) for k in (1, 2, 3, 4, 5)] + \
                      [("1番人気から{}頭".format(k), al[:k]) for k in (3, 5)] + [("全部", al)]:
            out.append(("{} 流し {}".format(t, nm), len(vs), [p[key(u, v)] for v in vs if key(u, v) in p]))
    p = pay.get("3連複")
    if p:
        for nm, vs in [("1番人気を外して{}頭".format(k), ex[:k]) for k in (3, 4, 5)] + \
                      [("1番人気から{}頭".format(k), al[:k]) for k in (3, 4, 5)] + [("全部", al)]:
            cs = [key(u, a, b) for a, b in combinations(vs, 2)]
            out.append(("3連複 1頭軸 {}".format(nm), len(cs), [p[c] for c in cs if c in p]))
        m = ex[0]; rest = [v for v in al if v != m]
        for nm, vs in (("上から3頭", rest[:3]), ("上から5頭", rest[:5]), ("全部", rest)):
            out.append(("3連複 今の相手と2頭軸 {}".format(nm), len(vs), [p[key(u, m, v)] for v in vs if key(u, m, v) in p]))
    return out


def axes(O, PW, PQ, w2, x2):
    """-> (人気順, 軸A, 軸B)"""
    pop = sorted(O, key=lambda u: (O[u], u)); fav = pop[0]
    koi = [u for u in sorted(O) if u != fav and O[u] <= 20 and PQ.get(u) is not None and PQ[u] >= x2]
    a = koi if PW.get(fav) is not None and PW[fav] <= w2 and O[fav] > 2.0 else []
    return pop, a, [u for u in koi if O[u] > 10]


def main():
    import train_model as T
    import train_push as TP
    t0 = time.time()
    races = T.load_races()
    norm, rows, jt_all, sp = pickle.load(open(T.CACHE, "rb"))
    D = TP.build(rows, races, log=lambda *a: None)
    del rows, races
    w, q, bw, bp = TP.loyo(D, log=lambda *a: None)
    h = D["H"]; sizes = D["sizes"]; odds = h["odds"]; U = h["u"].astype(int)
    st = np.concatenate([[0], np.cumsum(sizes)[:-1]]); m20 = odds <= 20
    X2 = np.quantile(q[m20], 0.95); W2 = np.quantile(w[m20], 0.2)
    print("中央 {}R ({:.0f}分)".format(len(sizes), (time.time() - t0) / 60), flush=True)
    C = defaultdict(list)                # 後から: 軸B × 1番人気を外したいちばん上 を、今の後押しの買い目に入っているかで分ける
    B = defaultdict(list)                # (軸, 広げ方) -> [(年, 点数, 払戻の合計, 当たりの払戻)]
    for g, (s0, n) in enumerate(zip(st, sizes)):
        pay = D["info"][D["rid"][g]]["result"].get("payout") or {}
        us = [int(x) for x in U[s0:s0 + n]]
        O, PW, PQ = (dict(zip(us, v[s0:s0 + n].tolist())) for v in (odds, w, q))
        if len(O) < 7:
            continue
        pop, a, b = axes(O, PW, PQ, W2, X2)
        for ax, S in (("A", a), ("B", b)):
            for u in S:
                for nm, k, hit in forms(u, pop, pay):
                    B[(ax, nm)].append((D["year"][g], k, sum(hit), hit))
                    if ax == "B" and nm.endswith("流し 1番人気を外して1頭"):
                        why = "もう入っている" if u in a else "入っていない(1番人気が2.0倍以下)" if PW[pop[0]] <= W2 else "入っていない(1番人気の後押しが弱くない)"
                        C[(why, nm.split()[0])].append((D["year"][g], sum(hit)))
    ok = []
    for ax, tt in (("A", "後押しの買い目の x"), ("B", "濃い 中穴(どのレースでも)")):
        print("\n■ 軸 {} {}\n{:34s} {:>5s} {:>7s} {:>6s} {:>7s} {:>7s} {:>8s}  {}".format(
            ax, tt, "広げ方", "頭", "点/頭", "当たる", "回収率", "大3除く", "円/頭", "  ".join(YS)))
        for (x, nm), v in B.items():
            if x != ax:
                continue
            yy = np.array([a[0] for a in v]); k = np.array([a[1] for a in v]); p = np.array([a[2] for a in v], float)
            hits = sorted((z for a in v for z in a[3]), reverse=True)
            roi = p.sum() / k.sum(); ex = (p.sum() - sum(hits[:3])) / k.sum()
            yr = [p[yy == y].sum() / k[yy == y].sum() for y in YS]
            good = roi >= 100 and min(yr) >= 90 and ex >= 100 and k.sum() >= 300
            ok += [ax + " " + nm] if good else []
            print("{:34s} {:5d} {:7.1f} {:6.1%} {:6.1f}% {:6.1f}% {:+8.0f}  {}{}".format(nm, len(v), k.mean(), (p > 0).mean(), roi, ex,
                  (p - 100 * k).mean(), " ".join("{:4.0f}".format(z) for z in yr), "  ◎" if good else ""))
    print("\n入れる決まりを満たした広げ方:", ok or "なし")
    print("\n■ 後から: 軸B × 2番人気(軸が2番人気なら3番人気)を、今の後押しの買い目に入っているかで分ける(± は 2σ)")
    for (g, t), v in C.items():
        yy = np.array([a for a, _ in v]); p = np.array([b for _, b in v], float)
        print("  {} {:4s} {:5d}点 当たる {:5.1%} {:6.1f}% ±{:.0f} 大3除く {:6.1f}%  {}".format(g, t, len(p), (p > 0).mean(), p.mean(),
              2 * p.std() / len(p) ** .5, (p.sum() - np.sort(p)[-3:].sum()) / len(p), " ".join("{:4.0f}".format(p[yy == y].mean()) for y in YS)))
    live()
    print("かかった時間 {:.0f}分".format((time.time() - t0) / 60))


def live():
    import keiba as K, keiba_push as PU
    c = PU.load()["cuts"]; w2, x2 = c["win_top"]["0.2"], c["pair_top"]["0.95"]
    B = defaultdict(lambda: [0, 0, 0, 0.0]); mv = defaultdict(list)   # 当日の予想 / 確定で中穴の馬と発走前で中穴の馬の食い違い
    for f in sorted(glob.glob(K.OUT + "/days/*.json")):
        if os.path.basename(f)[:8] < K.PUSH_FROM:
            continue
        for rid, rc in ((K.load(f, None) or {}).get("races") or {}).items():
            res = rc.get("result") or {}; pay = res.get("payout") or {}
            if K.center_of(rid) != "jra" or not K.target(rid) or len(res.get("order") or []) < 3 or not pay.get("複勝") or K.result_partial(rc):
                continue
            hs = (rc.get("pred") or {}).get("horses") or []
            PW = {h["umaban"]: h.get("push") for h in hs}; PQ = {h["umaban"]: h.get("push2") for h in hs}
            gone = {h["umaban"] for h in rc.get("horses") or [] if h.get("scratched")}
            od = {"確定": res.get("odds") or {}, "発走前": {h["umaban"]: h.get("odds") for h in rc.get("horses") or []}}
            OO = {k: {int(u): float(o) for u, o in v.items() if o and float(o) > 1 and int(u) not in gone} for k, v in od.items()}
            band = {}
            for k, O in OO.items():
                if len(O) < 7:
                    continue
                pop, a, b = axes(O, PW, PQ, w2, x2); band[k] = set(b)
                for ax, S in (("A", a), ("B", b)):
                    for u in S:
                        for nm, n, hit in forms(u, pop, pay):
                            for x in [ax] + (["B(入っていない)"] if ax == "B" and u not in a and nm.endswith("流し 1番人気を外して1頭") else []):
                                t = B[(x, nm, k)]; t[0] += 1; t[1] += n; t[2] += bool(hit); t[3] += sum(hit)
            if len(band) == 2:
                for u in band["確定"] | band["発走前"]:
                    g = "どちらも中穴" if u in band["確定"] and u in band["発走前"] else "確定だけ中穴" if u in band["確定"] else "発走前だけ中穴"
                    mv[g].append((OO["発走前"].get(u), OO["確定"].get(u), pay["複勝"].get(str(u), 0)))
    print("\n■ 当日の予想({}〜)でなぞる: 回収率(頭数・当たった頭数)".format(K.PUSH_FROM))
    for ax, nm in dict.fromkeys((a, b) for a, b, _ in B):
        print("  {} {:34s} ".format(ax, nm) + " / ".join("{} {:6.1f}%({}頭・{})".format(k, B[(ax, nm, k)][3] / max(B[(ax, nm, k)][1], 1),
              B[(ax, nm, k)][0], B[(ax, nm, k)][2]) for k in ("確定", "発走前")))
    print("\n■ 濃い 中穴 を選ぶオッズの食い違い(複勝)")
    for g, v in mv.items():
        lo = sum(1 for a, b, _ in v if a and b and b < a)
        print("  {} {}頭 3着内 {}頭 複勝 {:.1f}% / 確定で下がった {}頭・確定10倍以下 {}頭・確定20倍超 {}頭".format(g, len(v), sum(1 for x in v if x[2]),
              sum(x[2] for x in v) / len(v), lo, sum(1 for x in v if x[1] and x[1] <= 10), sum(1 for x in v if x[1] and x[1] > 20)))


if __name__ == "__main__":
    main()

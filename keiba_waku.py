"""枠の傾向(内が来ているか・外が来ているか。2026-12-28〜。目安で、予想・買い目には使わない)
README「馬場の傾向で変わるか」: 内・外の来方は、同じ場・同じ芝ダの次のレースに弱く続き(5年とも同じ向き)、オッズにも入りきっていない。前残り・差しは続かない。

1レースの値 = Σ(3着内に来た(1/0) − 確定の単勝オッズから見た3着内の見込み)×(馬番 ÷ 頭数 − 0.5)。+ なら外、− なら内が、オッズの見込みより多く来た。
傾向 = その日の先のレースの合計 ÷(レース数 + 3)+ 8日以内の前の開催日の合計 ÷(レース数 + 3)。CUT 以上なら「外が来ている」、−CUT 以下なら「内が来ている」
(5年のレースの上下2割ずつ)。足し合わせはアプリ(wakuOf)がする。ここは開催日ごとの合計(history.json の waku)だけ作る"""
import keiba_final as F

BACK, KEEP, CUT = 8, 3, 0.12        # さかのぼる日数・寄せるレース数・境目(アプリの WAKU と同じ)


def race_value(rc):
    """1レースの値。結果か確定オッズが無ければ None"""
    res = rc.get("result") or {}
    order, od = res.get("order") or [], {int(u): float(o) for u, o in (res.get("odds") or {}).items() if o and float(o) > 0}
    if len(order) < 3 or len(od) < 5 or any(u not in od for u in order[:3]):
        return None
    us = sorted(od)
    p = F.pl_top3([1 / od[u] for u in us])
    return float(sum(((u in order[:3]) - x) * (u / len(us) - 0.5) for u, x in zip(us, p)))


def day_values(races):
    """日別ファイルの races -> {場+芝ダ: [合計, レース数]}(中央だけ)"""
    out = {}
    for _, rc in sorted(races.items()):
        v = race_value(rc) if rc.get("center") == "jra" and rc.get("surface") in ("芝", "ダ") else None
        if v is not None:
            x = out.setdefault(rc["venue"] + rc["surface"], [0.0, 0])
            x[0] += v
            x[1] += 1
    return {k: [round(s, 3), n] for k, (s, n) in out.items()}

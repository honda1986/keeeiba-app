// ============================================================
// notify.js — 発走の少し前(既定 3分前)に、そのときのオッズで買い目を出して、スマホに通知する(ntfy。PC 用。2026-11-27)
//
// 競輪(honda1986/keirin の bet/notify.py)と同じく ntfy(https://ntfy.sh)に送る。スマホに ntfy アプリを入れて、
// 同じトピック名を購読すると届く。★トピック名を知っている人は誰でも読めるので、推測されにくい名前にする(リポジトリには入れない)。
//
// ・pc/odds.js が1分おきにオッズを取ったあとで呼ぶ(発走12分前からは毎回取っている)。発走まで MINUTES 分を切ったレースを1回だけ知らせる
// ・買い目はアプリ(keiba/index.html)と同じ選び方で、取ったばかりのオッズで出す:
//     後押しの買い目 … 1番人気の後押しが弱いレースで、後押し(2頭とも3着内の式)が上5%の馬 × 2番人気 の馬連とワイド
//                     (keiba_logic.oshi2_picks・アプリの oshi2Picks。2026-11-28〜)。2026-12-07 から、足す相手
//                     (その馬と組んだ 2頭とも3着内の式の確率がいちばん高い馬。2番人気を除く)とのワイドも
//     モデルの買い目 … 予想の買い目(3連複◎-○-▲ など。オッズでは変わらない)
//     1番人気の単勝(候補) … 1番人気に「押」のマーク(2頭とも3着内の式が上5% か 1着の式が上1割)があるとき(keiba_logic.favp_pick・アプリの favpOf。2026-12-25〜)
//   この3つはアプリの「買い目あり」のレースと同じ。買い目が1つも無いレースは送らない(3連複・馬連の候補と、狙い目の単勝は知らせない)
// ・通知に入れるのは 場・R・発走・買い目・オッズだけ(お金・ログイン情報は入れない)。送れなくてもオッズの記録は止めない
//
// 設定: C:\keiba\notify.json(リポジトリの外){"ntfy_topic": "…", "ntfy_server": "https://ntfy.sh", "minutes": 3, "kinds": ["oshi", "model", "favp"], "kinds_v": 2}
//   kinds … 通知する買い目の種類(oshi 後押しの買い目 / model モデルの買い目 / favp 1番人気の単勝〈候補〉)。前の設定に残っている evw(期待値ワイド。2026-12-25 に消した)は無視する。
//           kinds_v が無い設定(2026-12-25 より前に作ったもの)で oshi と model が両方あれば「全部」とみなして favp も知らせる
//   pc\set_notify.bat(= node pc\notify.js --setup)で作る。トピック名が空なら何もしない
// 試す: node pc\notify.js --test   … 1通送る
// ============================================================
"use strict";
const fs = require("fs");
const path = require("path");

const CONF = process.env.KEIBA_NOTIFY_CONF || path.join(__dirname, "..", "..", "notify.json");
const APP = "https://honda1986.github.io/keeeiba-app/keiba/";
// 買い目の決め方の数字(keiba_logic.py と同じ。test_keiba.py が見比べる)
const PRE = { pt: 0.75, alpha: 0.35 };
const OSHI2 = { x_q: "0.95", fav_q: "0.2", max_odds: 20.0, fav_min_odds: 2.0, margin: 1.05 };
const FAVP = { x_q: "0.95", w_q: "0.9", max_odds: 50.0 };
const KINDS = ["oshi", "model", "favp"], KIND_NO = { oshi: "1", model: "2", favp: "3" };

// ---- 買い目(アプリ・keiba_logic と同じ計算) ----
// 単勝: odds = {馬番: [オッズ, 人気]}(pc/odds.js の parseWin の形)-> {馬番: オッズ}。取消は除く
const winOdds = (odds, gone) => {
  const o = {};
  for (const k of Object.keys(odds || {})) { const u = +k, v = odds[k]; const x = Array.isArray(v) ? v[0] : v; if (x > 1 && !(gone || []).includes(u)) o[u] = +x; }
  return o;
};
// 後押しの買い目: 1番人気の後押し(push)が favCut 以下(1番人気が2.1倍以下は除く)のレースで、push2 が xCut 以上の馬(1番人気でない・19倍以下)× 2番人気。
// 2026-12-30 から、オッズの線に 5% の余裕(margin。keiba_logic.OSHI2 の説明。締切までに替わりそうな、線ぎりぎりの分は知らせない)
// push・push2 = {馬番: 後押し}、od = {馬番: 単勝オッズ}、pp = 組 -> 2頭とも3着内の式の確率(pairProbs。無ければ足す相手は null)
// -> [{u, mate(2番人気。u が2番人気なら3番人気), fav, mate2(足す相手。ワイドだけ)}]
function oshi2Picks(push, push2, od, favCut, xCut, pp) {
  const us = Object.keys(od).map(Number);
  if (us.length < 5 || favCut == null || xCut == null) return [];
  const rank = [...us].sort((a, b) => od[a] - od[b] || a - b), fav = rank[0];
  if (push[fav] == null || push[fav] > favCut || od[fav] <= OSHI2.fav_min_odds * OSHI2.margin + 1e-9) return [];     // 1番人気が2.1倍以下は買わない
  // 人気の順が入れ替わりにくいだけ離れているか(5%)。2番人気の後押しも弱ければ、1番人気が替わっても買うレース
  const apart = (a, b) => od[b] >= od[a] * OSHI2.margin - 1e-9, weak2 = push[rank[1]] != null && push[rank[1]] <= favCut;
  const noOdds = Object.keys(pp || {}).flatMap((k) => k.split("-").map(Number)).filter((v) => !us.includes(v));
  return us.sort((a, b) => a - b).filter((u) => u !== fav && od[u] * OSHI2.margin <= OSHI2.max_odds + 1e-9 && push2[u] != null && push2[u] >= xCut)
    .filter((u) => { const [, m, n] = rank.filter((v) => v !== u); return (apart(fav, rank[1]) || (weak2 && u !== rank[1])) && apart(m, n); })
    .map((u) => { const mate = rank.filter((v) => v !== u)[1]; return { u, mate, fav, mate2: oshi2Mate2(pp, u, [mate].concat(noOdds)) }; });
}
// 足す相手: u と組んだ確率(pp)がいちばん高い馬(skip を除く。同じなら馬番の小さい方)。keiba_logic.oshi2_mate2 と同じ
function oshi2Mate2(pp, u, skip) {
  let best = null;
  for (const k of Object.keys(pp || {})) {
    const v = pp[k];
    if (v == null) continue;
    const [a, b] = k.split("-").map(Number);
    if (a !== u && b !== u) continue;
    const m = a === u ? b : a;
    if (skip.includes(m)) continue;
    if (!best || v > best[0] || (v === best[0] && m < best[1])) best = [v, m];
  }
  return best ? best[1] : null;
}
// 1番人気の単勝(候補): 1番人気に押があれば {u, lv: 2 濃い | 1 薄い}、無ければ null。keiba_logic.favp_pick と同じ
function favpPick(push, push2, od, wCut, xCut) {
  const us = Object.keys(od).map(Number).sort((a, b) => od[a] - od[b] || a - b), u = us[0];
  if (us.length < 5 || wCut == null || xCut == null || od[u] > FAVP.max_odds) return null;
  const lv = push2[u] != null && push2[u] >= xCut ? 2 : push[u] != null && push[u] >= wCut ? 1 : 0;
  return lv ? { u, lv } : null;
}
// keiba_push.zs と同じ(平均0・ばらつき1。±3で切る)
function zs(vals) {
  const n = vals.length, mean = vals.reduce((a, v) => a + v, 0) / n;
  const sd = Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / n);
  return vals.map((v) => (sd <= 1e-9 ? 0 : Math.max(-3, Math.min(3, (v - mean) / sd))));
}
// 後押しの式の組の確率(keiba_push.pair_probs・アプリの pushPairProbs と同じ)。式・後押しが無ければ null
function pairProbs(od, tp, wide, push2, pb) {
  if (!pb || !tp || !wide) return null;
  const us = Object.keys(od).map(Number).sort((a, b) => a - b);
  if (us.length < 5 || !Object.keys(push2).length) return null;
  const tot = us.reduce((a, u) => a + 1 / od[u], 0), lq = {}, zq = {};
  for (const u of us) lq[u] = Math.log(1 / od[u] / tot);
  zs(us.map((u) => lq[u])).forEach((z, i) => { zq[us[i]] = z; });
  const lg = (p) => { p = Math.min(Math.max(p, 1e-4), 1 - 1e-4); return Math.log(p / (1 - p)); };
  const out = {};
  for (const k of Object.keys(wide)) {
    const s = tp[k], v = wide[k], lo = Array.isArray(v) ? v[0] : v, hi = Array.isArray(v) ? v[1] : v;
    if (!s || !lo || lo <= 1) continue;
    const [a, b] = k.split("-").map(Number);
    if (!(a in lq) || !(b in lq) || push2[a] == null || push2[b] == null) continue;
    const x0 = lg(Math.min(PRE.pt * s, 0.98)), xw = lg(Math.min(0.775 / ((lo + hi) / 2), 0.98));
    const f = [1, x0, x0 * x0, xw, xw * xw, zq[a] + zq[b], lq[a] + lq[b]];
    out[k] = 1 / (1 + Math.exp(-(f.reduce((acc, x, i) => acc + pb[i] * x, 0) + push2[a] + push2[b])));
  }
  return out;
}
// レース1つの買い目。race = pc/odds.js の一覧の1件(pred つき)、s = そのときのオッズ {odds, wide, tp}、pm = push_model.json
function racePicks(race, s, pm) {
  const gone = race.gone || [], pr = race.pred || {};
  const od = winOdds(s.odds, gone);
  const cuts = (pm || {}).cuts || {};
  const pp = pairProbs(od, s.tp, s.wide, pr.push2 || {}, (pm || {}).pair_base);
  const oshi = oshi2Picks(pr.push || {}, pr.push2 || {}, od, (cuts.win_top || {})[OSHI2.fav_q], (cuts.pair_top || {})[OSHI2.x_q], pp)
    .filter((x) => !gone.includes(x.u) && !gone.includes(x.mate))
    .map((x) => (gone.includes(x.mate2) ? Object.assign({}, x, { mate2: null }) : x));
  const model = ["A", "B"].includes(pr.verdict) ? (pr.bets || []) : [];
  const favp = favpPick(pr.push || {}, pr.push2 || {}, od, (cuts.win_top || {})[FAVP.w_q], (cuts.pair_top || {})[FAVP.x_q]);
  return { od, oshi, model, favp };
}
// 通知の中身。買い目が無ければ null。off = 何時時点のオッズか(netkeiba の時刻)
function message(race, day, minutes, pk, kinds, off) {
  const ks = kinds || KINDS;
  pk = { od: pk.od, oshi: ks.includes("oshi") ? pk.oshi : [], model: ks.includes("model") ? pk.model : [], favp: ks.includes("favp") ? pk.favp : null };
  if (!pk.oshi.length && !pk.model.length && !pk.favp) return null;
  const nm = (u) => (race.names || {})[u] ? " " + race.names[u] : "";
  const f1 = (x) => (x >= 100 ? Math.round(x) : x.toFixed(1));
  const lines = [];
  for (const x of pk.oshi) {
    const c = [x.u, x.mate].sort((a, b) => a - b).join("-");
    lines.push("後押し 馬連・ワイド " + c + "(" + x.u + nm(x.u) + " " + f1(pk.od[x.u]) + "倍 × " + x.mate + nm(x.mate) + " " + f1(pk.od[x.mate]) + "倍。1番人気 " + x.fav + " の後押しが弱い)");
    if (x.mate2 != null)
      lines.push("後押し 足したワイド " + [x.u, x.mate2].sort((a, b) => a - b).join("-") + "(" + x.u + " × " + x.mate2 + nm(x.mate2) +
        (pk.od[x.mate2] ? " " + f1(pk.od[x.mate2]) + "倍" : "") + "。組むと式がいちばん強い)");
  }
  for (const b of pk.model) lines.push("モデル " + b.type + " " + (b.combos || []).map((c) => c.join(b.type === "3連単" ? "→" : "-")).join(" "));
  if (pk.favp) lines.push("1番人気の単勝(候補) " + pk.favp.u + "(" + (nm(pk.favp.u).trim() + " " + f1(pk.od[pk.favp.u])).trim() + "倍。押のマークつき)");
  return {
    title: race.venue + race.rno + "R " + race.start + " 発走" + minutes + "分前",
    message: lines.join("\n") + "\n(" + (off ? "オッズは " + off.slice(11, 16) + " 時点。" : "") + "締切は発走2分前)",
    tags: ["horse_racing"], priority: 4,
    click: APP + "#d=" + day + "&r=" + race.id,
  };
}

// ---- 送る ----
const readJson = (f, d) => { try { return JSON.parse(fs.readFileSync(f, "utf8")); } catch (e) { return d; } };
function config() {
  const c = readJson(CONF, {}) || {};
  let ks = (Array.isArray(c.kinds) ? c.kinds : KINDS).filter((k) => KINDS.includes(k));
  if (!c.kinds_v && ks.includes("oshi") && ks.includes("model")) ks = KINDS;       // 前に「全部」で作った設定
  return { topic: String(c.ntfy_topic || "").trim(), server: String(c.ntfy_server || "https://ntfy.sh").replace(/\/+$/, ""),
           minutes: +c.minutes > 0 ? +c.minutes : 3, kinds: ks.length ? ks : KINDS };
}
async function post(cfg, msg) {
  const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), 8000);
  try {
    const r = await fetch(cfg.server + "/", { method: "POST", signal: ctl.signal, headers: { "Content-Type": "application/json; charset=utf-8" },
      body: JSON.stringify(Object.assign({ topic: cfg.topic }, msg)) });
    if (!r.ok) throw new Error("HTTP " + r.status);
  } finally { clearTimeout(t); }
}
// pc/odds.js から呼ぶ: 発走まで minutes 分を切ったレース(まだ知らせていないもの)を知らせる。
// list = レースの一覧(pred つき)、snap = そのときのオッズ、fresh = この回で取ったレースの id、pm = push_model.json
async function notifyDue({ list, snap, fresh, day, now, work, pm, send, cfg: cfgIn }) {
  const cfg = cfgIn || config();
  if (!cfg.topic && !send) return 0;
  const f = path.join(work, "notified-" + day + ".json"), done = readJson(f, {}) || {};
  let n = 0;
  for (const r of list) {
    const m = (startMsOf(day, r.start) - now) / 60000;
    if (done[r.id] || !(m > 0 && m <= cfg.minutes + 0.5) || !fresh.includes(r.id) || !snap[r.id]) continue;
    const msg = message(r, day, Math.max(1, Math.round(m)), racePicks(r, snap[r.id], pm), cfg.kinds, snap[r.id].off);
    done[r.id] = msg ? "sent" : "none";
    if (!msg) continue;
    try { await (send || ((x) => post(cfg, x)))(msg); n++; console.log("通知した: " + msg.title); }
    catch (e) { done[r.id] = "failed"; console.log("通知できず(" + e.message + "): " + msg.title); }
  }
  try { fs.mkdirSync(work, { recursive: true }); fs.writeFileSync(f, JSON.stringify(done)); } catch (e) { /* 次の回で */ }
  return n;
}
const startMsOf = (day, hhmm) => Date.UTC(+day.slice(0, 4), +day.slice(4, 6) - 1, +day.slice(6, 8), +hhmm.slice(0, 2) - 9, +hhmm.slice(3, 5));

module.exports = { oshi2Picks, oshi2Mate2, favpPick, pairProbs, racePicks, message, notifyDue, config, post, zs, PRE, OSHI2, FAVP };

// ---- 設定・試し(node pc\notify.js --setup / --test) ----
if (require.main === module) {
  const argv = process.argv.slice(2);
  (async () => {
    if (argv.includes("--setup")) {
      const rl = require("readline").createInterface({ input: process.stdin, output: process.stdout });
      const ask = (q) => new Promise((r) => rl.question(q, r));
      const cur = config();
      const rnd = "keiba-" + require("crypto").randomBytes(6).toString("hex");
      console.log("通知先(ntfy のトピック名)。★知っている人は誰でも読めるので、推測されにくい名前にする(半角の英数字・_・-)");
      console.log("  いま: " + (cur.topic || "(なし)") + "   おすすめ: " + rnd + "(+ を入れるとこれを使う)");
      let t = (await ask("トピック名(空で今のまま): ")).trim();
      if (t === "+") t = rnd;
      if (t && !/^[A-Za-z0-9_-]{6,64}$/.test(t)) { console.log("使えない名前です(半角の英数字・_・- で6〜64文字)"); rl.close(); return; }
      const mi = (await ask("発走の何分前に知らせるか(空で " + cur.minutes + "。締切は発走2分前): ")).trim();
      console.log("知らせる買い目: 1 後押しの買い目 / 2 モデルの買い目 / 3 1番人気の単勝(候補)");
      const kn = (await ask("番号を続けて(例 123。空で今のまま: " + cur.kinds.map((k) => KIND_NO[k]).join("") + "): ")).trim();
      rl.close();
      const kinds = kn ? KINDS.filter((k) => kn.includes(KIND_NO[k])) : cur.kinds;
      const c = Object.assign(readJson(CONF, {}) || {}, { ntfy_topic: t || cur.topic, ntfy_server: cur.server,
        minutes: mi ? Math.max(1, Math.min(30, +mi || 3)) : cur.minutes, kinds: kinds.length ? kinds : cur.kinds, kinds_v: 2 });
      fs.writeFileSync(CONF, JSON.stringify(c, null, 1));
      console.log("保存しました: " + CONF);
      console.log("スマホの ntfy アプリで「" + c.ntfy_topic + "」を購読(Subscribe to topic)してください。続けて試しに1通送ります");
    }
    if (argv.includes("--setup") || argv.includes("--test")) {
      const cfg = config();
      if (!cfg.topic) { console.log("トピック名がまだありません。pc\\set_notify.bat で入れてください"); process.exitCode = 1; return; }
      await post(cfg, { title: "通知のテスト(競馬)", message: "keeeiba-app の PC から送りました。発走" + cfg.minutes + "分前に買い目が届きます", tags: ["bell"], priority: 3 });
      console.log(cfg.server + "/" + cfg.topic + " に送りました。スマホに届いたか見てください");
    }
  })().catch((e) => { console.log("送れませんでした: " + e.message); process.exitCode = 1; });
}

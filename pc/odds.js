// ============================================================
// odds.js — 発走が近い中央のレースのオッズ(単勝・ワイド・3連複)を JRA公式サイトから取る(PC 用。取れなければ netkeiba)
//
// GitHub の時刻指定は 3〜8時間遅れることがあり、開催日にオッズが古いままになる(2026-11-14 は朝の更新が昼まで始まらなかった)。
// 競輪(honda1986/keirin の pc/)と同じく、ふだんは PC のタスクスケジューラが1分おきにこれを呼び、
// 取ったオッズを odds-live ブランチの latest.json に置く(pc/runner.js が送る)。アプリはそれを読む。
//
// ・レースの一覧(発走時刻・◎○)は GitHub Pages の keiba/days/YYYYMMDD.json から(10分おきに取り直す)
// ・発走まで 35分〜0分のレースを見る。8分前からは毎回(1分おき)、それより前は5分おき
// ・取り先は JRA公式(2026-12-26〜。1〜2分前の数字)。netkeiba は何十分も古いことがあるので、JRA公式が取れないときだけ使う
//   (README「オッズ更新で取れるのは、いつのオッズか」。読み方は keiba_jra.py と同じ。見に行く回数を増やさないよう、1つずつ・間をあけて取る)
// ・取るもの: 単勝・ワイド・3連複の全部の組。netkeiba の type=1・5・7 は keiba.py の fetch_odds / fetch_wide_odds / fetch_trio_all と同じ API
// ・3連複は、2頭の組ごとの強さ(その2頭を含む組の 1/オッズ の合計)にして残す(keiba.py の trio_pair_sums と同じ。割安ワイドに使う)
// ・出すもの(--out のフォルダ):
//     latest.json        … これからのレースと、発走から20分以内のレースの、いちばん新しいオッズ(アプリが読む)
//     snap/YYYYMMDD.json … その日の全部のレースの、発走前の最後のオッズ(GitHub の更新が取り込んで記録に残す)
//
// ・取ったあとで、発走まで 3分(設定で変えられる)を切ったレースの買い目をスマホに通知する(pc/notify.js。ntfy。2026-11-27)
//
// 使い方: node pc/odds.js --out <フォルダ>       … 1回だけ見る(タスクスケジューラが1分おきに呼ぶ)
//         node pc/odds.js --dry                  … 取って表示するだけ(書かない)
//         node pc/odds.js --dry --win=-600,600   … 見る範囲を変える(動作確認用。発走まで何分)
// 終わりの印(最後の行): "changed=1" 新しいオッズを書いた / "changed=0" 変わらない / "noraces=1" 今日は中央の開催が無い
// ============================================================
"use strict";
const fs = require("fs");
const path = require("path");
const notify = require("./notify");

// (KEIBA_DAYS_URL・KEIBA_ODDS_API は動作確認用。ふだんは設定しない)
const PAGES = process.env.KEIBA_DAYS_URL || "https://honda1986.github.io/keeeiba-app/keiba/days/";
const RAW = "https://raw.githubusercontent.com/honda1986/keeeiba-app/main/keiba/days/";
const API = process.env.KEIBA_ODDS_API || "https://race.netkeiba.com/api/api_get_jra_odds.html?pid=api_get_jra_odds&input=UTF-8&output=json&action=init&compress=0";
const JRA_URL = process.env.KEIBA_JRA_URL || "https://www.jra.go.jp/JRADB/accessO.html";
const JRA_ENTRY = "pw15oli00/6D";
const UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36";
const LIST_EVERY_MIN = 10;      // レースの一覧を取り直す間隔
const NEAR_MIN = 8, NEAR_SEC = 50, FAR_SEC = 290;    // 発走8分前からは毎回、それより前は5分おき
const KEEP_AFTER_MIN = 20;      // latest.json には、発走から20分たつまで残す
const WAIT_MS = 400;            // 1リクエストごとの間隔(並べて取らない)
const BUDGET_MS = 45 * 1000;    // 1回の持ち時間。超えたら残りは次の回へ
const TRIO_PAIR_MIN = 0.003;    // keiba.py と同じ(これより小さい組は残さない)
const PUSH_EVERY_MIN = 180;     // 後押しの式(push_model.json。通知の買い目に使う)を取り直す間隔

// ---- 読み取り(keiba.py の parse_* と同じ形にする) ----
const num = (v) => { const x = parseFloat(String(v == null ? "" : v).replace(/,/g, "")); return isFinite(x) ? x : 0; };
// 単勝: 馬番 -> [オッズ, 人気]
function parseWin(j) {
  const out = {};
  const o = (((j || {}).data || {}).odds || {})["1"] || {};
  for (const k of Object.keys(o)) {
    const od = num(o[k][0]), nk = parseInt(o[k][2], 10);
    if (od > 0) out[String(parseInt(k, 10))] = [od, nk || null];
  }
  const us = Object.keys(out);
  if (us.length && !us.every((u) => out[u][1])) us.sort((a, b) => out[a][0] - out[b][0]).forEach((u, i) => { out[u][1] = i + 1; });
  return out;
}
// netkeiba が付けた「何時何分のオッズか」(official_datetime)。取った時刻より古いことがある(keiba.py の official_time と同じ)
function officialTime(j) {
  const m = /^(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)$/.exec(String(((j || {}).data || {}).official_datetime || ""));
  return m ? m[1] + "T" + m[2] + "+09:00" : null;
}
// ワイド: "小さい馬番-大きい馬番" -> [下限, 上限]
function parseWide(j) {
  const out = {};
  const o = (((j || {}).data || {}).odds || {})["5"] || {};
  for (const k of Object.keys(o)) {
    const a = parseInt(k.slice(0, 2), 10), b = parseInt(k.slice(2, 4), 10), lo = num(o[k][0]), hi = num(o[k][1]);
    if (lo > 0 && a && b) out[Math.min(a, b) + "-" + Math.max(a, b)] = [lo, hi > 0 ? hi : lo];
  }
  return out;
}
// 3連複: "小さい順の馬番-…" -> オッズ
function parseTrio(j) {
  const out = {};
  const o = (((j || {}).data || {}).odds || {})["7"] || {};
  for (const k of Object.keys(o)) {
    const us = [0, 2, 4].map((i) => parseInt(k.slice(i, i + 2), 10)).sort((a, b) => a - b), od = num(o[k][0]);
    if (od > 0 && us.every(Boolean)) out[us.join("-")] = od;
  }
  return out;
}
// ---- JRA公式のページの読み取り(keiba_jra.py と同じ。pc/odds.js と keiba/index.html は同じ文字。test_keiba.py が見比べる) ----
const jraTxt = (s) => String(s || "").replace(/<[^>]+>/g, "").replace(/,/g, "").trim();
const jraNum = (s) => { const t = jraTxt(s); return /^\d+(\.\d+)?$/.test(t) && +t > 0 ? +t : null; };
// 入口のページ -> {"年月日+場コード": cname}
function jraDays(html) {
  const out = {};
  for (const m of String(html || "").matchAll(/pw15orl00(\d{2})\d{8}(\d{8})\/\w\w/g)) out[m[2] + m[1]] = m[0];
  return out;
}
// 開催日のページ -> {"レースID:1/5/7": cname}(1 単勝 / 5 ワイド / 7 3連複)
function jraRaces(html) {
  const out = {};
  for (const m of String(html || "").matchAll(/pw15([157])ouS3(\d{2})(\d{4})(\d{2})(\d{2})(\d{2})\d{8}Z(?:99)?\/\w\w/g)) {
    const k = m[3] + m[2] + m[4] + m[5] + m[6] + ":" + m[1];
    if (!out[k]) out[k] = m[0];
  }
  return out;
}
function jraWin(html) {
  const od = {}, out = {};
  for (const [, tr] of String(html || "").matchAll(/<tr[^>]*>([\s\S]*?)<\/tr>/g)) {
    const n = /<td class="num[^"]*">([\s\S]*?)<\/td>/.exec(tr), o = /<td class="odds_tan[^"]*">([\s\S]*?)<\/td>/.exec(tr), v = o && jraNum(o[1]);
    if (n && /^\d+$/.test(jraTxt(n[1])) && v) od[+jraTxt(n[1])] = v;
  }
  Object.keys(od).map(Number).sort((a, b) => od[a] - od[b] || a - b).forEach((u, i) => { out[u] = [od[u], i + 1]; });
  return out;
}
function jraRows(html, cls) {
  const out = [];
  for (const [, tb] of String(html || "").matchAll(new RegExp('<table class="[^"]*\\b' + cls + '\\b[^"]*">([\\s\\S]*?)</table>', "g"))) {
    const cap = /<caption[^>]*>([\s\S]*?)<\/caption>/.exec(tb), ax = cap ? (jraTxt(cap[1]).match(/\d+/g) || []).map(Number) : [];
    for (const m of tb.matchAll(/<th[^>]*>([\s\S]*?)<\/th>\s*<td[^>]*>([\s\S]*?)<\/td>/g)) if (/^\d+$/.test(jraTxt(m[1]))) out.push([ax, +jraTxt(m[1]), m[2]]);
  }
  return out;
}
function jraWide(html) {
  const out = {}, g = (td, c) => { const m = new RegExp('<span class="' + c + '">([\\s\\S]*?)</span>').exec(td); return m ? jraNum(m[1]) : null; };
  for (const [ax, u, td] of jraRows(html, "wide")) { const lo = g(td, "min"), hi = g(td, "max"); if (ax.length === 1 && lo) out[[ax[0], u].sort((a, b) => a - b).join("-")] = [lo, hi || lo]; }
  return out;
}
function jraTrio(html) {
  const out = {};
  for (const [ax, u, td] of jraRows(html, "fuku3")) { const v = jraNum(td); if (ax.length === 2 && v) out[ax.concat(u).sort((a, b) => a - b).join("-")] = v; }
  return out;
}
// 「10時29分現在オッズ」-> 時刻。締め切った後の「最終オッズ」は見た時刻。どちらも無ければ null
function jraTime(html, nowIso) {
  for (const [, c] of String(html || "").matchAll(/<div class="cell time">([\s\S]*?)<\/div>/g)) {
    const t = jraTxt(c), m = /^(\d{1,2})時(\d{1,2})分現在オッズ$/.exec(t);
    if (m) return nowIso.slice(0, 11) + m[1].padStart(2, "0") + ":" + m[2].padStart(2, "0") + ":00+09:00";
    if (t === "最終オッズ") return nowIso;
  }
  return null;
}
// ---- JRA公式のページの読み取り ここまで ----
// 3連複の全部の組 -> 2頭の組ごとの強さ(keiba.py の trio_pair_sums・アプリの trioPairSums と同じ)
function pairSums(trio) {
  const s = {};
  for (const k of Object.keys(trio)) {
    const us = k.split("-"), o = trio[k];
    if (us.length !== 3 || !(o > 1)) continue;
    for (const [a, b] of [[0, 1], [0, 2], [1, 2]]) { const key = us[a] + "-" + us[b]; s[key] = (s[key] || 0) + 1 / o; }
  }
  const out = {};
  for (const k of Object.keys(s)) if (s[k] >= TRIO_PAIR_MIN) out[k] = Math.round(s[k] * 1e5) / 1e5;
  return out;
}

// ---- 時刻(日本時間) ----
const jstNow = (ms) => new Date((ms == null ? Date.now() : ms) + 9 * 3600e3);
const day8 = (ms) => jstNow(ms).toISOString().slice(0, 10).replace(/-/g, "");
const isoJst = (ms) => jstNow(ms).toISOString().slice(0, 19) + "+09:00";
// その日の HH:MM(日本時間)の時刻(ミリ秒)
const startMs = (day, hhmm) => Date.UTC(+day.slice(0, 4), +day.slice(4, 6) - 1, +day.slice(6, 8), +hhmm.slice(0, 2) - 9, +hhmm.slice(3, 5));

// 見るレース: 発走まで lo〜hi 分。前に見てから 間隔 がたっているもの
function dueRaces(list, day, now, last, win) {
  const [lo, hi] = win;
  return list.filter((r) => {
    const m = (startMs(day, r.start) - now) / 60000;
    if (!(m >= lo && m <= hi)) return false;
    const every = m <= NEAR_MIN ? NEAR_SEC : FAR_SEC;
    return !last[r.id] || (now - last[r.id]) / 1000 >= every;
  }).sort((a, b) => a.start.localeCompare(b.start));
}
// latest.json に載せるレース: これからのレースと、発走から KEEP_AFTER_MIN 分以内
function latestOf(snap, list, day, now) {
  const out = {};
  for (const r of list) {
    const m = (startMs(day, r.start) - now) / 60000;
    if (snap[r.id] && m >= -KEEP_AFTER_MIN) out[r.id] = snap[r.id];
  }
  return out;
}

module.exports = { jraDays, jraRaces, jraWin, jraWide, jraTrio, jraTime, officialTime, parseWin, parseWide, parseTrio, pairSums, dueRaces, latestOf, startMs, isoJst, day8 };

// ---- ここから実行 ----
if (require.main === module) {
  const argv = process.argv.slice(2);
  const arg = (name) => { const a = argv.find((x) => x.startsWith("--" + name + "=")); return a ? a.slice(name.length + 3) : ""; };
  const DRY = argv.includes("--dry");
  const OUT = arg("out") || (argv.includes("--out") ? argv[argv.indexOf("--out") + 1] : "");
  const WORK = arg("work") || path.join(__dirname, "..", "..", "work");
  const WIN = arg("win") ? arg("win").split(",").map(Number) : [0, 35];
  const t0 = Date.now();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const readJson = (f, d) => { try { return JSON.parse(fs.readFileSync(f, "utf8")); } catch (e) { return d; } };
  const writeJson = (f, o) => { fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, JSON.stringify(o)); };

  async function getJson(url) {
    const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), 15000);
    try {
      const r = await fetch(url, { headers: { "User-Agent": UA }, signal: ctl.signal });
      if (!r.ok) throw new Error("HTTP " + r.status);
      return await r.json();
    } finally { clearTimeout(t); }
  }

  // JRA公式のページ(Shift_JIS)。cname を POST する
  let jraBad = 0;
  async function jraPage(cname) {
    if (!cname) return null;
    const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), 12000);
    try {
      const r = await fetch(JRA_URL, { method: "POST", signal: ctl.signal, body: "cname=" + encodeURIComponent(cname),
        headers: { "User-Agent": UA, "Content-Type": "application/x-www-form-urlencoded" } });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const html = new TextDecoder("shift_jis").decode(await r.arrayBuffer());
      jraBad = 0;
      return html;
    } catch (e) { jraBad++; throw e; } finally { clearTimeout(t); await sleep(WAIT_MS); }
  }
  // レースのページの cname は、その日のうちは同じ。work/jra-YYYYMMDD.json に覚えておく(無ければ 入口 → 開催日 とたどる。10分に1回まで)
  async function jraLinks(rid, day) {
    const f = path.join(WORK, "jra-" + day + ".json"), c = readJson(f, { links: {}, tried: {} }), v = rid.slice(4, 6);
    if (!c.links[rid + ":1"] && !(Date.now() - (c.tried[v] || 0) < 10 * 60e3)) {
      c.tried[v] = Date.now();
      try { Object.assign(c.links, jraRaces(await jraPage(jraDays(await jraPage(JRA_ENTRY))[day + v]))); } finally { if (!DRY) writeJson(f, c); }
    }
    return c.links;
  }
  // JRA公式から1レース分。単勝・ワイドのどちらかが取れない・時刻が分からないときは null(netkeiba から取る)
  async function fromJra(rid, day) {
    if (jraBad >= 2) return null;             // 続けて取れなければ、この回はもう見に行かない
    try {
      const L = await jraLinks(rid, day), p1 = await jraPage(L[rid + ":1"]), win = jraWin(p1);
      if (!Object.keys(win).length) return null;
      const p5 = await jraPage(L[rid + ":5"]), wide = jraWide(p5);
      if (!Object.keys(wide).length) return null;
      const p7 = await jraPage(L[rid + ":7"]), trio = jraTrio(p7), now = isoJst(Date.now());
      const ts = [p1, p5].concat(Object.keys(trio).length ? [p7] : []).map((h) => jraTime(h, now));
      return ts.every(Boolean) ? { win, wide, trio, off: ts.sort()[0], by: "JRA" } : null;
    } catch (e) { console.log("JRA公式から取れない(" + e.message + ")。netkeiba から取る"); return null; }
  }
  async function fromNk(rid) {
    const j1 = await getJson(API + "&race_id=" + rid + "&type=1"); await sleep(WAIT_MS);
    const j5 = await getJson(API + "&race_id=" + rid + "&type=5"); await sleep(WAIT_MS);
    const j7 = await getJson(API + "&race_id=" + rid + "&type=7"); await sleep(WAIT_MS);
    // off = 何時何分のオッズか。3つのうちいちばん古い時刻
    return { win: parseWin(j1), wide: parseWide(j5), trio: parseTrio(j7), off: [j1, j5, j7].map(officialTime).filter(Boolean).sort()[0] || null, by: "netkeiba" };
  }

  // レースの一覧(中央だけ)。work/races-YYYYMMDD.json に覚えておく
  async function loadList(day) {
    const f = path.join(WORK, "races-" + day + ".json");
    const c = readJson(f, null);
    if (c && (Date.now() - c.at) / 60000 < LIST_EVERY_MIN) return c.list;
    let j = null, why = "";
    for (const base of [PAGES, RAW]) {
      try { j = await getJson(base + day + ".json?t=" + Date.now()); break; } catch (e) { why = e.message; }
    }
    if (!j) {
      if (c) { console.log("レースの一覧を取り直せず(前のものを使う): " + why); return c.list; }
      console.log("レースの一覧が取れない(" + why + ")。今日の出馬表がまだ無いか、ネットにつながっていない");
      return null;
    }
    const list = Object.values(j.races || {}).filter((r) => r.center === "jra" && r.venue && r.start && r.id)
      .map((r) => { const p = r.pred || {}, hs = p.horses || [], push = {}, push2 = {}, names = {};
        for (const h of hs) { if (h.push != null) push[h.umaban] = h.push; if (h.push2 != null) push2[h.umaban] = h.push2; }
        for (const h of r.horses || []) if (h.name) names[h.umaban] = h.name;
        return { id: r.id, venue: r.venue, rno: r.rno, start: r.start,
          pair: ["A", "B"].includes(p.verdict) && p.honmei && p.taikou ? [p.honmei, p.taikou] : null,
          // 通知の買い目に使う(pc/notify.js): 予想の ◎○・買い目・後押し、取消、馬名
          pred: { verdict: p.verdict, honmei: p.honmei, taikou: p.taikou, bets: (p.bets || []).map((b) => ({ type: b.type, combos: b.combos })), push, push2 },
          gone: (r.horses || []).filter((h) => h.scratched).map((h) => h.umaban), names }; });
    if (!DRY) writeJson(f, { at: Date.now(), list });
    return list;
  }

  // 後押しの式(境目・組の式の土台)。work/push_model.json に覚えておく
  async function loadPush() {
    const f = path.join(WORK, "push_model.json"), c = readJson(f, null);
    if (c && (Date.now() - c.at) / 60000 < PUSH_EVERY_MIN) return c.m;
    for (const base of [PAGES, RAW]) {
      try {
        const m = await getJson(base.replace(/days\/$/, "push_model.json") + "?t=" + Date.now());
        const keep = { cuts: m.cuts, pair_base: m.pair_base };
        if (!DRY) writeJson(f, { at: Date.now(), m: keep });
        return keep;
      } catch (e) { /* 次を試す */ }
    }
    return c ? c.m : null;
  }

  (async () => {
    const now = Date.now(), day = arg("day") || day8(now);
    const list = await loadList(day);
    if (list == null) { console.log("changed=0"); return; }
    if (!list.length) { console.log(day + " は中央の開催が無い"); console.log("noraces=1"); return; }
    const stF = path.join(WORK, "odds-state.json"), snF = path.join(WORK, "snap-" + day + ".json");
    const st = readJson(stF, {}), last = st.day === day ? st.last || {} : {};
    const snap = readJson(snF, {});
    const due = dueRaces(list, day, now, last, WIN);
    let got = 0;
    const fresh = [];
    for (const r of due) {
      if (Date.now() - t0 > BUDGET_MS) { console.log("持ち時間切れ。残りは次の回へ"); break; }
      try {
        const { win, wide, trio, off, by } = await fromJra(r.id, day) || await fromNk(r.id);
        last[r.id] = Date.now();
        if (!Object.keys(win).length || !Object.keys(wide).length) { console.log(r.venue + r.rno + "R: オッズがまだ無い"); continue; }
        const old = snap[r.id];
        if (old && old.off && off && off < old.off) {      // JRA公式が取れず、netkeiba の数字の方が古い → 前に取った分のまま
          console.log(r.venue + r.rno + "R: " + by + " は " + off.slice(11, 16) + " 時点で、手元(" + old.off.slice(11, 16) + ")の方が新しい"); fresh.push(r.id); continue;
        }
        const s = { at: isoJst(Date.now()), off, by, start: r.start, odds: win, wide, tp: pairSums(trio) };
        if (r.pair) {      // モデルが買うレースは、3連複◎-○-x のオッズも(買い目のオッズとして出す)
          s.trio = {};
          for (const k of Object.keys(trio)) { const us = k.split("-").map(Number); if (r.pair.every((u) => us.includes(u))) s.trio[k] = trio[k]; }
        }
        snap[r.id] = s; got++; fresh.push(r.id);
        const m = Math.round((startMs(day, r.start) - Date.now()) / 60000);
        console.log(r.venue + r.rno + "R(発走まで" + m + "分): 単勝 " + Object.keys(win).length + "頭・ワイド " + Object.keys(wide).length + "組・3連複 " + Object.keys(trio).length + "組" + "(" + (by === "JRA" ? "JRA公式" : by) + (off ? " " + off.slice(11, 16) + " 時点" : "") + ")");
      } catch (e) { console.log(r.venue + r.rno + "R: 取れない(" + e.message + ")"); }
    }
    // 発走まで3分(設定)を切ったレースの買い目を通知する(送れなくても、オッズの記録は続ける)
    if (fresh.length) {
      try {
        const pm = await loadPush();
        await notify.notifyDue({ list, snap, fresh, day, now: Date.now(), work: DRY ? path.join(WORK, "dry") : WORK, pm,
          send: DRY ? async (m) => console.log("(--dry なので送らない) " + m.title + "\n" + m.message) : null });
      } catch (e) { console.log("通知の処理に失敗(オッズの記録は続ける): " + e.message); }
    }
    if (DRY) { console.log("見るレース " + due.length + " / 取れた " + got + "(--dry なので書かない)"); console.log("changed=0"); return; }
    writeJson(stF, { day, last });
    if (got) writeJson(snF, snap);
    if (OUT && got) {
      writeJson(path.join(OUT, "latest.json"), { updated: isoJst(Date.now()), date: day, source: "PC", races: latestOf(snap, list, day, Date.now()) });
      writeJson(path.join(OUT, "snap", day + ".json"), { updated: isoJst(Date.now()), date: day, source: "PC", races: snap });
    }
    console.log("changed=" + (got ? 1 : 0));
  })().catch((e) => { console.log("失敗: " + (e && e.stack || e)); console.log("changed=0"); process.exitCode = 1; });
}

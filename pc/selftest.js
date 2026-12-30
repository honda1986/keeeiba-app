// selftest.js — pc/odds.js の読み取りと時刻の計算を、ネットにつながずに確かめる(install.ps1 が呼ぶ)
//   node pc/selftest.js      全部通れば終了コード 0
"use strict";
const assert = require("assert");
const O = require("./odds.js");
let n = 0;
const t = (name, fn) => { try { fn(); n++; console.log("  ○ " + name); } catch (e) { console.log("  × " + name + ": " + e.message); process.exitCode = 1; } };

t("単勝を読む(人気が無ければオッズの低い順)", () => {
  const j = { data: { odds: { "1": { "01": ["2.4", "", "1"], "02": ["15.0", "", "3"], "10": ["4.5", "", "2"], "11": ["0.0", "", ""] } } } };
  assert.deepStrictEqual(O.parseWin(j), { "1": [2.4, 1], "2": [15, 3], "10": [4.5, 2] });
  assert.deepStrictEqual(O.parseWin({ data: { odds: { "1": { "01": ["3.0", "", ""], "02": ["1.5", "", ""] } } } }), { "1": [3, 2], "2": [1.5, 1] });
  assert.deepStrictEqual(O.parseWin({}), {});
});
t("ワイドを読む(小さい馬番-大きい馬番 → 下限・上限)", () => {
  const j = { data: { odds: { "5": { "0102": ["2.0", "2.4", "1"], "0310": ["1,234.5", "1,300.0", "9"], "0204": ["0.0", "0.0", ""] } } } };
  assert.deepStrictEqual(O.parseWide(j), { "1-2": [2, 2.4], "3-10": [1234.5, 1300] });
});
t("3連複を読んで、組ごとの強さにする(keiba.py の trio_pair_sums と同じ)", () => {
  const j = { data: { odds: { "7": { "010203": ["5.0", "", "1"], "010204": ["10.0", "", "2"], "010304": ["20.0", "", "3"], "020304": ["40.0", "", "4"], "010210": ["1,000.0", "", "9"] } } } };
  const trio = O.parseTrio(j);
  assert.deepStrictEqual(trio, { "1-2-3": 5, "1-2-4": 10, "1-3-4": 20, "2-3-4": 40, "1-2-10": 1000 });
  assert.deepStrictEqual(O.pairSums(trio), { "1-2": 0.301, "1-3": 0.25, "2-3": 0.225, "1-4": 0.15, "2-4": 0.125, "3-4": 0.075 });
});
t("見るレース: 発走まで35分以内。8分前からは毎回、それより前は5分おき", () => {
  const day = "20261114", now = O.startMs(day, "10:00");
  const list = [{ id: "a", start: "10:05" }, { id: "b", start: "10:30" }, { id: "c", start: "10:40" }, { id: "d", start: "09:59" }];
  assert.deepStrictEqual(O.dueRaces(list, day, now, {}, [0, 35]).map((r) => r.id), ["a", "b"]);
  // a は1分前に見た(8分以内なので50秒たてば見る)、b は1分前に見た(5分おきなのでまだ)
  assert.deepStrictEqual(O.dueRaces(list, day, now, { a: now - 60e3, b: now - 60e3 }, [0, 35]).map((r) => r.id), ["a"]);
  assert.deepStrictEqual(O.dueRaces(list, day, now, { a: now - 30e3, b: now - 300e3 }, [0, 35]).map((r) => r.id), ["b"]);
});
t("latest.json に載せるのは、これからのレースと発走から20分以内", () => {
  const day = "20261114", now = O.startMs(day, "10:00");
  const list = [{ id: "a", start: "09:30" }, { id: "b", start: "09:45" }, { id: "c", start: "10:10" }, { id: "d", start: "11:00" }];
  const snap = { a: 1, b: 2, c: 3 };
  assert.deepStrictEqual(O.latestOf(snap, list, day, now), { b: 2, c: 3 });
});
t("時刻(日本時間)", () => {
  assert.strictEqual(O.startMs("20261114", "09:00"), Date.UTC(2026, 10, 14, 0, 0));
  assert.strictEqual(O.isoJst(Date.UTC(2026, 10, 14, 0, 5, 7)), "2026-11-14T09:05:07+09:00");
  assert.strictEqual(O.day8(Date.UTC(2026, 10, 13, 15, 0)), "20261114");
});
// ---- 通知(pc/notify.js。2026-11-27) ----
const N = require("./notify.js");
t("後押しの買い目: 1番人気の後押しが弱いレースで、2頭とも3着内の式の上5%の馬 × 2番人気(その馬が2番人気なら3番人気)", () => {
  const od = { 1: 2.5, 2: 4.0, 3: 6.0, 4: 12.0, 5: 25.0 };
  const p2 = { 1: 0.5, 2: 0.3, 4: 0.2, 5: 0.4 };
  assert.deepStrictEqual(N.oshi2Picks({ 1: -0.5 }, p2, od, -0.3, 0.15), [{ u: 2, mate: 3, fav: 1, mate2: null }, { u: 4, mate: 2, fav: 1, mate2: null }]);  // 5 は20倍超え
  assert.deepStrictEqual(N.oshi2Picks({ 1: 0.1 }, p2, od, -0.3, 0.15), []);                                  // 1番人気の後押しが弱くない
  assert.deepStrictEqual(N.oshi2Picks({}, p2, od, -0.3, 0.15), []);                                          // 1番人気の後押しが無い
  assert.deepStrictEqual(N.oshi2Picks({ 1: -0.5 }, { 4: 0.2 }, { 1: 2, 4: 12 }, -0.3, 0.15), []);             // 5頭いない
  assert.deepStrictEqual(N.oshi2Picks({ 1: -0.5 }, p2, Object.assign({}, od, { 1: 2.0 }), -0.3, 0.15), []);   // 1番人気が2.0倍以下は買わない
  // オッズの線に 5% の余裕(2026-12-30〜): 1番人気 2.1倍以下・後押しの馬 19.0倍より上・1番人気と2番人気の差が 5% 未満は買わない
  assert.strictEqual(N.oshi2Picks({ 1: -0.5 }, p2, Object.assign({}, od, { 1: 2.1 }), -0.3, 0.15).length, 0);
  assert.strictEqual(N.oshi2Picks({ 1: -0.5 }, p2, Object.assign({}, od, { 1: 2.11 }), -0.3, 0.15).length, 2);
  assert.deepStrictEqual([19.0, 19.1].map((o) => N.oshi2Picks({ 1: -0.5 }, p2, Object.assign({}, od, { 4: o }), -0.3, 0.15).length), [2, 1]);
  assert.strictEqual(N.oshi2Picks({ 1: -0.5 }, p2, Object.assign({}, od, { 1: 3.9 }), -0.3, 0.15).length, 0);
  // 足す相手(2026-12-07): x と組んだ確率がいちばん高い馬(2番人気を除く)。test_keiba の test_oshi2_mate2 と同じ
  const pp = { "1-2": 0.5, "2-3": 0.6, "2-4": 0.4, "2-5": 0.1, "1-4": 0.3, "3-4": 0.35, "4-5": 0.05 };
  assert.deepStrictEqual(N.oshi2Picks({ 1: -0.5 }, p2, od, -0.3, 0.15, pp).map((x) => [x.u, x.mate, x.mate2]), [[2, 3, 1], [4, 2, 3]]);
  assert.strictEqual(N.oshi2Mate2({ "1-2": 0.3, "2-3": 0.3 }, 2, []), 1);                 // 同じなら馬番の小さい方
  assert.strictEqual(N.oshi2Mate2({ "1-2": 0.3 }, 2, [1]), null);
  assert.strictEqual(N.oshi2Mate2(null, 2, []), null);
});
t("1番人気の単勝(候補): 1番人気に押があれば知らせる。前に「全部」で作った設定なら知らせる", () => {
  const od = { 1: 2.5, 2: 4.0, 3: 6.0, 4: 12.0, 5: 25.0 };
  assert.deepStrictEqual(N.favpPick({ 1: 0.14 }, { 1: 0.1 }, od, 0.1375, 0.1438), { u: 1, lv: 1 });      // 1着の式が上1割
  assert.deepStrictEqual(N.favpPick({ 1: 0 }, { 1: 0.15 }, od, 0.1375, 0.1438), { u: 1, lv: 2 });         // 2頭とも3着内の式が上5%
  assert.strictEqual(N.favpPick({ 2: 0.5 }, { 2: 0.5 }, od, 0.1375, 0.1438), null);                       // 1番人気でない馬の押
  assert.strictEqual(N.favpPick({ 1: 0.5 }, {}, { 1: 2, 2: 3 }, 0.1375, 0.1438), null);                   // 5頭いない
  const race = { id: "202605050811", venue: "東京", rno: 11, start: "15:40", names: { 1: "ア" } };
  assert.ok(N.message(race, "20261129", 3, { od, oshi: [], model: [], favp: { u: 1, lv: 1 } }).message.startsWith("1番人気の単勝(候補) 1(ア 2.5倍。押のマークつき)"));
  const fs = require("fs"), path = require("path"), cp = require("child_process");
  const f = path.join(fs.mkdtempSync(path.join(require("os").tmpdir(), "kbconf-")), "notify.json");
  const kinds = (c) => { fs.writeFileSync(f, JSON.stringify(c)); return cp.execFileSync(process.execPath, ["-e", "console.log(require(process.argv[1]).config().kinds.join())", path.join(__dirname, "notify.js")], { env: Object.assign({}, process.env, { KEIBA_NOTIFY_CONF: f }), encoding: "utf8" }).trim(); };
  assert.strictEqual(kinds({ ntfy_topic: "x", kinds: ["oshi", "evw", "model"] }), "oshi,model,favp");
  assert.strictEqual(kinds({ ntfy_topic: "x", kinds: ["oshi"] }), "oshi");
  assert.strictEqual(kinds({ ntfy_topic: "x", kinds: ["oshi", "model"], kinds_v: 2 }), "oshi,model");
  fs.rmSync(path.dirname(f), { recursive: true });
});
t("JRA公式のオッズのページ: 単勝・ワイド・3連複・時刻・リンク(2026-12-26。見本は test_keiba.py の test_jra_odds と同じ)", () => {
  const now = "2026-12-26T10:45:07+09:00", head = (x) => '<div class="cell time"><strong>10時55分</strong></div><div class="cell time"><strong>' + x + "</strong></div>";
  const row = (u, o) => '<tr>\n<td class="waku" rowspan="1"><img alt="枠1白" /></td><td class="num">' + u + '</td>\n<td class="odds_tan">' + o + '</td><td class="odds_fuku"><span class="min">1.1</span></td></tr>';
  const win = head("10時43分現在オッズ") + "<table>" + row(1, "2.5") + row(2, "<strong>1,234.5</strong>") + row(3, "取消") + row(4, "2.5") + "</table>";
  assert.deepStrictEqual(O.jraWin(win), { 1: [2.5, 1], 4: [2.5, 2], 2: [1234.5, 3] });
  const c = (u, a, b) => '<tr> <th scope="row">' + u + '</th> <td class="odds"><span class="inner"><span class="min">' + a + '</span><span class="cap">-</span><span class="max">' + b + "</span></span></td></tr>";
  assert.deepStrictEqual(O.jraWide('<table class="basic narrow-xy wide"> <caption>2</caption> ' + c(4, "3.1", "3.4") + c(10, "1,020.0", "1,031.5") + c(11, "", "") + "</table>"), { "2-4": [3.1, 3.4], "2-10": [1020, 1031.5] });
  assert.deepStrictEqual(O.jraTrio('<table class="basic narrow-xy fuku3">\n<caption>1-4</caption><tr><th scope="row">10</th><td>15.2</td></tr><tr><th scope="row">11</th><td>取消</td></tr></table>'), { "1-4-10": 15.2 });
  assert.deepStrictEqual([win, head("最終オッズ"), "", head("前日最終オッズ")].map((x) => O.jraTime(x, now)), ["2026-12-26T10:43:00+09:00", now, null, null]);
  assert.deepStrictEqual(O.jraDays("'pw15orl00092026050720261226/84' 'pw15orl00062026050820261227/94'"), { 2026122609: "pw15orl00092026050720261226/84", 2026122706: "pw15orl00062026050820261227/94" });
  assert.deepStrictEqual(O.jraRaces("'pw151ouS309202605070520261226Z/A1' 'pw157ouS309202605070520261226Z99/A7'"), { "202609050705:1": "pw151ouS309202605070520261226Z/A1", "202609050705:7": "pw157ouS309202605070520261226Z99/A7" });
});
t("何時時点のオッズか: netkeiba の時刻を読んで、通知に付ける(2026-12-26)", () => {
  assert.strictEqual(O.officialTime({ data: { official_datetime: "2026-12-26 09:11:40" } }), "2026-12-26T09:11:40+09:00");
  assert.strictEqual(O.officialTime({ status: "limit", data: "" }), null);
  const race = { id: "202605050811", venue: "東京", rno: 11, start: "15:40", names: {} }, pk = { od: { 1: 2.5 }, oshi: [], model: [], favp: { u: 1, lv: 1 } };
  assert.ok(N.message(race, "20261129", 3, pk, null, "2026-11-29T15:31:20+09:00").message.endsWith("(オッズは 15:31 時点。締切は発走2分前)"));
  assert.ok(N.message(race, "20261129", 3, pk).message.endsWith("\n(締切は発走2分前)"));
});
t("送れないときの知らせ: 10分続いたら1日1回。送れたら数え直す。前の日の失敗は数えない(2026-12-26)", () => {
  const R = require("./runner.js"), d = "20261226", t0 = 1e12, m = 60e3, st = {};
  const go = (min, ok, day) => { const x = R.noteSend(st, ok, t0 + min * m, day || d); if (x) st.alertDay = day || d; return x; };
  assert.deepStrictEqual([go(0, false), go(9, false), go(10, false), go(11, false), go(300, false)], [false, false, true, false, false]);
  assert.deepStrictEqual([go(301, true), go(302, false), go(311, false), go(312, false)], [false, false, false, true]);
  assert.deepStrictEqual([go(1000, false, "20261227"), go(1009, false, "20261227"), go(1010, false, "20261227")], [false, false, true]);
  assert.ok(!/ntfy|token|github_pat/i.test(JSON.stringify(R.ALERT)));
});
t("通知の中身: 買い目が無ければ送らない。種類を絞れる。期待値ワイドは送らない(2026-12-25)", () => {
  assert.deepStrictEqual(Object.keys(N.racePicks({ pred: { verdict: "見送り" } }, { odds: {}, wide: {}, tp: {} }, null)), ["od", "oshi", "model", "favp"]);
  const race = { id: "202605050811", venue: "東京", rno: 11, start: "15:40", names: { 3: "ア", 7: "イ" } };
  const pk = { od: { 1: 1.8, 3: 2.1, 7: 12.3 }, oshi: [{ u: 7, mate: 3, fav: 1, mate2: 1 }], model: [{ type: "3連複", combos: [[1, 4, 8]] }] };
  const m = N.message(race, "20261129", 3, pk);
  assert.strictEqual(m.title, "東京11R 15:40 発走3分前");
  assert.ok(m.message.includes("後押し 馬連・ワイド 3-7(7 イ 12.3倍 × 3 ア 2.1倍。1番人気 1 の後押しが弱い)") && m.message.includes("モデル 3連複 1-4-8"));
  assert.ok(m.message.includes("後押し 足したワイド 1-7(7 × 1 1.8倍。組むと式がいちばん強い)"));
  assert.ok(m.click.endsWith("#d=20261129&r=202605050811"));
  assert.strictEqual(N.message(race, "20261129", 3, { od: {}, oshi: [], model: [] }), null);
  assert.strictEqual(N.message(race, "20261129", 3, { od: {}, oshi: pk.oshi, model: [] }, ["model"]), null);
  assert.ok(!N.message(race, "20261129", 3, pk, ["oshi"]).message.includes("モデル"));
});
(async () => {
  // 通知する時: 発走まで3分を切ったレースを1回だけ。この回でオッズを取ったレースだけ。送り先はにせもの
  const os = require("os"), fs = require("fs"), path = require("path");
  const work = fs.mkdtempSync(path.join(os.tmpdir(), "kbnotify-"));
  const day = "20261129", now = O.startMs(day, "15:37");
  const pred = { verdict: "A", honmei: 1, taikou: 2, bets: [{ type: "3連複", combos: [[1, 2, 3]] }], push: {}, push2: {} };
  const list = [{ id: "r1", venue: "東京", rno: 11, start: "15:40", pred }, { id: "r2", venue: "東京", rno: 12, start: "15:50", pred },
                { id: "r3", venue: "京都", rno: 11, start: "15:39", pred }];
  const s = { odds: { 1: [2, 1], 2: [3, 2], 3: [5, 3], 4: [9, 4], 5: [20, 5] }, wide: {}, tp: {} };
  const snap = { r1: s, r2: s, r3: s }, sent = [];
  const go = (fresh, at) => N.notifyDue({ list, snap, fresh, day, now: at, work, pm: null, send: async (m) => sent.push(m.title),
    cfg: { topic: "x", server: "", minutes: 3, kinds: ["oshi", "evw", "model"] } });
  try {
    await go(["r1", "r2"], now);                    // r1 は3分前 → 送る。r2 は13分前 → まだ。r3 はこの回で取っていない
    assert.deepStrictEqual(sent, ["東京11R 15:40 発走3分前"]);
    await go(["r1", "r2", "r3"], now + 60e3);       // r1 は送ったので送らない。r3(1分前)を送る
    assert.deepStrictEqual(sent, ["東京11R 15:40 発走3分前", "京都11R 15:39 発走1分前"]);
    n++; console.log("  ○ 通知する時: 発走まで3分を切ったレースを1回だけ(この回でオッズを取ったものだけ)");
  } catch (e) { console.log("  × 通知する時: " + e.message); process.exitCode = 1; }
  console.log(process.exitCode ? "自己テスト: 失敗あり" : "自己テスト: " + n + " 個とも通りました");
})();

/* オフライン用: 初回に全ファイルを保存し、以後は保存したものを使う。
   中身を変えたら VERSION を上げる（上げると端末側も新しい版に入れ替わる）。 */
const VERSION = "ucmp-v2";
const FILES = ["./", "index.html", "manifest.json", "icon-192.png", "icon-512.png", "fuhyo/p03.png", "fuhyo/p04.png", "fuhyo/p05.png", "fuhyo/p06.png", "fuhyo/p07.png", "fuhyo/p08.png", "fuhyo/p09.png", "fuhyo/p10.png", "fuhyo/p11.png", "fuhyo/p12.png", "fuhyo/p13.png", "fuhyo/p14.png", "fuhyo/p15.png", "fuhyo/p16.png", "fuhyo/p17.png", "fuhyo/p18.png", "fuhyo/p19.png", "fuhyo/p20.png", "fuhyo/p21.png", "fuhyo/p22.png", "fuhyo/p23.png", "fuhyo/p24.png", "fuhyo/p25.png", "fuhyo/p26.png", "fuhyo/p27.png", "fuhyo/p28.png", "fuhyo/p29.png", "fuhyo/p30.png", "fuhyo/p31.png", "fuhyo/p32.png", "fuhyo/p33.png", "fuhyo/p34.png", "fuhyo/p35.png", "fuhyo/p36.png", "fuhyo/p37.png", "fuhyo/p38.png", "fuhyo/p39.png", "fuhyo/p40.png", "fuhyo/p41.png", "fuhyo/p42.png", "fuhyo/p43.png", "fuhyo/p44.png", "fuhyo/p45.png", "fuhyo/p46.png", "fuhyo/p47.png", "fuhyo/p48.png", "fuhyo/p49.png", "fuhyo/p50.png", "fuhyo/p51.png", "fuhyo/p52.png", "fuhyo/p53.png", "fuhyo/p54.png"];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(VERSION).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== VERSION).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  e.respondWith(
    caches.match(e.request, {ignoreSearch: true}).then(hit => hit || fetch(e.request).then(res => {
      if (res.ok && new URL(e.request.url).origin === location.origin) {
        const copy = res.clone(); caches.open(VERSION).then(c => c.put(e.request, copy));
      }
      return res;
    }).catch(() => caches.match("index.html")))
  );
});

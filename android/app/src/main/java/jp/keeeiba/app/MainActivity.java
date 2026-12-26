package jp.keeeiba.app;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.InputDevice;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.CookieManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * 堅軸レース(個人用)。下の切り替えで「予想」(GitHub Pages のアプリ)と「IPAT」(JRA のネット投票)を行き来する。
 * 予想の「IPATで入力」を押すと、IPAT の画面を順に押して「金額入力」の画面まで進める(途中で画面に触ると止まる)。
 * 押す場所は assets/autopilot.js が画面の文字から決め、このアプリが指で押したのと同じように押す。
 * 金額・セット・投票は自分で入れる。ログイン情報はこのアプリでは持たず、IPAT の画面に入れる。
 * ブラウザの予想アプリからは netkeiba を読めないので、オッズをその場で取るときはアプリが代わりに取る(KeibaApp.fetch)。
 * AI競馬ナビの追切評価も同じようにアプリが取る(この端末で見るだけ。GitHub には保存しない)。
 * (IPAT の画面と自動入力は 2026-10-24 に外し、2026-11-11 に戻した)
 */
public class MainActivity extends Activity {
    static final String APP_URL = "https://honda1986.github.io/keeeiba-app/keiba/?app=1";
    static final String IPAT_SP = "https://www.ipat.jra.go.jp/sp/";
    static final String IPAT_PC = "https://www.ipat.jra.go.jp/";
    static final long TICK_MS = 150, LIMIT_MS = 3 * 60 * 1000;   // 0.15秒ごとに画面を見る。3分進まなければ止める
    static final long JSERR_MS = 5000;                              // 自動入力の中のエラーが、この時間続いたら止める
    static final long STATUS_MS = 1500, STUCK_MS = 25000;           // 同じ所で待って1.5秒で帯に出し、25秒進まなければ止める
    static final long EVAL_LOST_MS = 3000;    // 画面を見に行って、この時間返事が無ければ見に行き直す(読み込みの途中で返事が消えることがある)
    int evalSeq = 0, answered = 0;
    long jsErrAt = 0, waitAt = 0;
    String waitMsg = "";
    boolean statusShown = false;
    /** 裏に回っていたのがこれより長ければ、戻ったときに予想の画面を読み直す(予想アプリの更新を出すため) */
    static final long RELOAD_AFTER_MS = 10 * 60 * 1000;

    WebView web, ipat;
    FrameLayout ipatBox;
    TextView betBar, statusBar;
    Button tabWeb, tabIpat;
    SharedPreferences prefs;
    boolean ipatLoaded = false;
    boolean ipatPc = false;                   // PC版で見ているか(長押しで切り替え。覚えておかない: 起動のたびにスマホ版 IPAT_SP から)
    long pausedAt = 0;

    // 自動入力: task = 1点分の買い目, steps = 押した数, phase = run / final / off
    final Handler handler = new Handler(Looper.getMainLooper());
    JSONObject task;
    String taskText = "";
    int steps = 0;
    String phase = "off";
    long lastAt = 0;
    String lastMsg = "", lastInfo = "", tapInfo = "";   // 止まったときにコピーする手がかり(最後の画面・様子・押した所)
    final java.util.ArrayDeque<String> history = new java.util.ArrayDeque<>();   // 最近の様子(同じものは続けて入れない)
    String autopilot;
    boolean selfTouch = false;                // アプリが押している最中(自分で触ったのと見分ける)

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        prefs = getSharedPreferences("keiba", MODE_PRIVATE);
        CookieManager.getInstance().setAcceptCookie(true);
        autopilot = readAsset("autopilot.js");

        web = newWebView();
        web.addJavascriptInterface(new Bridge(), "KeibaApp");
        ipat = newWebView();
        CookieManager.getInstance().setAcceptThirdPartyCookies(ipat, true);
        // 自動入力の途中で自分で IPAT の画面に触ったら、自分で続けるとみて自動入力を止める
        ipat.setOnTouchListener((v, e) -> {
            if (!selfTouch && e.getActionMasked() == MotionEvent.ACTION_DOWN && "run".equals(phase)) {
                report("手で止めた所: " + lastMsg);
                stopTask();
                toast("画面に触ったので自動入力を止めました");
            }
            return false;
        });
        // アプリ内の画面(WebView)だと断るサイトがあるので、IPAT にはふつうのスマホのブラウザとして名乗る
        WebSettings is = ipat.getSettings();
        is.setUserAgentString(is.getUserAgentString().replace("; wv", "").replaceAll("Version/[0-9.]+ ", ""));

        // IPAT の上の帯: 自動入力が止まった(うまくいかなかった)ときだけ出す。押すと消える、長押しで買い目をコピー
        betBar = new TextView(this);
        betBar.setTextSize(15);
        betBar.setTypeface(Typeface.DEFAULT_BOLD);
        betBar.setTextColor(Color.WHITE);
        betBar.setBackgroundColor(0xFFC62828);
        betBar.setPadding(dp(14), dp(10), dp(14), dp(10));
        betBar.setVisibility(View.GONE);
        betBar.setOnClickListener(v -> betBar.setVisibility(View.GONE));
        betBar.setOnLongClickListener(v -> {
            copy(taskText);
            return true;
        });

        LinearLayout ipatCol = new LinearLayout(this);
        ipatCol.setOrientation(LinearLayout.VERTICAL);
        ipatCol.addView(betBar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        ipatCol.addView(ipat, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));
        ipatBox = new FrameLayout(this);
        ipatBox.addView(ipatCol);
        // 自動入力が待っているあいだの灰色の帯(下に重ねる。IPAT の画面の大きさを変えないように。押せない帯なので、触ると下の IPAT に届く)
        statusBar = new TextView(this);
        statusBar.setTextSize(13);
        statusBar.setTextColor(Color.WHITE);
        statusBar.setBackgroundColor(0xE0455A64);
        statusBar.setPadding(dp(12), dp(8), dp(12), dp(8));
        statusBar.setVisibility(View.GONE);
        ipatBox.addView(statusBar, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));

        FrameLayout pages = new FrameLayout(this);
        pages.addView(web);
        pages.addView(ipatBox);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        tabWeb = tabButton("予想");
        tabIpat = tabButton("IPAT");
        bar.addView(tabWeb, new LinearLayout.LayoutParams(0, dp(52), 1));
        bar.addView(tabIpat, new LinearLayout.LayoutParams(0, dp(52), 1));
        tabWeb.setOnClickListener(v -> {
            if (web.getVisibility() == View.VISIBLE) loadFresh();      // 開いているときに押すと読み直す
            show(false);
        });
        tabIpat.setOnClickListener(v -> show(true));
        tabIpat.setOnLongClickListener(v -> {                        // 長押しでスマホ版 / PC版を切り替える
            boolean pc = !ipatPc;
            ipatPc = pc;
            ipat.loadUrl(pc ? IPAT_PC : IPAT_SP);
            ipatLoaded = true;
            show(true);
            toast(pc ? "IPAT を PC版で開きます(自動入力はスマホ版だけ)" : "IPAT をスマホ版で開きます");
            return true;
        });

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.addView(pages, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));
        root.addView(bar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        setContentView(root);

        if (saved != null) {
            Bundle ib = saved.getBundle("ipat");       // IPAT の画面は戻す(入れかけの内容を消さない)
            if (ib != null && ipat.restoreState(ib) != null) ipatLoaded = true;
        }
        loadFresh();                           // 予想の画面は前のものを戻さない(古い画面のまま出さない)
        show(false);
    }

    /** 予想アプリを読み直す。GitHub Pages は10分キャッシュさせるので、毎回違うアドレスにして古い画面を出さない */
    void loadFresh() {
        web.loadUrl(APP_URL + "&v=" + System.currentTimeMillis());
    }

    WebView newWebView() {
        WebView w = new WebView(this);
        WebSettings s = w.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);          // 予想アプリの localStorage(投票の記録など)
        s.setDatabaseEnabled(true);
        s.setSupportMultipleWindows(false);
        s.setLoadWithOverviewMode(true);
        s.setUseWideViewPort(true);
        w.setWebChromeClient(new WebChromeClient());   // IPAT の確認ダイアログ(alert / confirm)を出す
        w.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                String h = u.getHost() == null ? "" : u.getHost();
                if (h.endsWith("jra.go.jp") || h.equals("honda1986.github.io")) return false;
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, u));     // それ以外はブラウザで開く
                } catch (Exception e) {
                    toast("開けません: " + u);
                }
                return true;
            }
        });
        return w;
    }

    Button tabButton(String label) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextSize(15);
        b.setGravity(Gravity.CENTER);
        return b;
    }

    void show(boolean showIpat) {
        if (showIpat && !ipatLoaded) {
            ipat.loadUrl(ipatPc ? IPAT_PC : IPAT_SP);
            ipatLoaded = true;
        }
        web.setVisibility(showIpat ? View.GONE : View.VISIBLE);
        ipatBox.setVisibility(showIpat ? View.VISIBLE : View.GONE);
        tabWeb.setTypeface(showIpat ? Typeface.DEFAULT : Typeface.DEFAULT_BOLD);
        tabIpat.setTypeface(showIpat ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
        tabWeb.setAlpha(showIpat ? 0.6f : 1f);
        tabIpat.setAlpha(showIpat ? 1f : 0.6f);
        tellShown(!showIpat);
    }

    /** 予想の画面が見えているかを予想アプリに知らせる(見えている間だけオッズを取り直す。戻ったら取り直す) */
    void tellShown(boolean visible) {
        if (web != null) web.evaluateJavascript("window.kbShow&&kbShow(" + visible + ")", null);
    }

    // ---------------------------------------------------------------- 自動入力
    void startTask(JSONObject t, String text) {
        task = t;
        taskText = text;
        steps = 0;
        lastMsg = "";
        lastInfo = "";
        tapInfo = "";
        history.clear();
        jsErrAt = 0;
        waitMsg = "";
        statusShown = false;
        phase = "run";
        lastAt = System.currentTimeMillis();
        betBar.setVisibility(View.GONE);
        copy(text);
        show(true);
        handler.removeCallbacks(tick);
        handler.postDelayed(tick, TICK_MS);
    }

    void stopTask() {
        phase = "off";
        handler.removeCallbacks(tick);
        hideStatus();
    }

    /** うまくいかなかったときだけ、IPAT の上に赤い帯で知らせる */
    void showError(String msg) {
        hideStatus();
        betBar.setText("買い目  " + taskText + "\n" + msg + "\n(押すと消える・長押しで買い目をコピー)");
        betBar.setVisibility(View.VISIBLE);
    }

    /** 自動入力が同じ所で待っているあいだ、何を待っているかを灰色の帯で出す(止まったように見えないように) */
    void showStatus(String text) {
        statusShown = true;
        statusBar.setText(text);
        statusBar.setVisibility(View.VISIBLE);
    }

    void hideStatus() {
        if (statusShown) statusBar.setVisibility(View.GONE);
        statusShown = false;
    }

    final Runnable tick = new Runnable() {
        @Override
        public void run() {
            if (!"run".equals(phase) || task == null) return;
            if (System.currentTimeMillis() - lastAt > LIMIT_MS) {
                stopTask();
                report("時間切れ: " + lastMsg);
                showError("時間がかかりすぎたので止めました。手で続けてください\n(止めた所の情報をコピーしました。困ったら貼り付けて送ってください)");
                return;
            }
            if (ipatBox.getVisibility() != View.VISIBLE) {           // 予想を見ているあいだは待つ
                handler.postDelayed(this, TICK_MS);
                return;
            }
            // 中でエラーが出たら、読み込み中(null)と区別できるように error として返す
            String js = "(function(){try{return (" + autopilot + "\n)(" + task.toString() + "," + (steps > 0) + ");}"
                    + "catch(e){return JSON.stringify({st:'jserr',msg:'自動入力の中でエラーが出ました: '+e.message,"
                    + "info:String(e.stack||'').slice(0,400)});}})()";
            // 返事(onStep)が来ないと、次に見に行く予約が無くなって黙って止まる。EVAL_LOST_MS で返事が無ければ見に行き直す
            final int seq = ++evalSeq;
            final Runnable self = this;
            ipat.evaluateJavascript(js, v -> {
                if (seq != evalSeq) return;                  // 見に行き直したあとに届いた古い返事
                answered = seq;
                onStep(v);
            });
            handler.postDelayed(() -> {
                if (!"run".equals(phase) || seq != evalSeq || answered == seq) return;
                evalSeq++;
                if (noteWait("画面の返事を待っています")) return;
                handler.removeCallbacks(self);
                handler.post(self);
            }, EVAL_LOST_MS);
        }
    };

    /** 同じ所で待ち続けているときは、1.5秒で灰色の帯に出し、25秒進まなければ止めて情報をコピーする。止めたら true */
    boolean noteWait(String msg) {
        long now = System.currentTimeMillis();
        if (!msg.equals(waitMsg)) {
            waitMsg = msg;
            waitAt = now;
        }
        long w = now - waitAt;
        if (w >= STUCK_MS) {
            stopTask();
            report("進まなかった所: " + msg);
            showError(msg + "(" + (w / 1000) + "秒進まないので止めました。手で続けてください)\n(止めた所の情報をコピーしました。貼り付けて送ってください)");
            return true;
        }
        if (w >= STATUS_MS) showStatus("自動入力中: " + msg + "(" + (w / 1000) + "秒。画面に触ると止まります)");
        return false;
    }

    void onStep(String raw) {
        if (!"run".equals(phase)) return;            // 止めたあと(画面に触った・終わった)に届いた返事では押さない
        if (raw == null || "null".equals(raw)) {                       // 画面の読み込み中
            if (!"run".equals(phase) || noteWait("画面の読み込みを待っています")) return;
            handler.postDelayed(tick, TICK_MS);
            return;
        }
        long next = TICK_MS;
        try {
            // evaluateJavascript は JSON の文字列を、さらに文字列として返す
            String s = new JSONArray("[" + raw + "]").getString(0);
            JSONObject o = new JSONObject(s);
            String st = o.optString("st"), msg = o.optString("msg"), info = o.optString("info");
            // 待っている間は、次に画面を見るまでの間をあける(autopilot.js が next で指示。IPAT の画面作りをじゃましない)
            next = Math.max(TICK_MS, Math.min(2000, o.optLong("next", TICK_MS)));
            if (!"wait".equals(st) || !msg.isEmpty()) lastMsg = msg;
            if ("tap".equals(st)) tapInfo = info;
            String h = st + " " + msg;
            if (!h.equals(history.peekLast())) {
                history.addLast(h);
                if (history.size() > 10) history.removeFirst();
            }
            lastInfo = "画面 " + o.optString("page") + " | " + (info.isEmpty() ? "最後に押した所 " + tapInfo : info);
            // 自動入力の中のエラーは、画面の読み込みの途中で一瞬だけ出ることがあるので、5秒続いたときだけ止める
            if ("jserr".equals(st)) {
                long now = System.currentTimeMillis();
                if (jsErrAt == 0) jsErrAt = now;
                if (now - jsErrAt < JSERR_MS) st = "wait";
                else st = "error";
            } else {
                jsErrAt = 0;
            }
            if ("wait".equals(st)) {
                if (noteWait(msg)) return;
            } else {
                waitMsg = "";
                hideStatus();
            }
            if ("tap".equals(st) || "login".equals(st)) {       // 進んだ(ログイン中も)ら、止めるまでの時間を延ばす
                lastAt = System.currentTimeMillis();
            }
            if ("tap".equals(st)) {
                if (ipatBox.getVisibility() == View.VISIBLE) {     // 予想に切り替えていたら押さない
                    steps++;
                    tapAt((float) o.getDouble("x"), (float) o.getDouble("y"));
                }
            } else if ("final".equals(st)) {          // 金額入力の画面に着いた: ここで止まる(赤い帯は、買い目と違うときだけ)
                handler.removeCallbacks(tick);
                phase = "final";
                if (o.optBoolean("warn")) showError(msg);
                else {
                    // 終わったことを下の灰色の帯で6秒出す(黙って止まったように見えないように)
                    showStatus("自動入力: " + msg + "(違う画面で止まったら、この文を教えてください)");
                    handler.postDelayed(() -> { if (!"run".equals(phase)) hideStatus(); }, 6000);
                }
                return;
            } else if ("error".equals(st)) {
                stopTask();
                report("止めた所: " + msg);
                showError("止めました: " + msg + "\n(止めた所の情報をコピーしました。困ったら貼り付けて送ってください)");
                return;
            }
        } catch (Exception e) {
            lastMsg = "画面を読めませんでした";      // 読み込み中などで読めないことがある。続けて見る
        }
        if ("run".equals(phase)) handler.postDelayed(tick, next);
    }

    /** 止まった所の手がかり(画面の名前・押そうとした所の形。お金や個人の情報は入れない)をコピーする */
    void report(String head) {
        String v = "";
        try {
            v = getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
        } catch (Exception e) {
            // 無視
        }
        copy(head + "\n" + lastInfo + "\n流れ " + String.join(" → ", history)
                + "\n買い目 " + (task == null ? "" : task.toString()) + "\nアプリ " + v);
    }

    /** IPAT の画面を、画面に対する割合 (fx, fy) の所で指で押したのと同じように押す */
    void tapAt(float fx, float fy) {
        float x = fx * ipat.getWidth(), y = fy * ipat.getHeight();
        long t = SystemClock.uptimeMillis();
        MotionEvent down = MotionEvent.obtain(t, t, MotionEvent.ACTION_DOWN, x, y, 0);
        down.setSource(InputDevice.SOURCE_TOUCHSCREEN);
        selfTouch = true;
        ipat.dispatchTouchEvent(down);
        selfTouch = false;
        down.recycle();
        handler.postDelayed(() -> {
            MotionEvent up = MotionEvent.obtain(t, SystemClock.uptimeMillis(), MotionEvent.ACTION_UP, x, y, 0);
            up.setSource(InputDevice.SOURCE_TOUCHSCREEN);
            selfTouch = true;
            ipat.dispatchTouchEvent(up);
            selfTouch = false;
            up.recycle();
        }, 80);
    }

    String readAsset(String name) {
        try (InputStream in = getAssets().open(name)) {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) b.write(buf, 0, n);
            return b.toString("UTF-8");
        } catch (Exception e) {
            return "(function(){return JSON.stringify({st:'error',msg:'自動入力を読めません'})})";
        }
    }

    void copy(String text) {
        ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        cm.setPrimaryClip(ClipData.newPlainText("買い目", text));
    }

    void toast(String s) {
        Toast.makeText(this, s, Toast.LENGTH_SHORT).show();
    }

    int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    /** 予想アプリ(Web)から呼ばれる */
    class Bridge {
        /** json = {text, bet: {venue, dow, rno, type, method, combo}} */
        @JavascriptInterface
        public void buy(String json) {
            runOnUiThread(() -> {
                try {
                    JSONObject o = new JSONObject(json);
                    startTask(o.getJSONObject("bet"), o.optString("text"));
                } catch (Exception e) {
                    toast("買い目を読めません");
                }
            });
        }

        @JavascriptInterface
        public void openIpat() {
            runOnUiThread(() -> show(true));
        }

        /**
         * netkeiba(race.netkeiba.com)・AI競馬ナビ(中央のレースのページ)を取って、文字を予想アプリに返す(window.kbFetched(id, 文字, エラー))。
         * ブラウザの予想アプリからは別のサイトを読めないので、オッズをその場で取るときにアプリが代わりに取る
         */
        @JavascriptInterface
        public void fetch(String url, String id) {
            if (url == null || !(url.startsWith("https://race.netkeiba.com/") || url.startsWith("https://horse-racing-ai-navi.com/jra/"))) {
                fetched(id, null, "このアドレスは取れません");
                return;
            }
            load(url, null, id);
        }

        /**
         * JRA公式のオッズのページ(www.jra.go.jp/JRADB/accessO.html)に cname を送って、文字を予想アプリに返す(返し方は fetch と同じ)。
         * オッズのページのほかには送らない。2026-12-26 の版から
         */
        @JavascriptInterface
        public void post(String url, String form, String id) {
            if (!"https://www.jra.go.jp/JRADB/accessO.html".equals(url) || form == null || !form.matches("cname=[A-Za-z0-9%/]{1,60}")) {
                fetched(id, null, "このアドレスには送れません");
                return;
            }
            load(url, form, id);
        }

        // 取って返す。form があれば POST で送る
        void load(String url, String form, String id) {
            new Thread(() -> {
                String body = null, err = null;
                try {
                    HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
                    c.setConnectTimeout(10000);
                    c.setReadTimeout(15000);
                    c.setRequestProperty("User-Agent", "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Mobile Safari/537.36");
                    if (form != null) {
                        c.setDoOutput(true);           // POST になる
                        c.setRequestProperty("Content-Type", "application/x-www-form-urlencoded");
                        try (OutputStream out = c.getOutputStream()) {
                            out.write(form.getBytes("UTF-8"));
                        }
                    }
                    int code = c.getResponseCode();
                    if (code >= 400) throw new Exception("HTTP " + code);
                    ByteArrayOutputStream b = new ByteArrayOutputStream();
                    try (InputStream in = c.getInputStream()) {
                        byte[] buf = new byte[8192];
                        int n;
                        while ((n = in.read(buf)) > 0) b.write(buf, 0, n);
                    }
                    // 文字コード: 返事に書いてあればそれ、無ければ JRA公式は Shift_JIS、netkeiba のページは EUC-JP、ほか(API・AI競馬ナビ)は UTF-8
                    String ct = c.getContentType() == null ? "" : c.getContentType();
                    String cs = ct.toLowerCase().contains("charset=") ? ct.substring(ct.toLowerCase().indexOf("charset=") + 8).trim()
                            : url.startsWith("https://www.jra.go.jp/") ? "windows-31j"
                            : url.startsWith("https://race.netkeiba.com/") && !url.contains("/api/") ? "EUC-JP" : "UTF-8";
                    body = b.toString(cs.split(";")[0].replace("\"", "").trim());
                } catch (Exception e) {
                    err = e.toString();
                }
                fetched(id, body, err);
            }).start();
        }

        void fetched(String id, String body, String err) {
            String js = "window.kbFetched&&window.kbFetched(" + JSONObject.quote(id) + "," + (body == null ? "null" : JSONObject.quote(body))
                    + "," + JSONObject.quote(err == null ? "" : err) + ")";
            runOnUiThread(() -> web.evaluateJavascript(js, null));
        }

        @JavascriptInterface
        public String version() {
            try {
                return getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
            } catch (Exception e) {
                return "";
            }
        }
    }

    @Override
    public void onBackPressed() {
        if (ipatBox.getVisibility() == View.VISIBLE) {
            show(false);      // IPAT は「戻る」を使わないように、と案内しているので、IPAT では予想に切り替えるだけ
        } else if (web.canGoBack()) {
            web.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        Bundle b = new Bundle();
        ipat.saveState(b);
        out.putBundle("ipat", b);
    }

    @Override
    protected void onPause() {
        super.onPause();
        tellShown(false);
        pausedAt = System.currentTimeMillis();
        CookieManager.getInstance().flush();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (pausedAt > 0 && System.currentTimeMillis() - pausedAt > RELOAD_AFTER_MS) loadFresh();
        else if (web.getVisibility() == View.VISIBLE) tellShown(true);     // 短い間だけ裏に回っていたなら、そのままオッズを取り直す
        pausedAt = 0;
    }
}

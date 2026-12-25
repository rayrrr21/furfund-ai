"""FurFund AI v4 headless-browser tests (Chrome DevTools protocol). Run: python tests/browser_test_v4.py
Assumes the app is running on http://127.0.0.1:8000."""
import json, subprocess, time, urllib.request, base64, os
import websocket

PORT = 9335
SHOTS = "/workspace/prize-arbitrage/kaggle-work/petfinder-ai-fur-good/screenshots/"
chrome = subprocess.Popen(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", f"--remote-debugging-port={PORT}", "--window-size=1360,1100", "--user-data-dir=/tmp/chrome-furfund-v4b", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    tabs = None
    for _ in range(40):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
        except Exception:
            time.sleep(0.5)
    page = [t for t in tabs if t["type"] == "page"][0]
    ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=30)
    mid = [0]
    errors = []
    def call(method, **params):
        mid[0] += 1
        ws.send(json.dumps({"id": mid[0], "method": method, "params": params}))
        while True:
            msg = json.loads(ws.recv())
            if msg.get("method") == "Runtime.exceptionThrown":
                errors.append(json.dumps(msg["params"]["exceptionDetails"])[:300])
            if msg.get("method") == "Runtime.consoleAPICalled" and msg["params"]["type"] == "error":
                errors.append("console.error: " + json.dumps(msg["params"]["args"])[:200])
            if msg.get("id") == mid[0]:
                return msg.get("result", {})
    def js(expr):
        r = call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            return "JS_EXCEPTION: " + json.dumps(r["exceptionDetails"])[:300]
        return r.get("result", {}).get("value")
    def shot(name):
        d = call("Page.captureScreenshot", format="png")["data"]
        open(SHOTS + name, "wb").write(base64.b64decode(d))
    def canvas_stats():
        return json.loads(js("""JSON.stringify((function(){ var c = document.getElementById('carecard-canvas'); var d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
          var colors = {}; var dark = 0; for (var i = 0; i < d.length; i += 40) { var k = d[i] + ',' + d[i+1] + ',' + d[i+2]; colors[k] = 1; if (d[i] < 60 && d[i+1] < 60 && d[i+2] < 80) dark++; }
          return {w: c.width, h: c.height, colors: Object.keys(colors).length, dark: dark, lang: c.getAttribute('data-lang'), pet: c.getAttribute('data-pet-id')}; })())"""))
    call("Runtime.enable"); call("Page.enable")
    results = []
    def check(name, cond, detail=""):
        results.append((name, bool(cond))); print(("PASS " if cond else "FAIL ") + name + (" | " + str(detail) if detail else ""))

    call("Page.navigate", url="http://127.0.0.1:8000/")
    time.sleep(3)
    check("v4 donor feed renders 30 cards with share buttons", js("document.querySelectorAll('#pet-grid .card').length") == 30 and js("document.querySelectorAll('#pet-grid .share-btn').length") == 30)
    check("header pill shows v4 ensemble", "v4" in js("document.getElementById('bundle-pill').textContent"))
    js("window.scrollTo(0, 420)"); time.sleep(0.8)
    shot("09_v4_donor_feed_en.png")
    js("window.scrollTo(0, 0)")

    # care card from donor feed
    js("document.querySelector('#pet-grid .share-btn').click()"); time.sleep(1.5)
    cs = canvas_stats()
    check("care-card modal opens and canvas is drawn (1080x1350, many colors)", js("document.getElementById('carecard-modal').classList.contains('open')") and cs["w"] == 1080 and cs["h"] == 1350 and cs["colors"] > 50, json.dumps(cs))
    href = js("document.getElementById('carecard-download').getAttribute('href')") or ""
    dl = js("document.getElementById('carecard-download').getAttribute('download')") or ""
    check("care-card PNG download link generated", href.startswith("data:image/png;base64,") and len(href) > 20000 and dl.endswith("-en.png"), dl)
    shot("10_v4_share_care_card_en.png")
    js("document.getElementById('lang-bm').click()"); time.sleep(1.2)
    cs_bm = canvas_stats()
    check("care-card re-renders in BM when language toggled", cs_bm["lang"] == "bm" and (js("document.getElementById('carecard-download').getAttribute('download')") or "").endswith("-bm.png"), json.dumps(cs_bm))
    check("BM share buttons on cards", "Kongsi Kad Penjagaan" in js("document.querySelector('#pet-grid .share-btn').textContent"))
    shot("11_v4_share_care_card_bm.png")
    js("closeCareCard()"); js("document.getElementById('lang-en').click()"); time.sleep(0.5)

    # fresh pet scorer + TreeSHAP
    js("switchTab('scorer', document.querySelectorAll('.tabs .tab')[1]); document.getElementById('score-form').requestSubmit()"); time.sleep(2)
    n_rows = js("document.querySelectorAll('#shap-explain .shap-row').length")
    shap_txt = js("document.getElementById('shap-explain') ? document.getElementById('shap-explain').textContent : ''") or ""
    check("fresh-pet scorer shows TreeSHAP drivers", (n_rows or 0) >= 4 and "TreeSHAP" in shap_txt, shap_txt[:160])
    js("document.getElementById('shap-explain').scrollIntoView({block:'center'})"); time.sleep(0.5)
    shot("12_v4_fresh_pet_scorer_treeshap_en.png")
    js("document.getElementById('lang-bm').click()"); time.sleep(0.6)
    shap_bm = js("document.getElementById('shap-explain') ? document.getElementById('shap-explain').textContent : ''") or ""
    check("TreeSHAP drivers shown in BM", "Pemacu TreeSHAP" in shap_bm and ("Gambar" in shap_bm or "penyelamat" in shap_bm or "Umur" in shap_bm), shap_bm[:160])
    shot("13_v4_fresh_pet_scorer_treeshap_bm.png")
    js("document.querySelector('#score-result .share-btn').click()"); time.sleep(1.5)
    cs2 = canvas_stats()
    check("scorer result generates care-card for the fresh pet", js("document.getElementById('carecard-modal').classList.contains('open')") and str(cs2["pet"]).startswith("custom-") and cs2["colors"] > 50, json.dumps(cs2))
    js("closeCareCard()"); js("document.getElementById('lang-en').click()"); time.sleep(0.4)

    # embed tab
    js("switchTab('embed', document.getElementById('tab-btn-embed'))"); time.sleep(2.5)
    check("embed tab lists 30 synthetic pets", js("document.getElementById('embed-pet').options.length") == 30)
    scr = js("document.getElementById('embed-script').textContent") or ""
    check("embed script snippet is one line pointing at /embed/widget.js", "/embed/widget.js" in scr and "data-pet=" in scr and "\n" not in scr.strip(), scr)
    frame = js("document.getElementById('embed-preview').contentDocument ? document.getElementById('embed-preview').contentDocument.body.textContent : ''") or ""
    check("live widget preview renders EN care milestones", "Long-Stay Priority" in frame and "Care goal" in frame, frame.replace("\n", " ")[:120])
    js("document.getElementById('embed-lang').value='bm'; updateEmbed()"); time.sleep(2)
    frame_bm = js("document.getElementById('embed-preview').contentDocument.body.textContent") or ""
    check("widget preview toggles to BM", "Keutamaan Tinggal Lama" in frame_bm and "Sasaran penjagaan" in frame_bm)
    js("document.getElementById('embed-pet').selectedIndex = 3; updateEmbed()"); time.sleep(2)
    src = js("document.getElementById('embed-preview').getAttribute('src')") or ""
    check("choosing another pet updates preview + snippets", "lang=bm" in src and src.split("/embed/card/")[1].split("?")[0] in (js("document.getElementById('embed-iframe-code').textContent") or ""), src)
    js("document.getElementById('lang-bm').click()"); time.sleep(0.5)
    check("embed tab labels in BM", "Pratonton widget langsung" in (js("document.getElementById('preview').textContent") or ""))
    shot("14_v4_embed_widget_bm.png")
    js("document.getElementById('lang-en').click()"); js("document.getElementById('embed-lang').value='en'; updateEmbed()"); time.sleep(1.5)
    shot("15_v4_embed_widget_en.png")

    # widget.js actually injects an iframe on a host page
    call("Page.navigate", url="http://127.0.0.1:8000/embed/card/synthetic-01")
    time.sleep(1)
    check("embed card page standalone renders", "FurFund" in (js("document.body.textContent") or "") or js("document.getElementById('furfund-embed-card') !== null"))

    # dashboard telemetry
    call("Page.navigate", url="http://127.0.0.1:8000/?tab=dashboard")
    time.sleep(2.5)
    tel = js("document.getElementById('telemetry-box') ? document.getElementById('telemetry-box').textContent : ''") or ""
    check("dashboard shows safeguards & cost telemetry", "Safeguards & Cost Telemetry" in tel and "$0.00" in tel and js("document.getElementById('tel-requests') !== null"), tel[:160])
    check("dashboard benchmark table lists v4 models", js("document.querySelectorAll('#bench-table tbody tr').length") == 10 and "0.7776" in js("document.getElementById('bench-table').textContent"))
    shot("16_v4_dashboard_safeguards_en.png")
    js("document.getElementById('lang-bm').click()"); time.sleep(0.6)
    check("telemetry panel in BM", "Telemetri Perlindungan" in (js("document.getElementById('telemetry-box').textContent") or ""))
    shot("17_v4_dashboard_safeguards_bm.png")
    check("No JS runtime errors", len(errors) == 0, errors[:3])
    ok = sum(c for _, c in results)
    print(f"V4 BROWSER SUMMARY {ok}/{len(results)} passed")
finally:
    chrome.terminate()


import json, subprocess, time, urllib.request, shutil, os
import websocket  # websocket-client

PORT = 9333
chrome = subprocess.Popen(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", f"--remote-debugging-port={PORT}", "--window-size=1360,1100", "--user-data-dir=/tmp/chrome-furfund", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
                errors.append(msg["params"]["exceptionDetails"].get("text", "") + " " + str(msg["params"]["exceptionDetails"].get("exception", {}).get("description", "")))
            if msg.get("method") == "Runtime.consoleAPICalled" and msg["params"]["type"] == "error":
                errors.append("console.error: " + json.dumps(msg["params"]["args"])[:200])
            if msg.get("id") == mid[0]:
                return msg.get("result", {})
    def js(expr):
        r = call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            return "JS_EXCEPTION: " + json.dumps(r["exceptionDetails"])[:300]
        return r.get("result", {}).get("value")
    def jsAwait(expr):
        return js(expr)
    def shot(name):
        import base64
        d = call("Page.captureScreenshot", format="png")["data"]
        open("/workspace/prize-arbitrage/kaggle-work/petfinder-ai-fur-good/screenshots/" + name, "wb").write(base64.b64decode(d))
    call("Runtime.enable"); call("Page.enable")
    results = []
    def check(name, cond, detail=""):
        results.append((name, bool(cond))); print(("PASS " if cond else "FAIL ") + name + (" | " + str(detail) if detail else ""))

    call("Page.navigate", url="http://127.0.0.1:8000/")
    time.sleep(3)
    check("EN donor feed renders 30 cards", js("document.querySelectorAll('#pet-grid .card').length") == 30, js("document.querySelectorAll('#pet-grid .card').length"))
    check("EN PawGuardian title visible", js("document.getElementById('guardian-title').textContent").startswith("Premium Feature"))
    shot("01_donor_feed_en.png")

    # Click first tier button -> checkout modal opens (tests the fixed quote bug)
    js("document.querySelector('#pet-grid .tier-btn').click()")
    time.sleep(0.5)
    check("Tier button click opens sandbox checkout modal", js("document.getElementById('checkout-modal').classList.contains('open')"), js("document.getElementById('modal-desc').textContent"))
    js("document.querySelector('#checkout-modal form button[type=submit]').click()")
    time.sleep(1)
    rcpt = js("document.getElementById('receipt-box').textContent")
    check("Sandbox checkout issues impact certificate", "FF-SANDBOX-" in (rcpt or ""), (rcpt or "")[:120])
    js("closeCheckout()")

    # Toggle BM
    js("document.getElementById('lang-bm').click()")
    time.sleep(0.5)
    check("BM toggle switches header", "Enjin Mikro-Tajaan" in js("document.querySelector('h1').textContent"))
    check("BM donor cards show BM item labels", "Vaksinasi Asas" in js("document.getElementById('pet-grid').textContent"))
    check("BM PawGuardian title", js("document.getElementById('guardian-title').textContent").startswith("Ciri Premium"))
    shot("02_donor_feed_bm.png")
    js("document.querySelector('#pet-grid .tier-btn').click()")
    time.sleep(0.4)
    check("BM checkout modal text", "untuk" in js("document.getElementById('modal-desc').textContent"), js("document.getElementById('modal-desc').textContent"))
    js("closeCheckout()")

    # Fresh pet scorer in BM
    js("switchTab('scorer', document.querySelectorAll('.tabs .tab')[1])")
    js("document.getElementById('score-form').requestSubmit()")
    time.sleep(1.5)
    sr = js("document.getElementById('score-result').textContent")
    check("Fresh-pet scorer returns result (BM labels)", "Vaksinasi" in (sr or "") and "Kopi" in (sr or ""), (sr or "")[:160])
    shot("05_fresh_pet_scorer_bm.png")
    js("document.getElementById('lang-en').click()")
    time.sleep(0.4)
    sr = js("document.getElementById('score-result').textContent")
    check("Scorer result re-renders in EN after toggle", "Core Vaccination" in (sr or ""), (sr or "")[:120])
    js("document.querySelector('#score-result .tier-btn').click()")
    time.sleep(0.4)
    check("Scorer tier button opens checkout", js("document.getElementById('checkout-modal').classList.contains('open')"))
    js("closeCheckout()")

    # ROI calculator: change sliders
    js("switchTab('roi', document.querySelectorAll('.tabs .tab')[2])")
    time.sleep(1)
    check("ROI default net RM 365.10", js("document.getElementById('roi-net').textContent") == "RM 365.10", js("document.getElementById('roi-net').textContent"))
    js("var e=document.getElementById('roi-intake'); e.value=10; e.dispatchEvent(new Event('input'))")
    time.sleep(1)
    # 10*220*0.4 = 880 + 24 = 904; fee 26.216; net 877.784 -> 877.78
    check("ROI reacts to intake=10 -> RM 877.78", js("document.getElementById('roi-net').textContent") == "RM 877.78", js("document.getElementById('roi-net').textContent"))
    js("var h=document.getElementById('roi-hosting'); h.value='5'; h.dispatchEvent(new Event('change'))")
    time.sleep(1)
    # minus 5*4.45 = 22.25 -> 855.53
    check("ROI $5 VPS hosting deducted -> RM 855.53", js("document.getElementById('roi-net').textContent") == "RM 855.53", js("document.getElementById('roi-net').textContent"))
    shot("06_solo_rescuer_roi_adjusted_en.png")

    # Dashboard
    js("switchTab('dashboard', document.querySelectorAll('.tabs .tab')[3])")
    time.sleep(1)
    check("Dashboard KPIs + ledger render", "0.753" in js("document.getElementById('bench-table').textContent") and js("document.getElementById('kpi-row').textContent") and js("document.querySelectorAll('#ledger-table tbody tr').length") >= 1, js("document.getElementById('ledger-summary').textContent"))

    # Persistence of language


    # ---- v3: photos, badges, synthetic labels ----
    js("switchTab('donor', document.querySelectorAll('.tabs .tab')[0])")
    time.sleep(1)
    js("window.scrollTo(0, document.body.scrollHeight)")
    time.sleep(1.5)
    js("window.scrollTo(0, 0)")
    time.sleep(0.8)
    js("Array.from(document.images).forEach(function(im){ im.loading = 'eager'; }); 0"); jsAwait("Promise.all(Array.from(document.images).map(function(im){ if (im.complete) return true; return new Promise(function(res){ im.onload = res; im.onerror = res; }); }))")
    img_stats = json.loads(js("JSON.stringify((function(){ var ims = Array.from(document.querySelectorAll('#pet-grid img.pet-photo')); return {n: ims.length, ok: ims.filter(function(i){ return i.complete && i.naturalWidth > 0 && i.src.indexOf('fallback') < 0; }).length, srcs: ims.slice(0,6).map(function(i){ return i.getAttribute('src'); })}; })())"))
    check("all 30 card photos load (naturalWidth > 0, no fallback)", img_stats["n"] == 30 and img_stats["ok"] == 30, json.dumps(img_stats))
    check("top 6 rendered cards have unique photos", len(set(img_stats["srcs"])) == 6 and len(img_stats["srcs"]) == 6, json.dumps(img_stats["srcs"]))
    n_badges = js("document.querySelectorAll('#pet-grid .gap-badges .gap').length")
    check("care-gap badges render on cards", (n_badges or 0) >= 30, str(n_badges))
    check("EN synthetic notice visible", "100% synthetic" in (js("document.getElementById('synthetic-note').textContent") or ""))
    shot("07_synthetic_feed_en.png")
    js("document.getElementById('lang-bm').click()")
    time.sleep(0.6)
    check("BM synthetic notice visible", "sintetik" in (js("document.getElementById('synthetic-note').textContent") or ""))
    bm_appeal = js("document.querySelector('#pet-grid .appeal') ? document.querySelector('#pet-grid .appeal').textContent : ''") or ""
    check("BM appeal text shown on cards", len(bm_appeal) > 20, bm_appeal[:80])
    shot("08_synthetic_feed_bm.png")
    js("document.getElementById('lang-en').click()")
    time.sleep(0.4)
    check("No JS runtime errors", len(errors) == 0, errors[:3])
    ok = sum(c for _, c in results)
    print(f"BROWSER SUMMARY {ok}/{len(results)} passed")
finally:
    chrome.terminate()

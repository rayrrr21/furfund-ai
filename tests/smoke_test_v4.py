"""FurFund AI v4 API/UI smoke tests (extends the v2/v3 checks). Run: python tests/smoke_test_v4.py"""
import json, subprocess, time, urllib.request, urllib.error, os, signal

base = "/workspace/prize-arbitrage/kaggle-work/petfinder-ai-fur-good"
results = []

def req(method, path, body=None, port=7860, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=20) as resp:
            return resp.status, resp.read().decode(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), dict(e.headers)

def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))

def start(port, extra_env=None):
    env = dict(os.environ, PORT=str(port))
    env.update(extra_env or {})
    proc = subprocess.Popen(["bash", base + "/start.sh"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            req("GET", "/api/health", port=port); break
        except Exception:
            time.sleep(0.5)
    return proc

proc = start(7860)
try:
    st, body, _ = req("GET", "/api/health")
    h = json.loads(body)
    check("health reports version 4.0.0 + v4 ensemble + bundle size", st == 200 and h.get("version") == "4.0.0" and "ensemble" in h.get("model", "") and h["model_bundle_mb"] < 5, body)

    st, html, _ = req("GET", "/")
    check("UI has Embed tab + preview iframe", 'id="tab-btn-embed"' in html and 'id="embed-preview"' in html)
    check("UI has care-card canvas modal", 'id="carecard-canvas"' in html and 'id="carecard-download"' in html)
    check("UI has telemetry panel", 'id="telemetry-box"' in html)
    check("UI has BM strings for v4 features", "Kongsi Kad Penjagaan" in html and "Benamkan di PetFinder.my" in html and "Pemacu TreeSHAP" in html)

    # ---- v4 model + TreeSHAP explanations on fresh inputs ----
    fresh = {"Name": "Kopi", "Type": 1, "Age": 36, "Breed1": 307, "Vaccinated": 2, "Dewormed": 2, "Sterilized": 2, "Health": 2, "PhotoAmt": 0,
             "State": 41326, "Description": "Rescued stray with minor paw injury, gentle and needs vet care.", "is_solo_rescuer": True}
    st, body, _ = req("POST", "/api/score", fresh)
    d = json.loads(body)
    ex = d.get("explanation", {})
    check("v4 /api/score fresh input returns ensemble probability", st == 200 and d.get("model_version") == "4.0.0" and 0 < d["p_long_stay"] < 1
          and set(d.get("ensemble_components", {})) == {"lightgbm", "hist_gradient_boosting", "logistic_regression"}, f"p={d.get('p_long_stay')} ms={d.get('inference_ms')}")
    comp = d.get("ensemble_components", {})
    blend = 0.40 * comp.get("lightgbm", 0) + 0.25 * comp.get("hist_gradient_boosting", 0) + 0.35 * comp.get("logistic_regression", 0)
    check("ensemble probability equals weighted blend of components", abs(blend - d["p_long_stay"]) < 1e-3, f"blend={blend:.4f} p={d['p_long_stay']}")
    check("TreeSHAP explanation has risk drivers + protective factors with EN + BM labels",
          len(ex.get("top_risk_drivers", [])) >= 1 and all(g.get("label_en") and g.get("label_bm") for g in ex.get("all_groups", [])) and "TreeSHAP" in ex.get("method", ""),
          json.dumps(ex.get("top_risk_drivers", [])[:2], ensure_ascii=False))
    base_plus = ex.get("base_value_log_odds", 0) + sum(g["log_odds"] for g in ex.get("all_groups", []))
    import math
    check("TreeSHAP values are additive (base + sum = LightGBM log-odds)", abs(1 / (1 + math.exp(-base_plus)) - ex.get("lightgbm_probability", -1)) < 2e-3,
          f"reconstructed={1 / (1 + math.exp(-base_plus)):.4f} lgb={ex.get('lightgbm_probability')}")
    check("score latency with explanations < 30 ms (server-side)", d["inference_ms"] < 30, f"{d['inference_ms']} ms")
    bm_fresh = dict(fresh, Description="Anak kucing comel yang belum divaksin dan belum dimandulkan, sangat manja dengan manusia.")
    st, body, _ = req("POST", "/api/score", bm_fresh)
    d2 = json.loads(body)
    check("BM-language fresh description scores with explanation", st == 200 and len(d2["explanation"]["all_groups"]) >= 10, f"p={d2.get('p_long_stay')}")
    st, body, _ = req("POST", "/api/score", dict(fresh, Description="", Name=""))
    check("empty description/name edge case scores", st == 200 and 0 < json.loads(body)["p_long_stay"] < 1, str(st))
    st, body, _ = req("POST", "/api/score", dict(fresh, Age=-5))
    check("invalid Age still rejected (422)", st == 422, str(st))
    solo = json.loads(req("POST", "/api/score", dict(fresh, is_solo_rescuer=True))[1])["p_long_stay"]
    shelter = json.loads(req("POST", "/api/score", dict(fresh, is_solo_rescuer=False))[1])["p_long_stay"]
    check("rescuer type changes prediction (solo vs shelter)", solo != shelter, f"solo={solo} shelter={shelter}")

    # ---- synthetic feed rescored by v4 ----
    st, body, _ = req("GET", "/api/pets")
    pj = json.loads(body); sp = pj["pets"]
    check("feed still 30 synthetic profiles", len(sp) == 30 and all(p["PetID"].startswith("synthetic-") for p in sp))
    top6 = [p["image_path"] for p in sp[:6]]
    check("top 6 featured cards have unique photos", len(set(top6)) == 6, str(top6))

    # ---- embeddable widget ----
    st, js, hd = req("GET", "/embed/widget.js")
    check("GET /embed/widget.js returns JavaScript", st == 200 and "iframe" in js and "javascript" in ({k.lower(): v for k, v in hd.items()}).get("content-type", ""), ({k.lower(): v for k, v in hd.items()}).get("content-type", ""))
    st, card, _ = req("GET", "/embed/card/synthetic-05?lang=en")
    check("GET /embed/card EN renders care milestones", st == 200 and "furfund-embed-card" in card and "Long-Stay Priority" in card and "Care goal" in card)
    st, card_bm, _ = req("GET", "/embed/card/synthetic-05?lang=bm")
    check("GET /embed/card BM renders BM labels", st == 200 and "Keutamaan Tinggal Lama" in card_bm and "Sasaran penjagaan" in card_bm)
    st, _, _ = req("GET", "/embed/card/does-not-exist")
    check("unknown embed pet -> 404", st == 404, str(st))
    st, body, _ = req("GET", "/api/embed/snippet?pet_id=synthetic-05&lang=bm")
    sn = json.loads(body)
    check("embed snippet endpoint returns script + iframe snippets", st == 200 and "/embed/widget.js" in sn["script_snippet"] and 'data-lang="bm"' in sn["script_snippet"]
          and "/embed/card/synthetic-05?lang=bm" in sn["iframe_snippet"] and "never scrapes" in sn["note"])

    # ---- donation safeguards ----
    don = {"pet_id": "t1", "pet_name": "Kopi", "tier_name": "Care Bundle", "amount_rm": 50, "donor_name": "Judge", "idempotency_key": "k-v4-1"}
    st, body, _ = req("POST", "/api/donate", don)
    rc = json.loads(body)
    check("donate sandbox + abuse_risk field", st == 200 and rc["net_to_shelter_rm"] == 48.55 and rc.get("abuse_risk") == "low", body[:200])
    st, body2, _ = req("POST", "/api/donate", don)
    check("idempotency replay returns same receipt flagged as replay", json.loads(body2)["receipt_id"] == rc["receipt_id"] and json.loads(body2).get("idempotent_replay") is True)
    st, body, _ = req("POST", "/api/donate", dict(don, website_honeypot="http://spam", idempotency_key="k-v4-2"))
    check("honeypot blocked (400)", st == 400, str(st))
    dup = {"pet_id": "dup", "pet_name": "Oyen", "tier_name": "Meal Boost", "amount_rm": 15, "donor_name": "Bot"}
    codes = []
    for i in range(3):
        st, body, hd = req("POST", "/api/donate", dict(dup, idempotency_key=f"dup-{i}"))
        codes.append(st)
    check("duplicate-payload abuse: 3rd identical pledge with fresh keys blocked (409)", codes == [200, 200, 409], str(codes))
    st, body, _ = req("GET", "/api/ledger")
    check("ledger counts only accepted pledges", json.loads(body)["transactions"] == 3, body[:120])

    # ---- telemetry ----
    st, body, _ = req("GET", "/api/telemetry")
    tm = json.loads(body)
    check("telemetry reports requests, latency, blocked counts, cost range", st == 200 and tm["requests_served"] > 0 and tm["median_inference_ms_live"] is not None
          and tm["blocked"]["honeypot"] >= 1 and tm["blocked"]["duplicate_payload"] >= 1 and tm["estimated_hosting_inference_cost_usd_per_1k_mau"]["free_tier"] == 0.0,
          json.dumps({"req": tm["requests_served"], "lat": tm["median_inference_ms_live"], "blocked": tm["blocked"]}))
finally:
    proc.send_signal(signal.SIGTERM); proc.wait(timeout=10)

# ---- rate limit with a small configured limit (separate server, no flakiness) ----
proc = start(7861, {"FURFUND_RATE_LIMIT_PER_MIN": "3"})
try:
    codes, retry = [], None
    for i in range(5):
        st, body, hd = req("POST", "/api/score", {"Name": f"RL{i}"}, port=7861)
        codes.append(st)
        if st == 429:
            retry = hd.get("Retry-After") or hd.get("retry-after")
    check("score rate limit (FURFUND_RATE_LIMIT_PER_MIN=3): 4th request -> 429 + Retry-After", codes[:3] == [200, 200, 200] and codes[3] == 429 and retry and int(retry) >= 1, f"{codes} retry={retry}")
    codes = []
    for i in range(4):
        st, body, hd = req("POST", "/api/donate", {"pet_id": f"r{i}", "pet_name": "X", "tier_name": "Meal Boost", "amount_rm": 10 + i}, port=7861)
        codes.append(st)
    check("donate rate limit: 4th request -> 429 + Retry-After", codes[:3] == [200, 200, 200] and codes[3] == 429 and (hd.get("Retry-After") or hd.get("retry-after")), str(codes))
    st, body, _ = req("GET", "/api/telemetry", port=7861)
    check("telemetry counts rate-limit blocks", json.loads(body)["blocked"]["rate_limit"] >= 2, body[:200])
finally:
    proc.send_signal(signal.SIGTERM); proc.wait(timeout=10)

ok = sum(1 for _, c, _ in results if c)
for n, c, dtl in results:
    print(("PASS " if c else "FAIL ") + n + (" | " + str(dtl) if dtl else ""))
print(f"V4 SMOKE SUMMARY {ok}/{len(results)} passed")

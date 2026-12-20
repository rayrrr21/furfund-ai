
import json, subprocess, time, urllib.request, urllib.error, os, signal
base = "/workspace/prize-arbitrage/kaggle-work/petfinder-ai-fur-good"
results = []
def req(method, path, body=None, port=8765):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=20) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))

# Start via start.sh with PORT=7860 to verify HF Spaces port support
env = dict(os.environ, PORT="7860")
proc = subprocess.Popen(["bash", base + "/start.sh"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(40):
        try:
            st, body = req("GET", "/api/health", port=7860); break
        except Exception:
            time.sleep(0.5)
    check("start.sh honors PORT=7860 (HF Spaces) + /api/health", st == 200 and json.loads(body)["status"] == "ok", body)

    st, html = req("GET", "/", port=7860)
    check("GET / returns 200", st == 200)
    check("UI has EN/BM toggle", 'id="lang-bm"' in html and 'id="lang-en"' in html)
    check("UI has ROI tab + sliders", 'id="tab-roi"' in html and 'id="roi-rate"' in html and 'id="roi-conv"' in html)
    check("UI has milestone banner", 'id="milestone-bar"' in html)
    check("UI tier-button quotes fixed", "openCheckout('' +" not in html)

    st, body = req("GET", "/?lang=bm", port=7860)
    check("GET /?lang=bm returns 200", st == 200)

    st, body = req("GET", "/api/i18n", port=7860)
    j = json.loads(body)
    check("GET /api/i18n BM labels + dataset facts", st == 200 and j["item_labels_bm"]["vaccine"] == "Vaksinasi Asas" and j["dataset_facts"]["unvaccinated_pct"] == 48.2, body[:200])

    st, body = req("GET", "/api/pets", port=7860)
    pets = json.loads(body)["pets"]
    it = pets[0]["care_plan"]["items"]
    check("GET /api/pets bilingual item labels", st == 200 and all("label_bm" in x for x in it) and any("Hari" in x.get("label_bm","") for x in it), json.dumps(it[:2]))
    check("GET /api/pets bilingual tier labels", all("tier_bm" in x for x in pets[0]["care_plan"]["micro_tiers"]))
    st, body = req("GET", "/api/pets?species=Cat", port=7860)
    check("GET /api/pets?species=Cat filter", st == 200 and all(p["Species"] == "Cat" for p in json.loads(body)["pets"]))

    fresh = {"Name":"Kopi","Type":1,"Age":36,"Breed1":307,"Vaccinated":2,"Dewormed":2,"Sterilized":2,"Health":2,"PhotoAmt":0,"State":41326,"Description":"Rescued stray with minor paw injury, gentle and needs vet care.","is_solo_rescuer":True}
    st, body = req("POST", "/api/score", fresh, port=7860)
    d = json.loads(body)
    cp = d["care_plan"]
    check("POST /api/score fresh input", st == 200 and 0 < d["p_long_stay"] < 1, f"p={d.get('p_long_stay')} days={d.get('expected_days')} rm={cp.get('total_care_rm')} ms={d.get('inference_ms')}")
    check("score care plan has BM labels + BM nudges", all("label_bm" in x for x in cp["items"]) and len(cp["nudges_bm"]) == len(cp["nudges"]) and any(n != o for n, o in zip(cp["nudges_bm"], cp["nudges"])), json.dumps(cp["nudges_bm"], ensure_ascii=False)[:300])
    st, body = req("POST", "/api/score", dict(fresh, Age=-5), port=7860)
    check("score rejects invalid Age (422 edge case)", st == 422, str(st))
    st, body = req("POST", "/api/score", dict(fresh, Type=9), port=7860)
    check("score rejects invalid Type (422 edge case)", st == 422, str(st))

    st, body = req("POST", "/api/roi", {}, port=7860)
    r = json.loads(body)
    # defaults: 4 * 220 * 0.40 = 352; 200 * 0.008 * 15 = 24; gross 376; gateway 10.904; net 365.096
    check("POST /api/roi defaults", st == 200 and abs(r["gross_monthly_rm"] - 376.0) < 0.01 and abs(r["net_monthly_rm"] - 365.10) < 0.01 and r["hosting_cost_usd"] == 0.0, json.dumps({k: r[k] for k in ["milestone_gross_rm","pawguardian_rm","gross_monthly_rm","gateway_fee_rm","net_monthly_rm","pets_fully_funded_equivalent"]}))
    st, body = req("POST", "/api/roi", {"monthly_intake": 10, "avg_care_target_rm": 200, "milestone_funding_rate_pct": 50, "monthly_visitors": 1000, "pawguardian_conversion_pct": 1.0, "hosting_usd_per_month": 5}, port=7860)
    r = json.loads(body)
    # 10*200*0.5 = 1000; 1000*0.01*15 = 150; gross 1150; gateway 33.35; hosting 22.25; net 1094.40
    check("POST /api/roi custom + $5 VPS", st == 200 and abs(r["gross_monthly_rm"] - 1150.0) < 0.01 and abs(r["net_monthly_rm"] - 1094.40) < 0.01, json.dumps({k: r[k] for k in ["gross_monthly_rm","gateway_fee_rm","hosting_cost_rm","net_monthly_rm"]}))
    st, body = req("POST", "/api/roi", {"monthly_intake": 0, "monthly_visitors": 0}, port=7860)
    check("ROI zero inputs -> net 0", st == 200 and json.loads(body)["net_monthly_rm"] == 0.0)
    st, body = req("POST", "/api/roi", {"milestone_funding_rate_pct": 150}, port=7860)
    check("ROI rejects funding rate > 100 (422)", st == 422, str(st))

    don = {"pet_id":"t1","pet_name":"Kopi","tier_name":"Care Bundle","amount_rm":50,"donor_name":"Judge","idempotency_key":"k-v2-1"}
    st, body = req("POST", "/api/donate", don, port=7860)
    rc = json.loads(body)
    check("POST /api/donate sandbox", st == 200 and rc["net_to_shelter_rm"] == 48.55, body[:160])
    st, body2 = req("POST", "/api/donate", don, port=7860)
    check("donate idempotency replay returns same receipt", json.loads(body2)["receipt_id"] == rc["receipt_id"])
    st, body = req("POST", "/api/donate", dict(don, website_honeypot="bot", idempotency_key="k-v2-2"), port=7860)
    check("donate honeypot blocked (400)", st == 400, str(st))
    st, body = req("POST", "/api/donate", {"pet_id":"pg","pet_name":"Pool","tier_name":"PawGuardian Monthly Pass","amount_rm":15,"is_guardian_pass":True}, port=7860)
    check("PawGuardian pass sandbox checkout", st == 200)
    st, body = req("GET", "/api/ledger", port=7860)
    check("GET /api/ledger", st == 200 and json.loads(body)["transactions"] == 2, body[:120])
    st, body = req("GET", "/api/metrics", port=7860)
    check("GET /api/metrics", st == 200 and json.loads(body)["long_stay_models"][2]["roc_auc"] == 0.753)

    # ---- v3: synthetic demo profiles + AI-generated photos ----
    st, body = req("GET", "/api/pets", port=7860)
    pj = json.loads(body)
    sp = pj["pets"]
    check("demo feed serves 30 synthetic profiles", st == 200 and len(sp) == 30 and all(p.get("is_synthetic") is True for p in sp) and all(p["PetID"].startswith("synthetic-") for p in sp) and pj.get("demo_profiles") == "synthetic")
    check("every synthetic profile has EN + BM appeal text", all(p.get("Description") and p.get("DescriptionBM") for p in sp))
    comp_ids = set()
    try:
        import csv
        with open(base + "/data/adoption/test.csv") as fh:
            comp_ids = {r["PetID"] for r in csv.DictReader(fh)}
        with open(base + "/data/adoption/train.csv") as fh:
            comp_ids |= {r["PetID"] for r in csv.DictReader(fh)}
    except FileNotFoundError:
        pass
    check("no competition PetIDs in demo feed", not ({p["PetID"] for p in sp} & comp_ids), f"competition ids loaded: {len(comp_ids)}")
    imgs = sorted({p["image_path"] for p in sp})
    bad = []
    for ip in imgs + ["/static/pets/fallback.svg"]:
        rq = urllib.request.Request(f"http://127.0.0.1:7860{ip}")
        with urllib.request.urlopen(rq, timeout=20) as resp:
            ct = resp.headers.get("Content-Type", "")
            if resp.status != 200 or not ct.startswith("image/"):
                bad.append((ip, resp.status, ct))
    check(f"all {len(imgs)} demo photos + fallback SVG return 200 image/*", not bad and len(imgs) >= 10, str(bad))
    top6 = [p["image_path"] for p in sp[:6]]
    check("top 6 featured cards have unique photos", len(set(top6)) == 6, str(top6))
    check("species-appropriate photos", all((p["Species"] == "Dog") == ("/dog_" in p["image_path"]) for p in sp))
    st, html2 = req("GET", "/", port=7860)
    check("UI labels demo profiles as synthetic", "synthetic-note" in html2 and "100% synthetic" in html2)
finally:
    proc.send_signal(signal.SIGTERM); proc.wait(timeout=10)

ok = sum(1 for _, c, _ in results if c)
for n, c, dtl in results:
    print(("PASS " if c else "FAIL ") + n + (" | " + dtl if dtl else ""))
print(f"SUMMARY {ok}/{len(results)} passed")

# FurFund AI: Zero-API-Cost Micro-Sponsorship & Care-Fund Engine for PetFinder.my

**Tracks Targeted:** Main Track ($35,000) | Budget Deployment Award ($5,000) | Premium Feature Award ($5,000)  
**Open-Source License:** MIT License (code & application) | CC BY 4.0 (documentation)  
**Public Kaggle Notebook:** https://www.kaggle.com/code/rayrrrrrr/furfund-ai-petfinder-fundraising  
**Live Demo & Repository:** *[Insert deployed Render / Fly.io / HF Spaces URL & public GitHub repo URL before submission]*

---

## 1. The Problem: Why "Donate Now" Fails Shelters and Solo Rescuers

PetFinder.my's historical datasets reveal two structural fundraising bottlenecks across 14,993 pet profiles and 5,595 rescuers:

1. **Unmet care costs concentrate in long-stay pets.** Exactly **27.99% (4,197 pets)** remain unadopted past 100 days (`AdoptionSpeed == 4`). Meanwhile, **48.2% (7,227)** are unvaccinated, **32.1% (4,815)** are not dewormed, **67.2% (10,077)** are unsterilized, and **515** have minor or serious injuries.
2. **Solo rescuers carry disproportionate risk with zero fundraising staff.** Of 5,595 rescuers, **67.6% (3,783)** are individual rescuers with a single listing — and their long-stay rate is **43.67%**, compared to 27.99% overall. Neither solo rescuers nor high-volume shelters (up to 459 listings) can afford LLM APIs, GPU hosting, or physical merchandise logistics.

A generic "Donate Now" button fails because donors cannot see *which* pet urgently needs help, *what* RM 15–50 actually buys, or *how* their gift changes an outcome.

---

## 2. The Product: FurFund AI (Purely Digital, Drop-In or Standalone)

**FurFund AI** is a lightweight, CPU-only digital fundraising system (FastAPI + vanilla HTML/JS, zero external API calls, zero scraping of PetFinder.my) that turns any pet listing into an evidence-backed micro-sponsorship campaign:

- **Donor Micro-Sponsorship Feed (Drop-in PetFinder.my Widget):** Ranks rescues by AI Care Urgency and replaces generic donate buttons with transparent, itemized **Malaysia-calibrated RM care budgets** (Core Vaccination RM 55–65, Deworming RM 20, Spay/Neuter RM 120–180, Vet Injury Recovery RM 180–550, and expected-stay nutrition/boarding). Donors pick one-click tiers (**Meal Boost RM 15**, **Care Bundle RM 25–75**, or **Full Care Sponsor**) and receive an instant **Digital Rescue Impact Certificate**.
- **Premium Feature — PawGuardian Pass (RM 15/month):** An optional recurring supporter membership that automatically allocates monthly micro-grants to the highest-urgency long-stay rescue in the donor's chosen Malaysian state (e.g., Selangor, Kuala Lumpur, Penang), paired with a monthly digital impact digest and supporter badge.
- **Live Fresh-Pet Scorer & Shelter Nudges:** Any shelter or judge can enter a brand-new pet profile and receive live CPU LightGBM scoring (~10 ms), a recommended RM care target, an embeddable HTML widget snippet, and **free, data-backed profile nudges** (for example, flagging 0-photo listings, where the historical unadopted rate spikes from 27.2% to 62.5%).
- **Bilingual EN / Bahasa Malaysia Cards:** An instant EN/BM toggle translates the whole interface, care-plan line items, sponsorship tiers, nudges, and checkout into Bahasa Malaysia using a static dictionary (zero translation-API cost). A milestone banner maps RM care prices to verified gaps: vaccination RM 55-65 (48.2% unvaccinated), spay/neuter RM 120-180 (67.2% unsterilized), deworming RM 20 (32.1% not dewormed).
- **Solo-Rescuer ROI Calculator:** Solo rescuers are 67.6% of PetFinder.my rescuers. Sliders for monthly intake, care target (default RM 220, the solo-rescuer out-of-fold median), milestone funding rate, visitors, PawGuardian conversion, and hosting plan project monthly RM raised against $0/month free-tier hosting. At defaults: RM 376 gross, **RM 365.10 net/month**.
- **Synthetic Demo Profiles & Original AI Photos:** The public demo shows 30 synthetic fictional Malaysian rescue profiles (15 dogs, 15 cats), labeled in English and Bahasa Malaysia, with original AI-generated photos matched by species and coat. No competition rows, text, or images are redistributed, so there is zero competition-data or copyright risk. The trained LightGBM still scores every profile live.

---

## 3. Data Science, Validation & Honest Error Analysis

All models are trained reproducibly in our attached public Kaggle Notebook on both PetFinder.my starter datasets (**14,993 Adoption Prediction** profiles and **9,912 Pawpularity** records).

### Leakage-Free Validation Strategy
Random K-Fold leaks rescuer/shelter identity across splits. We evaluate strictly with **5-fold GroupKFold grouped by `RescuerID`** across all 5,595 rescuers, fitting every text transformer inside each fold.

| Model (Predicting Long-Stay `AdoptionSpeed == 4`) | ROC-AUC | PR-AUC | Log-Loss | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Prior Baseline (Dummy) | 0.4623 | 0.2638 | 0.5941 | 0.2020 | 0.0000 |
| Logistic Regression (39 Tabular + Domain Text) | 0.7279 | 0.5025 | 0.5269 | 0.1748 | 0.0187 |
| **LightGBM (Tabular + Domain Text) [Selected]** | **0.7530** | **0.5370** | **0.5085** | **0.1682** | **0.0095** |
| LightGBM (+ 20 TF-IDF SVD Ablation) | 0.7492 | 0.5321 | 0.5117 | 0.1693 | 0.0066 |

Key quantitative findings:
- **2.05x Long-Stay Targeting Lift:** Ranking listings by predicted long-stay probability yields **57.49% precision** in the top 20% featured slots versus the 27.99% base rate.
- **Expected Shelter Stay (`AdoptionSpeed` 0–4):** A companion 5-class LightGBM achieves **0.3370 Quadratic Weighted Kappa (QWK)** (optimized thresholds) and produces calibrated expected shelter-stay days (`E[days]`) to size realistic nutrition/boarding targets.
- **Honest Ablation #1 (Pruning TF-IDF SVD):** Adding 20 dense TF-IDF SVD components slightly *degraded* out-of-rescuer ROC-AUC (0.7492 vs 0.7530) while bloating the model bundle. Pruning SVD improved accuracy, shrank the artifact to **1.47 MB**, and kept median single-pet CPU inference at **10.2 ms**.
- **Honest Ablation #2 (Pawpularity Photo Flags):** On the 9,912 Pawpularity records (5-fold KFold), the 12 binary composition flags did not beat the mean baseline (**Mean RMSE 20.5919** vs **Ridge 20.5941** vs **LightGBM 20.6140**). Rather than deploying an uninformative photo score or burning GPU budget on Vision Transformers, FurFund AI uses deterministic, zero-cost nudges on the verified `PhotoAmt == 0` cliff (**62.5%** unadopted rate vs **27.2%** with photos).
- **Subgroup Calibration Audit:** Out-of-fold calibration is tightly aligned for **Dogs** (actual 29.69% vs predicted 29.77%, AUC 0.7614) and **Cats** (actual 25.99% vs predicted 25.96%, AUC 0.7398). Our audit also exposed a structural under-prediction for **Solo Rescuers** (actual 43.67% vs predicted 33.29%) because `RescuerID` is intentionally excluded at inference time. We turned that error-analysis finding into a product feature: an explicit *Solo Individual Rescuer* toggle that applies a transparent discovery boost.

---

## 4. Impact, Payment Routing & Anti-Abuse Safeguards

- **Who Pays & How Money Reaches Rescuers:** Pet lovers, adopters, and local corporate matching sponsors fund itemized care bundles (RM 15–300+) or subscribe to the RM 15/month PawGuardian Pass. In production, funds route through standard Malaysian payment rails (Stripe FPX / DuitNow / Billplz) directly into PetFinder.my's verified shelter disbursement or partner vet-clinic escrow accounts — never to unverified personal wallets.
- **What Is Simulated in This Demo:** All checkout buttons, receipts (`FF-SANDBOX-...`), and vet-escrow routing notifications are **simulated sandbox hooks** so judges can test end-to-end flows with zero real charges.
- **Practical Anti-Abuse Controls:** Implemented directly in the FastAPI backend: per-IP sliding-window rate limiting (30 actions/min), hidden form honeypot blocking automated spam (verified HTTP 400), UUID idempotency keys preventing double-submit/replay attacks, and bounded input validation via Pydantic.

---

## 5. Operating Cost & Margin (Per 1,000 Monthly Active Users)

Because FurFund AI uses a **1.47 MB CPU-only LightGBM bundle** with **$0.00 LLM API cost** and **10.2 ms inference**, a single **$5/month** micro-VPS (or $0 free tier on Render or Hugging Face Spaces for small shelters) easily serves >25,000 MAU. Ready-made render.yaml, Dockerfile, and start.sh make deployment one step.

| Metric (Basis: 1,000 Monthly Active Users; FX 4.45 MYR/USD) | Generic "Donate Now" | **FurFund AI System** |
| :--- | :---: | :---: |
| Micro-Sponsorship Conversion x Avg Gift | 1.2% x RM 35 | **3.2% x RM 48** |
| Premium PawGuardian Pass (RM 15/mo) Attach | 0% | **0.8% (8 subs)** |
| **Expected Gross Funds Raised / 1,000 MAU** | RM 420 ($94.38) | **RM 1,656 ($372.13)** |
| LLM / External AI API Cost | $0.00 | **$0.00** |
| Amortized Hosting + CPU Inference / 1,000 MAU | ~$0.50 | **$0.50** |
| Payment Gateway Fee (est. 2.9%) | $2.74 | **$10.79** |
| **Net Funds Delivered to Shelters / 1,000 MAU** | $91.14 | **$360.84 (97.0% net margin)** |
| Share of Featured Slots Reaching True Long-Stay Pets | 28.0% (random) | **57.5% (2.05x lift)** |

*(Conversion rates and average gift assumptions are documented synthetic fundraising benchmarks modeled on nonprofit micro-donation studies; live A/B testing on PetFinder.my is required to confirm real-world lift.)*

---

## 6. Limitations & Next Steps

1. **Conversion Simulation vs. Live A/B Test:** Our model metrics (ROC-AUC 0.7530, 2.05x targeting lift) are verified on historical PetFinder.my data, whereas donor conversion uplift is simulated and should be A/B tested on live PetFinder.my traffic.
2. **Regional Vet Pricing:** The RM care schedule reflects typical Klang Valley/Malaysia clinic rates and is exposed as a JSON config so shelters in Sabah, Sarawak, or international regions can customize costs in seconds.
3. **Production Deployment:** Shipping requires wiring the simulated `/api/donate` hook to Stripe/FPX/DuitNow webhooks and replacing the in-memory ledger with SQLite/PostgreSQL. Under our **MIT License**, PetFinder.my and any shelter worldwide can deploy, customize, and keep 100% of net funds raised.
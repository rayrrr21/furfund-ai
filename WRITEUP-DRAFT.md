# FurFund AI: Zero-API-Cost Micro-Sponsorship & Care-Fund Engine for PetFinder.my (v4)

**Tracks Targeted:** Main Track | Budget Deployment Award | Community Engagement Award | Premium Feature Award
**License:** MIT (code) | CC BY 4.0 (documentation)
**Public Kaggle Notebook:** https://www.kaggle.com/code/rayrrrrrr/furfund-ai-petfinder-fundraising
**Live Demo & Repository:** *[Insert deployed URL and public GitHub repo URL before submission]*

---

## 1. Problem

Across 14,993 PetFinder.my profiles from 5,595 rescuers, **27.99% (4,197 pets)** stay unadopted past 100 days. **48.2%** are unvaccinated, **32.1%** not dewormed, **67.2%** unsterilized. **67.6% of rescuers (3,783)** have a single listing, and their long-stay rate is **43.67%**. A generic "Donate Now" button never tells donors which pet needs help or what RM 30 buys, and solo rescuers cannot fund campaigns or paid AI APIs.

## 2. Product

**FurFund AI** is a CPU-only FastAPI + vanilla JS app with zero paid APIs and no scraping of PetFinder.my.

- **Donor feed:** ranks rescues by AI care urgency and replaces donate buttons with itemized RM care milestones (vaccination RM 55-65, deworming RM 20, spay/neuter RM 120-180, vet recovery RM 180-550, boarding). One-click tiers: Meal Boost RM 15, Care Bundle, Full Care Sponsor, each issuing a Digital Rescue Impact Certificate.
- **Premium PawGuardian Pass (RM 15/month):** a recurring membership that funds the highest-urgency long-stay rescue in the supporter's state, with a monthly impact digest.
- **Fresh-pet scorer with explanations:** any new listing gets the v4 ensemble long-stay risk, expected stay, RM care target, nudges, and **exact TreeSHAP drivers** in English and Bahasa Malaysia (for example "Photos & videos +0.91", "Solo rescuer +0.72").
- **Embeddable PetFinder.my widget:** a new "Embed on PetFinder.my" tab previews a drop-in Care-Milestone card (served from /embed/widget.js and /embed/card/{pet_id}) and offers one-line script or iframe snippets in EN or BM.
- **Shareable bilingual care-card:** one click on any card or scorer result draws a 1080x1350 PNG poster in the browser (photo, ML long-stay priority badge, itemized RM milestones, sponsor call to action) for WhatsApp, Instagram or Facebook. Cost: $0.
- **Bilingual EN/BM UI** via a static dictionary, a **Solo-Rescuer ROI Calculator** (defaults: RM 365.10 net/month), and **30 synthetic demo profiles** with original AI-generated photos. No competition rows, text or images are redistributed.

## 3. Data Science and Validation

All models use **5-fold GroupKFold by RescuerID**. In v4, TF-IDF, SVD, the text-risk model and target encodings are fitted inside each training fold; on training rows, text-risk and encodings are inner out-of-fold by rescuer; LightGBM early stopping uses an inner rescuer-grouped holdout, so validation labels never tune the model.

**v4 features (92):** v1 tabular features plus an out-of-fold TF-IDF logistic text-risk score, 24 SVD components, EN/BM language and keyword flags, domain interactions (age x care gaps, fee x mixed/purebred, photos x videos), rescuer listing volume / solo indicator, and smoothed target encodings of State and Breed1.

| Model (long-stay, AdoptionSpeed == 4) | ROC-AUC | PR-AUC | Brier | ECE | Top-20% lift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Prevalence baseline | 0.4623 | 0.2638 | 0.2020 | 0.0000 | 0.90x |
| Regularized logistic regression | 0.7279 | 0.5025 | 0.1748 | 0.0187 | 1.94x |
| v1 LightGBM (reproduced) | 0.7530 | 0.5370 | 0.1682 | 0.0095 | 2.05x |
| v4 LightGBM without rescuer features | 0.7555 | 0.5434 | 0.1675 | 0.0056 | 2.07x |
| v4 feature-engineered LightGBM | 0.7735 | 0.5676 | 0.1624 | 0.0099 | 2.15x |
| v4 HistGradientBoosting | 0.7705 | 0.5630 | 0.1636 | 0.0158 | 2.11x |
| v4 logistic regression | 0.7664 | 0.5480 | 0.1659 | 0.0174 | 2.05x |
| **v4 ensemble, deployed (0.40 LGB + 0.25 HGB + 0.35 LR)** | **0.7776** | **0.5712** | **0.1616** | **0.0080** | **2.15x** |
| v4 ensemble, nested-selected weights | 0.7769 | 0.5699 | 0.1618 | 0.0084 | 2.14x |

- The deployed ensemble improves ROC-AUC by **+0.0246** and PR-AUC by **+0.0342** over v1, with better Brier and ECE. Nested weight selection (0.7769) confirms the fixed weights are not an artifact of tuning on the same predictions.
- **Ordinal stay model:** QWK rises from **0.3370 (v1)** to **0.3488 (v4)**.
- **Honest caveats:** v4 beat v1 in 4 of 5 folds (fold 2: 0.7389 vs 0.7494). By state, Pulau Pinang dipped slightly (0.7599 to 0.7503). Without rescuer-volume features, v4 gains only +0.0025 AUC, so much of the lift comes from knowing whether the rescuer is solo; the app asks this directly.
- **Subgroups:** solo-rescuer listings were badly under-predicted by v1 (predicted 33.29% vs actual 43.67%); v4 predicts 42.8%. Subgroup AUC improved for cats (0.7398 to 0.7782), no-photo listings (0.6498 to 0.7254) and BM descriptions (0.7152 to 0.7339).
- **Failure modes:** missed long-stay pets (scored below 0.15) are rarely solo (4.4%), are mostly very young (median 2 months) and have longer descriptions, so they look easy to adopt. False alarms (adopted sooner but scored above 0.60) are 64% solo-rescuer listings. Ranking within solo rescuers remains the weakest area (AUC 0.7291).
- **Pawpularity audit (unchanged):** the 12 photo-composition flags do not beat the mean baseline (RMSE 20.59), so we use zero-cost photo-count nudges instead of GPU vision.

## 4. Impact, Viability and Safeguards

- **Path to funding:** listing -> ML long-stay priority -> itemized RM milestones -> donor micro-tier, PawGuardian subscription, embed widget or shared care-card -> sandbox receipt today, Malaysian rails (FPX / DuitNow) to verified shelter or vet-escrow accounts in production. Donors pay because the gift is specific and itemized; solo rescuers benefit because shareable cards and the embed widget cost them nothing.
- **Safeguards (implemented):** per-IP sliding-window rate limits on scoring and donations (HTTP 429 with Retry-After, configurable by environment variable), hidden honeypot (HTTP 400), idempotency-key replay protection, duplicate-payload abuse check that blocks the third identical pledge from one IP (HTTP 409), and Pydantic input validation (HTTP 422). A live dashboard shows requests served, median inference latency, and blocked rate-limit, honeypot and duplicate counts.
- Checkout is simulated; no card data is collected.

## 5. Operating Cost

The v4 bundle is **2.07 MB**, CPU only, **$0.00** API cost, with median end-to-end single-listing latency of **12.1 ms** including explanations. Hosting is $0 on free tiers, or at most about $0.05 per 1,000 MAU on a shared $5 micro-VPS.

| Per 1,000 MAU (scenario, FX 4.45) | Generic "Donate Now" | FurFund AI |
| :--- | :---: | :---: |
| Expected gross raised | $94.38 | $372.13 |
| Net to shelters | $91.14 | $360.84 (97.0% margin) |
| Top-20% slots reaching long-stay pets | 28.0% | 60.1% (2.15x lift) |

Conversion rates are assumptions, not measured donation data.

## 6. Limitations

Donor conversion uplift is simulated and needs a live A/B test. RM prices reflect typical Malaysian clinic rates and are configurable. Production needs real payment webhooks and a persistent ledger. The rescuer-type signal depends on the rescuer declaring solo vs shelter.

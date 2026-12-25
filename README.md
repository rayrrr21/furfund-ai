# FurFund AI - Smart Micro-Sponsorship Engine for PetFinder.my (v4.0.0)

Open-source (**MIT License**), zero-API-cost, bilingual (English / Bahasa Malaysia) digital fundraising system built for the **PetFinder.my - AI Fur Good** Kaggle competition.

## What's new in v4

- **Stronger, leak-free model:** a diverse classical ensemble (LightGBM 0.40 + HistGradientBoosting 0.25 + regularized logistic regression 0.35) on 92 features: out-of-fold TF-IDF text-risk score, TF-IDF SVD, EN/BM language flags, domain interactions, rescuer volume / solo indicator, and smoothed target encodings of State and Breed1. Same 5-fold GroupKFold by RescuerID as v1: **ROC-AUC 0.7776 vs 0.7530**, PR-AUC 0.5712 vs 0.5370, ECE 0.0080 vs 0.0095, top-20% lift 2.15x vs 2.05x; ordinal QWK 0.3488 vs 0.3370. Details in artifacts/v4_benchmark.json and charts 05-07.
- **TreeSHAP explanations:** POST /api/score returns exact LightGBM TreeSHAP drivers grouped into plain-language EN/BM factors for any fresh listing.
- **Embeddable widget:** GET /embed/widget.js and GET /embed/card/{pet_id}?lang=en|bm, plus the "Embed on PetFinder.my" tab with live preview and copyable snippets (synthetic profiles only).
- **Shareable care-card:** client-side canvas PNG poster (EN/BM) on every donor card and scorer result.
- **Safeguards and telemetry:** per-IP sliding-window rate limits on /api/score and /api/donate (HTTP 429 + Retry-After; set FURFUND_RATE_LIMIT_PER_MIN), honeypot, idempotency-key replay protection, duplicate-payload abuse check (HTTP 409), and GET /api/telemetry shown on the dashboard.
- Bundle 2.07 MB, median end-to-end single-listing latency about 12 ms including explanations, $0.00 paid API cost.

## Files

- src/train_pipeline.py - v1 feature engineering and care-plan logic (reused).
- src/v4_features.py - shared v4 feature engineering for training and serving, including a pure-Python fast path verified identical to the pandas path.
- src/train_v4.py - v4 benchmark, ensemble, ordinal model, subgroup error analysis, charts, and bundle export. Training reads the competition CSVs, which are **not** included in this repo.
- app/scoring_v4.py - ensemble scoring and TreeSHAP explanations.
- app/server.py, app/index.html - FastAPI app and bilingual UI.
- Public Kaggle notebook: https://www.kaggle.com/code/rayrrrrrr/furfund-ai-petfinder-fundraising (also in kaggle-notebook/).

## Demo data and photos (synthetic, original)

- The 30 demo rescue profiles in artifacts/synthetic_demo_pets.json are **100% synthetic** fictional Malaysian rescues (15 dogs, 15 cats, 13 states) created by scripts/generate_synthetic_demo_pets.py and scored by the v4 ensemble. **No PetFinder.my competition rows, names, descriptions or PetIDs are included.**
- The 11 card photos in static/pets/ are **original AI-generated images**. If a photo fails to load, static/pets/fallback.svg is shown.
- Payments are simulated sandbox flows only; no real charges are made.

## Run locally

    python -m venv .venv-runtime && .venv-runtime/bin/pip install -r requirements.txt
    ./start.sh            # http://localhost:8000  (honors $PORT)

## Deploy free

- **Render (free tier):** New -> Blueprint -> select this repo (render.yaml).
- **Hugging Face Spaces (Docker):** copy HF_SPACES_README.md to README.md first.
- **Docker:** docker build -t furfund-ai . && docker run -p 8000:7860 furfund-ai

Check /api/health returns "status":"ok", "version":"4.0.0" and "demo_profiles":"synthetic".

## Tests

    python tests/smoke_test_v2.py       # v2/v3 API + UI checks (starts the app on port 7860)
    python tests/smoke_test_v4.py       # v4 API checks incl. explanations, embed, safeguards, rate limits
    python tests/browser_test_v2.py     # headless-Chrome regression checks against http://127.0.0.1:8000
    python tests/browser_test_v4.py     # headless-Chrome v4 checks (care-card, TreeSHAP, embed, telemetry)

Browser tests need google-chrome and websocket-client.

## License

MIT - see LICENSE.

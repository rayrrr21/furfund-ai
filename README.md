# FurFund AI — Smart Micro-Sponsorship Engine for PetFinder.my

Open-source (**MIT License**), zero-API-cost, bilingual (English / Bahasa Malaysia) digital fundraising system built for the **PetFinder.my - AI Fur Good** Kaggle competition.

- **ML pipeline:** `src/train_pipeline.py` — 5-fold GroupKFold by `RescuerID` (ROC-AUC 0.7530, PR-AUC 0.5370, ECE 0.0095, 2.05x top-20% long-stay lift). Training reads the competition CSVs, which are **not** included in this repo.
- **Live web app:** `app/server.py` + `app/index.html` — FastAPI server running a 1.47 MB CPU LightGBM bundle (~10 ms inference, $0.00 LLM API cost). Features: AI-ranked donor micro-sponsorship feed with itemized RM care-gap badges, live fresh-pet scorer with shelter nudges, EN/BM toggle, Solo-Rescuer ROI Calculator, and simulated sandbox checkout with rate limiting, honeypot and idempotency keys.
- **Public Kaggle notebook:** https://www.kaggle.com/code/rayrrrrrr/furfund-ai-petfinder-fundraising (also in `kaggle-notebook/`).

## Demo data and photos (synthetic, original)

- The 30 demo rescue profiles in `artifacts/synthetic_demo_pets.json` are **100% synthetic** fictional Malaysian rescues (15 dogs, 15 cats, 13 states) created for this demo by `scripts/generate_synthetic_demo_pets.py`. Each profile is scored by the trained model, but **no PetFinder.my competition rows, names, descriptions or PetIDs are included**.
- The 11 card photos in `static/pets/` are **original AI-generated images** of Malaysian kampung/mixed-breed rescue dogs and domestic cats (ginger tabby, calico, tuxedo, grey tabby, orange-and-white kitten). They are not competition images and carry no third-party copyright. Every profile is matched to a photo of the same species and coat, and the six featured cards on first load each use a different photo. If a photo fails to load, `static/pets/fallback.svg` is shown.
- Payments are simulated sandbox flows only; no real charges are made.

## Run locally

```bash
python -m venv .venv-runtime && .venv-runtime/bin/pip install -r requirements.txt
./start.sh            # http://localhost:8000  (honors $PORT)
```

## Deploy free

- **Render (free tier):** New → Blueprint → select this repo. `render.yaml` builds the Dockerfile, sets the free plan and health-checks `/api/health`.
- **Hugging Face Spaces (Docker):** create a Docker Space and upload these files, but copy `HF_SPACES_README.md` (SDK/port front matter, port 7860) to `README.md` first. The container listens on `$PORT` and defaults to 7860.
- **Docker:** `docker build -t furfund-ai . && docker run -p 8000:7860 furfund-ai`

Check `/api/health` returns `"status":"ok"` and `"demo_profiles":"synthetic"`.

## Tests

```bash
python tests/smoke_test_v2.py       # API + UI checks, starts the app on port 7860
python tests/browser_test_v2.py     # headless-Chrome checks against http://127.0.0.1:8000 (needs the app running)
```
The browser test needs `google-chrome` and `websocket-client`.

## License

MIT — see `LICENSE`.

# FurFund AI — 3-Minute Demo Video Script (PetFinder.my AI Fur Good) — v3

**Target Length:** about 2 minutes 50 seconds (strictly <= 3:00)  
**Goal:** Pass the Top-100 video screening gate cleanly by showing a real, working system on fresh inputs, the bilingual EN/BM cards, the solo-rescuer ROI calculator, verified ML benchmarks, and $0-API-cost unit economics.

---

### [0:00 - 0:22] The Problem & Hook (Screen: Live FurFund AI Header + Tab 1)
- **Narration:** "Hi judges — I'm Ray Richardson, presenting **FurFund AI**, an open-source, zero-API-cost micro-sponsorship engine for PetFinder.my, shelters, and solo rescuers. Across 14,993 historical listings, 28% of pets stay unadopted past 100 days, 48% are unvaccinated, 67% are unsterilized, and 68% of rescuers are solo individuals facing a 44% long-stay rate. A lonely 'Donate Now' button doesn't tell donors which pet needs help or what RM 30 buys."

### [0:22 - 1:00] Donor Feed, Bilingual EN/BM Toggle & PawGuardian Pass (Screen: Tab 1)
- **Action:** Show the Malaysian Shelter Care Milestones banner, scroll the ranked rescue cards, click **BM** in the header toggle and watch every card, tier, and label switch to Bahasa Malaysia, then click **EN**. Click **Care Bundle** on an urgent rescue, confirm the sandbox checkout, and show the **Digital Rescue Impact Certificate** (`FF-SANDBOX-...`). Point to the **PawGuardian Pass (RM 15/month)** banner.
- **Narration:** "FurFund AI replaces generic donate buttons with AI-ranked, itemized RM care milestones — vaccination, deworming, kembiri or mandul, vet recovery, and boarding. One click switches the whole experience between English and Bahasa Malaysia, using a static dictionary with zero translation-API cost, so Malaysian donors and rescuers can give in their own language. Donors pick a RM 15 Meal Boost, Care Bundle, or Full Care Sponsor, or join the Premium **PawGuardian Pass**. Each card is labeled as a synthetic demo profile with an original AI-generated photo, so the public demo contains no competition listing data or images. Checkout is a clearly labeled sandbox protected by rate limiting, a bot honeypot, and idempotency keys."

### [1:00 - 1:35] Testing Fresh Inputs Live on CPU LightGBM (Screen: Tab 2 — Fresh Pet Scorer)
- **Action:** Switch to Tab 2. Keep the default fresh pet (*Kopi*, Dog, 36 months, Selangor, unvaccinated, not dewormed, not sterilized, Minor Injury, 0 Photos, Solo Rescuer). Click **Run Live FurFund AI Scoring**, then toggle BM to show the result in Bahasa Malaysia.
- **Narration:** "To prove real ML runs live on fresh inputs, let's score a new stray rescue with a minor injury and zero photos. In milliseconds on CPU — with zero LLM API calls — our 1.47 MB LightGBM bundle returns the long-stay risk, expected shelter days, an itemized RM care target, a drop-in PetFinder.my embed snippet, and a nudge warning that 0-photo listings suffer a 62.5% unadopted rate."

### [1:35 - 2:05] Solo-Rescuer ROI Calculator (Screen: Tab 3)
- **Action:** Switch to Tab 3. Move **Pets taken in per month** from 4 to 10, then switch the hosting plan from $0 free tier to $5 micro-VPS and back.
- **Narration:** "Solo rescuers can plan ahead with our ROI calculator. With four pets a month, a RM 220 median care target, and a 40% milestone funding rate, plus PawGuardian passes, the projection is RM 365.10 net per month — against $0 per month hosting on a free tier. These funding rates are adjustable assumptions, not measured donation data, so each rescuer can test their own scenario."

### [2:05 - 2:38] Verified ML Validation & Unit Economics (Screen: Tab 4 + Kaggle Notebook)
- **Action:** Switch to Tab 4 (KPIs, GroupKFold table, session ledger), then briefly show the public Kaggle Notebook and charts.
- **Narration:** "Our public Kaggle Notebook validates with 5-fold GroupKFold by RescuerID — zero rescuer leakage. The selected LightGBM reaches 0.7530 ROC-AUC, 0.5370 PR-AUC, 0.0095 calibration error, and a 2.05x targeting lift on long-stay pets. We report honest negative ablations too: TF-IDF SVD slightly lowered AUC, and Pawpularity photo flags alone don't beat the mean baseline. Result: about $0.50 hosting per 1,000 monthly users against an estimated $360.84 net raised."

### [2:38 - 2:50] Closing: Zero-Cost Deployment (Screen: Tab 1 + GitHub + MIT License)
- **Action:** Show `render.yaml` / Dockerfile in the repo briefly.
- **Narration:** "FurFund AI is MIT-licensed, bilingual, and deploys free on Render or Hugging Face Spaces with our ready-made configs — ready for PetFinder.my and shelters worldwide. Thank you!"

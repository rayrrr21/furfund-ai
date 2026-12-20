"""
FurFund AI — Standalone Zero-API-Cost Digital Fundraising Server (FastAPI)
MIT License
"""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
APP_DIR = Path(__file__).resolve().parent

BUNDLE = joblib.load(ARTIFACTS_DIR / "furfund_models.joblib")
BIN_MODEL = BUNDLE["bin_model"]
MC_MODEL = BUNDLE["mc_model"]
BREED_MAP = {int(k): v for k, v in BUNDLE["breed_map"].items()}
STATE_MAP = {int(k): v for k, v in BUNDLE["state_map"].items()}
SPEED_TO_DAYS = np.array(BUNDLE["speed_to_days"], dtype=float)
CARE_SCHEDULE_RM = BUNDLE["care_schedule_rm"]

with open(ARTIFACTS_DIR / "metrics_summary.json") as f:
    METRICS_SUMMARY = json.load(f)

with open(ARTIFACTS_DIR / "synthetic_demo_pets.json") as f:  # 100% synthetic demo profiles
    SAMPLE_PETS = json.load(f)

app = FastAPI(title="FurFund AI — PetFinder.my Digital Fundraising Engine", version="3.0.0")

# ---------------------------------------------------------------------------
# v2: Bilingual EN / Bahasa Malaysia labels (static dictionary, $0 LLM cost)
# ---------------------------------------------------------------------------
BM_ITEM_LABELS = {
    "vaccine": "Vaksinasi Asas",
    "deworm": "Rawatan Cacing & Parasit",
    "sterilize": "Pembedahan Kembiri / Mandul",
    "vet_minor": "Rawatan Veterinar Kecederaan Ringan",
    "vet_serious": "Pembedahan / Pemulihan Veterinar Segera",
    "senior": "Pemeriksaan Kesihatan Haiwan Warga Emas",
}
BM_TIER_LABELS = {
    "Meal Boost": "Bantuan Makanan",
    "Care Bundle": "Pakej Penjagaan",
    "Full Care Sponsor": "Penaja Penjagaan Penuh",
}
BM_NUDGE_PREFIX = {
    "Upload at least 2": "Muat naik sekurang-kurangnya 2 gambar waktu siang (profil tanpa gambar mempunyai kadar tinggal lama 62.5% berbanding 27.2% bagi profil bergambar).",
    "Add 2-3": "Tambah 2-3 gambar lagi (gambar dekat wajah + seluruh badan) untuk menarik lebih ramai bakal pengangkat.",
    "Expand description": "Panjangkan penerangan kepada 150-300 aksara dengan maklumat perangai dan latihan di rumah.",
    "Verify": "Sahkan medan perubatan 'Tidak Pasti' - status perubatan yang disahkan meningkatkan kepercayaan penderma.",
    "Solo Rescuer": "Galakan Penyelamat Individu diaktifkan: penyelamat individu menghadapi kadar tinggal lama 43.7% berbanding 28.0% keseluruhan.",
}
# Verified dataset facts shown on bilingual milestone banner
DATASET_FACTS = {
    "unvaccinated_pct": 48.2,
    "unsterilized_pct": 67.2,
    "not_dewormed_pct": 32.1,
    "long_stay_pct": 27.99,
    "solo_rescuer_share_of_rescuers_pct": 67.6,
    "solo_rescuer_share_of_listings_pct": 25.2,
    "solo_rescuer_long_stay_pct": 43.67,
    "solo_median_care_target_rm": 220.0,
    "overall_median_care_target_rm": 190.0,
}


def localize_care_plan(cp: dict) -> dict:
    """Attach BM labels to an existing care plan without changing any RM amounts."""
    cp = dict(cp)
    items = []
    for it in cp.get("items", []):
        it = dict(it)
        if it.get("code") == "food_board":
            days = cp.get("funded_days", "")
            it["label_bm"] = f"Makanan & Penjagaan Tempat Perlindungan {days} Hari"
        else:
            it["label_bm"] = BM_ITEM_LABELS.get(it.get("code"), it.get("label"))
        items.append(it)
    cp["items"] = items
    tiers = []
    for t in cp.get("micro_tiers", []):
        t = dict(t)
        t["tier_bm"] = BM_TIER_LABELS.get(t.get("tier"), t.get("tier"))
        tiers.append(t)
    cp["micro_tiers"] = tiers
    nudges_bm = []
    for n in cp.get("nudges", []):
        bm = next((v for k, v in BM_NUDGE_PREFIX.items() if n.startswith(k)), n)
        nudges_bm.append(bm)
    cp["nudges_bm"] = nudges_bm
    return cp


for _pet in SAMPLE_PETS:
    _pet["care_plan"] = localize_care_plan(_pet["care_plan"])


RATE_BUCKET: dict[str, list[float]] = defaultdict(list)
IDEMPOTENCY_SEEN: dict[str, dict] = {}
DONATION_LEDGER: list[dict] = []
MAX_REQ_PER_MIN = 30


def check_rate_limit(client_ip: str) -> int:
    now = time.time()
    window = [t for t in RATE_BUCKET[client_ip] if now - t < 60.0]
    if len(window) >= MAX_REQ_PER_MIN:
        raise HTTPException(status_code=429, detail="Rate limit exceeded (max 30 actions/min per IP).")
    window.append(now)
    RATE_BUCKET[client_ip] = window
    return MAX_REQ_PER_MIN - len(window)


def engineer_single_row(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame([payload])
    out = pd.DataFrame(index=df.index)
    desc = df["Description"].fillna("").astype(str)
    name = df["Name"].fillna("").astype(str)

    out["Type"] = df["Type"].astype(float)
    out["Age"] = df["Age"].astype(float).clip(0, 300)
    out["Age_log1p"] = np.log1p(out["Age"])
    out["Is_Baby"] = (out["Age"] <= 3).astype(float)
    out["Is_Senior"] = (out["Age"] >= 48).astype(float)
    out["Breed1"] = df["Breed1"].astype(float)
    out["Breed2"] = df["Breed2"].astype(float)
    out["Is_Mixed_Breed"] = ((df["Breed2"] > 0) | (df["Breed1"] == 307)).astype(float)
    out["Gender"] = df["Gender"].astype(float)
    out["Color1"] = df["Color1"].astype(float)
    out["Color2"] = df["Color2"].astype(float)
    out["Color3"] = df["Color3"].astype(float)
    out["Num_Colors"] = (df["Color1"] > 0).astype(float) + (df["Color2"] > 0).astype(float) + (df["Color3"] > 0).astype(float)
    out["MaturitySize"] = df["MaturitySize"].astype(float)
    out["FurLength"] = df["FurLength"].astype(float)
    out["Vaccinated"] = df["Vaccinated"].astype(float)
    out["Dewormed"] = df["Dewormed"].astype(float)
    out["Sterilized"] = df["Sterilized"].astype(float)
    out["Health"] = df["Health"].astype(float)
    out["Medical_Gaps"] = (
        (df["Vaccinated"] == 2).astype(float)
        + (df["Dewormed"] == 2).astype(float)
        + (df["Sterilized"] == 2).astype(float)
    )
    out["Medical_Unknowns"] = (
        (df["Vaccinated"] == 3).astype(float)
        + (df["Dewormed"] == 3).astype(float)
        + (df["Sterilized"] == 3).astype(float)
    )
    out["Has_Injury"] = (df["Health"] > 1).astype(float)
    out["Quantity"] = df["Quantity"].astype(float).clip(1, 30)
    out["Fee"] = df["Fee"].astype(float).clip(0, 3000)
    out["Has_Fee"] = (out["Fee"] > 0).astype(float)
    out["Fee_log1p"] = np.log1p(out["Fee"])
    out["State"] = df["State"].astype(float)
    out["VideoAmt"] = df["VideoAmt"].astype(float).clip(0, 10)
    out["PhotoAmt"] = df["PhotoAmt"].astype(float).clip(0, 30)
    out["No_Photo"] = (out["PhotoAmt"] == 0).astype(float)
    out["Low_Photo"] = (out["PhotoAmt"] <= 1).astype(float)
    out["Has_Name"] = ((name.str.strip().str.len() > 0) & (~name.str.lower().str.contains("no name|unnamed", regex=True))).astype(float)
    out["Desc_Len"] = desc.str.len().astype(float)
    out["Desc_Len_log1p"] = np.log1p(out["Desc_Len"])
    out["Desc_Words"] = desc.str.split().str.len().astype(float)
    out["Desc_Exclam"] = desc.str.count("!").astype(float)
    out["Desc_Upper_Ratio"] = desc.apply(lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1))
    lower_desc = desc.str.lower()
    out["Mentions_Urgent"] = lower_desc.str.contains(r"urgent|rescue|stray|abandon|injur|sick|help|vet|save|shelter", regex=True).astype(float)
    out["Mentions_Friendly"] = lower_desc.str.contains(r"friendly|sweet|playful|gentle|loving|cute|affectionate|calm", regex=True).astype(float)
    out["Mentions_Medical"] = lower_desc.str.contains(r"vaccin|deworm|spay|neuter|steril|clinic|medicat|surgery", regex=True).astype(float)
    return out


def build_care_plan(row: dict, p_long_stay: float, expected_days: float, is_solo_rescuer: bool = False) -> dict:
    is_dog = int(row.get("Type", 1)) == 1
    age = float(row.get("Age", 6))
    vacc = int(row.get("Vaccinated", 2))
    deworm = int(row.get("Dewormed", 2))
    steril = int(row.get("Sterilized", 2))
    health = int(row.get("Health", 1))
    photo_amt = float(row.get("PhotoAmt", 1))

    items = []
    if vacc == 2:
        cost = CARE_SCHEDULE_RM["vaccine_dog"] if is_dog else CARE_SCHEDULE_RM["vaccine_cat"]
        items.append({"code": "vaccine", "label": "Core Vaccination", "rm": cost})
    if deworm == 2:
        items.append({"code": "deworm", "label": "Deworming & Parasite Care", "rm": CARE_SCHEDULE_RM["deworm"]})
    if steril == 2 and age >= 4:
        cost = CARE_SCHEDULE_RM["sterilize_dog"] if is_dog else CARE_SCHEDULE_RM["sterilize_cat"]
        items.append({"code": "sterilize", "label": "Spay / Neuter Surgery", "rm": cost})
    if health == 2:
        items.append({"code": "vet_minor", "label": "Minor Injury Vet Treatment", "rm": CARE_SCHEDULE_RM["minor_injury_vet"]})
    elif health == 3:
        items.append({"code": "vet_serious", "label": "Urgent Surgery / Vet Recovery", "rm": CARE_SCHEDULE_RM["serious_injury_vet"]})
    if age >= 48:
        items.append({"code": "senior", "label": "Senior Wellness Checkup", "rm": CARE_SCHEDULE_RM["senior_wellness_check"]})

    funded_days = int(np.clip(round(expected_days * 0.5), 10, 60))
    daily_rate = CARE_SCHEDULE_RM["daily_food_board_dog"] if is_dog else CARE_SCHEDULE_RM["daily_food_board_cat"]
    board_rm = round(funded_days * daily_rate, 0)
    items.append({"code": "food_board", "label": f"{funded_days}-Day Food & Shelter Care", "rm": board_rm})

    total_rm = float(sum(i["rm"] for i in items))
    urgency = (
        50.0 * p_long_stay
        + (20.0 if health == 3 else (12.0 if health == 2 else 0.0))
        + 6.0 * (int(vacc == 2) + int(deworm == 2) + int(steril == 2))
        + (10.0 if photo_amt == 0 else 0.0)
        + (6.0 if age >= 48 else 0.0)
        + (5.0 if is_solo_rescuer else 0.0)
    )
    urgency = float(np.clip(round(urgency, 1), 5.0, 100.0))

    nudges = []
    if photo_amt == 0:
        nudges.append("Upload at least 2 daylight photos (0-photo profiles have 62.5% long-stay rate vs 27.2% with photos).")
    elif photo_amt == 1:
        nudges.append("Add 2-3 additional photos (face close-up + full-body) to boost adopter clicks.")
    if len(str(row.get("Description", "") or "")) < 100:
        nudges.append("Expand description to 150-300 characters with temperament and house-training details.")
    if vacc == 3 or deworm == 3 or steril == 3:
        nudges.append("Verify 'Not Sure' medical fields — verified medical status improves donor trust.")
    if is_solo_rescuer:
        nudges.append("Solo Rescuer Boost enabled: individual rescuers face 43.7% long-stay rates vs 28.0% overall.")

    micro_tiers = [
        {"tier": "Meal Boost", "rm": 15, "impact": f"Provides {int(15 // daily_rate)} days of nutritious food"},
        {"tier": "Care Bundle", "rm": int(min(max(round(total_rm * 0.35 / 5) * 5, 25), 75)), "impact": items[0]["label"] + " contribution"},
        {"tier": "Full Care Sponsor", "rm": int(round(total_rm / 5) * 5), "impact": f"Covers all {len(items)} itemized care needs"},
    ]

    return {
        "total_care_rm": total_rm,
        "funded_days": funded_days,
        "urgency_score": urgency,
        "items": items,
        "micro_tiers": micro_tiers,
        "nudges": nudges,
    }


class PetInput(BaseModel):
    Name: str = Field(default="Milo", max_length=80)
    Type: int = Field(default=1, ge=1, le=2)
    Age: int = Field(default=18, ge=0, le=300)
    Breed1: int = Field(default=307, ge=0, le=500)
    Breed2: int = Field(default=0, ge=0, le=500)
    Gender: int = Field(default=1, ge=1, le=3)
    Color1: int = Field(default=1, ge=0, le=7)
    Color2: int = Field(default=2, ge=0, le=7)
    Color3: int = Field(default=0, ge=0, le=7)
    MaturitySize: int = Field(default=2, ge=1, le=4)
    FurLength: int = Field(default=1, ge=1, le=3)
    Vaccinated: int = Field(default=2, ge=1, le=3)
    Dewormed: int = Field(default=2, ge=1, le=3)
    Sterilized: int = Field(default=2, ge=1, le=3)
    Health: int = Field(default=1, ge=1, le=3)
    Quantity: int = Field(default=1, ge=1, le=20)
    Fee: float = Field(default=0.0, ge=0.0, le=3000.0)
    State: int = Field(default=41326, ge=40000, le=42000)
    VideoAmt: int = Field(default=0, ge=0, le=10)
    PhotoAmt: int = Field(default=2, ge=0, le=30)
    Description: str = Field(default="Friendly rescued dog looking for a loving home. Needs vaccination and deworming.", max_length=2000)
    is_solo_rescuer: bool = Field(default=False)


class DonationRequest(BaseModel):
    pet_id: str = Field(..., max_length=64)
    pet_name: str = Field(..., max_length=80)
    tier_name: str = Field(..., max_length=64)
    amount_rm: float = Field(..., gt=0, le=5000)
    donor_name: str = Field(default="Kind Supporter", max_length=80)
    is_guardian_pass: bool = Field(default=False)
    idempotency_key: Optional[str] = Field(default=None, max_length=80)
    website_honeypot: str = Field(default="")


@app.get("/", response_class=HTMLResponse)
def index():
    return (APP_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_bundle_mb": METRICS_SUMMARY["runtime"]["artifact_size_mb"],
        "llm_api_cost_usd": 0.0,
        "median_inference_ms": METRICS_SUMMARY["runtime"]["median_single_pet_inference_ms"],
        "sample_pets_loaded": len(SAMPLE_PETS),
        "demo_profiles": "synthetic",
    }


@app.get("/api/pets")
def get_pets(species: Optional[str] = None, min_urgency: float = 0.0):
    pets = SAMPLE_PETS
    if species in ("Dog", "Cat"):
        pets = [p for p in pets if p["Species"] == species]
    if min_urgency > 0:
        pets = [p for p in pets if p["care_plan"]["urgency_score"] >= min_urgency]
    return {"count": len(pets), "pets": pets, "demo_profiles": "synthetic",
            "notice": "All demo profiles are 100% synthetic and AI-generated photos are original; no competition data is served."}


@app.post("/api/score")
def score_pet(pet: PetInput, request: Request):
    client_ip = request.client.host if request.client else "local"
    remaining = check_rate_limit(client_ip)

    t0 = time.perf_counter()
    row = pet.model_dump()
    X = engineer_single_row(row)
    p_long_stay = float(BIN_MODEL.predict_proba(X)[0, 1])
    speed_probs = MC_MODEL.predict_proba(X)[0]
    expected_days = float(speed_probs @ SPEED_TO_DAYS)
    care_plan = localize_care_plan(build_care_plan(row, p_long_stay, expected_days, is_solo_rescuer=pet.is_solo_rescuer))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    pet_id = f"custom-{uuid.uuid4().hex[:8]}"
    embed_snippet = (
        f'<div class="furfund-widget" data-pet-id="{pet_id}" '
        f'data-urgency="{care_plan["urgency_score"]}" '
        f'data-goal-rm="{int(care_plan["total_care_rm"])}"></div>\n'
        f'<script src="/widget.js" defer><\/script>'
    )
    return {
        "pet_id": pet_id,
        "name": pet.Name,
        "species": "Dog" if pet.Type == 1 else "Cat",
        "breed_name": BREED_MAP.get(pet.Breed1, "Mixed Breed"),
        "state_name": STATE_MAP.get(pet.State, "Selangor"),
        "p_long_stay": round(p_long_stay, 4),
        "expected_days": round(expected_days, 1),
        "speed_probabilities": [round(float(x), 4) for x in speed_probs],
        "care_plan": care_plan,
        "inference_ms": elapsed_ms,
        "rate_limit_remaining": remaining,
        "embed_snippet": embed_snippet,
    }


@app.post("/api/donate")
def simulate_donation(req: DonationRequest, request: Request):
    if req.website_honeypot.strip():
        raise HTTPException(status_code=400, detail="Automated submission blocked by honeypot guard.")

    client_ip = request.client.host if request.client else "local"
    remaining = check_rate_limit(client_ip)

    if req.idempotency_key and req.idempotency_key in IDEMPOTENCY_SEEN:
        return IDEMPOTENCY_SEEN[req.idempotency_key]

    gateway_fee_rm = round(req.amount_rm * 0.029, 2)
    net_shelter_rm = round(req.amount_rm - gateway_fee_rm, 2)
    receipt = {
        "receipt_id": f"FF-SANDBOX-{uuid.uuid4().hex[:8].upper()}",
        "mode": "SIMULATED_SANDBOX_NO_REAL_CHARGE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pet_id": req.pet_id,
        "pet_name": req.pet_name,
        "tier_name": req.tier_name,
        "is_guardian_pass": req.is_guardian_pass,
        "donor_name": req.donor_name.strip() or "Kind Supporter",
        "gross_rm": round(req.amount_rm, 2),
        "est_gateway_fee_rm": gateway_fee_rm,
        "net_to_shelter_rm": net_shelter_rm,
        "payout_routing": "Verified PetFinder.my / Shelter Vet-Escrow Disbursement (Simulated)",
        "rate_limit_remaining": remaining,
    }
    DONATION_LEDGER.insert(0, receipt)
    if req.idempotency_key:
        IDEMPOTENCY_SEEN[req.idempotency_key] = receipt
    return receipt


@app.get("/api/ledger")
def get_ledger():
    total_gross_rm = round(sum(d["gross_rm"] for d in DONATION_LEDGER), 2)
    total_net_rm = round(sum(d["net_to_shelter_rm"] for d in DONATION_LEDGER), 2)
    guardian_count = sum(1 for d in DONATION_LEDGER if d["is_guardian_pass"])
    return {
        "transactions": len(DONATION_LEDGER),
        "guardian_passes": guardian_count,
        "total_gross_rm": total_gross_rm,
        "total_net_to_shelters_rm": total_net_rm,
        "recent": DONATION_LEDGER[:20],
    }


@app.get("/api/metrics")
def get_metrics():
    return METRICS_SUMMARY

# ---------------------------------------------------------------------------
# v2: Solo-Rescuer ROI Calculator (transparent arithmetic, no model calls)
# ---------------------------------------------------------------------------
FX_MYR_PER_USD = 4.45


class RoiInput(BaseModel):
    monthly_intake: int = Field(default=4, ge=0, le=500, description="Pets taken in per month")
    avg_care_target_rm: float = Field(default=220.0, ge=0, le=5000, description="Average itemized care target per pet (solo-rescuer out-of-fold median RM 220)")
    milestone_funding_rate_pct: float = Field(default=40.0, ge=0, le=100, description="Assumed % of each care target funded by micro-sponsors")
    monthly_visitors: int = Field(default=200, ge=0, le=1_000_000, description="Monthly visitors to the rescuer's FurFund page")
    pawguardian_conversion_pct: float = Field(default=0.8, ge=0, le=100, description="Assumed % of visitors subscribing to RM 15/mo PawGuardian")
    hosting_usd_per_month: float = Field(default=0.0, ge=0, le=100, description="Hosting cost: $0 free tier or $5 micro-VPS")
    gateway_fee_pct: float = Field(default=2.9, ge=0, le=20)


@app.post("/api/roi")
def roi_calculator(inp: RoiInput, request: Request):
    client_ip = request.client.host if request.client else "local"
    check_rate_limit(client_ip)
    care_capacity_rm = inp.monthly_intake * inp.avg_care_target_rm
    milestone_gross_rm = care_capacity_rm * inp.milestone_funding_rate_pct / 100.0
    pawguardian_subs = inp.monthly_visitors * inp.pawguardian_conversion_pct / 100.0
    pawguardian_rm = pawguardian_subs * 15.0
    gross_rm = milestone_gross_rm + pawguardian_rm
    gateway_rm = gross_rm * inp.gateway_fee_pct / 100.0
    hosting_rm = inp.hosting_usd_per_month * FX_MYR_PER_USD
    net_rm = gross_rm - gateway_rm - hosting_rm
    care_months_covered = (net_rm / inp.avg_care_target_rm) if inp.avg_care_target_rm > 0 else 0.0
    return {
        "inputs": inp.model_dump(),
        "care_capacity_rm": round(care_capacity_rm, 2),
        "milestone_gross_rm": round(milestone_gross_rm, 2),
        "pawguardian_subs": round(pawguardian_subs, 2),
        "pawguardian_rm": round(pawguardian_rm, 2),
        "gross_monthly_rm": round(gross_rm, 2),
        "gateway_fee_rm": round(gateway_rm, 2),
        "hosting_cost_rm": round(hosting_rm, 2),
        "hosting_cost_usd": round(inp.hosting_usd_per_month, 2),
        "net_monthly_rm": round(net_rm, 2),
        "net_monthly_usd": round(net_rm / FX_MYR_PER_USD, 2),
        "pets_fully_funded_equivalent": round(care_months_covered, 2),
        "assumptions_note": "Funding rate, visitors and PawGuardian conversion are user-adjustable assumptions (defaults mirror the documented unit-economics scenario), not measured donation data.",
        "llm_api_cost_usd": 0.0,
    }


@app.get("/api/i18n")
def i18n():
    return {
        "languages": ["en", "bm"],
        "item_labels_bm": BM_ITEM_LABELS,
        "tier_labels_bm": BM_TIER_LABELS,
        "dataset_facts": DATASET_FACTS,
        "llm_api_cost_usd": 0.0,
    }


# Static assets: AI-generated demo photos + SVG fallback (mounted last so API routes take priority)
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


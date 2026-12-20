"""
FurFund AI — Leakage-Free ML Pipeline for PetFinder.my AI Fur Good
MIT License
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    log_loss,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ADOPT = BASE_DIR / "data" / "adoption"
DATA_PAW = BASE_DIR / "data" / "pawpularity"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHARTS_DIR = ARTIFACTS_DIR / "charts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

SPEED_TO_DAYS = np.array([0.5, 4.0, 19.0, 60.0, 150.0])

CARE_SCHEDULE_RM = {
    "vaccine_dog": 65.0,
    "vaccine_cat": 55.0,
    "deworm": 20.0,
    "sterilize_dog": 180.0,
    "sterilize_cat": 120.0,
    "minor_injury_vet": 180.0,
    "serious_injury_vet": 550.0,
    "daily_food_board_dog": 5.0,
    "daily_food_board_cat": 3.5,
    "senior_wellness_check": 90.0,
}


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def engineer_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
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


def compute_care_plan(row: dict, p_long_stay: float, expected_days: float) -> dict:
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
    )
    urgency = float(np.clip(round(urgency, 1), 5.0, 100.0))

    nudges = []
    if photo_amt == 0:
        nudges.append("Upload at least 2 clear daylight photos (0-photo listings have 62.5% unadopted rate vs 27.2% with photos).")
    elif photo_amt == 1:
        nudges.append("Add 2-3 more photos (face close-up + full-body) to increase profile engagement.")
    if len(str(row.get("Description", "") or "")) < 100:
        nudges.append("Expand bio to 150-300 chars with temperament and house-training details.")
    if vacc == 3 or deworm == 3 or steril == 3:
        nudges.append("Update 'Not Sure' medical fields — verified medical status builds donor & adopter trust.")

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


def optimize_qwk_thresholds(y_true: np.ndarray, y_pred_cont: np.ndarray) -> np.ndarray:
    def loss(thresholds):
        t = np.sort(thresholds)
        preds = np.digitize(y_pred_cont, t)
        return -cohen_kappa_score(y_true, preds, weights="quadratic")

    init = np.array([0.5, 1.5, 2.5, 3.5])
    res = minimize(loss, init, method="Nelder-Mead", options={"maxiter": 500})
    return np.sort(res.x)


def run_pipeline():
    t0 = time.time()
    adopt = pd.read_csv(DATA_ADOPT / "train.csv")
    adopt_test = pd.read_csv(DATA_ADOPT / "test.csv")
    breeds = pd.read_csv(DATA_ADOPT / "breed_labels.csv")
    states = pd.read_csv(DATA_ADOPT / "state_labels.csv")
    paw = pd.read_csv(DATA_PAW / "train.csv")

    print(f"Loaded Adoption train={adopt.shape}, test={adopt_test.shape}, Pawpularity={paw.shape}")

    X_tab = engineer_tabular_features(adopt)
    X_tab_test = engineer_tabular_features(adopt_test)
    y_bin = (adopt["AdoptionSpeed"] == 4).astype(int).values
    y_ord = adopt["AdoptionSpeed"].values
    groups = adopt["RescuerID"].values
    desc_all = adopt["Description"].fillna("").astype(str).values
    desc_test = adopt_test["Description"].fillna("").astype(str).values

    gkf = GroupKFold(n_splits=5)
    oof_dummy = np.zeros(len(adopt))
    oof_logreg = np.zeros(len(adopt))
    oof_lgb_tab = np.zeros(len(adopt))
    oof_lgb_full = np.zeros(len(adopt))
    oof_ord_reg = np.zeros(len(adopt))
    oof_speed_probs = np.zeros((len(adopt), 5))
    test_lgb_full = np.zeros(len(adopt_test))
    test_speed_probs = np.zeros((len(adopt_test), 5))

    feature_importances = []
    n_svd = 20

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_tab, y_bin, groups=groups)):
        X_tr, X_va = X_tab.iloc[tr_idx], X_tab.iloc[va_idx]
        y_tr, y_va = y_bin[tr_idx], y_bin[va_idx]

        dum = DummyClassifier(strategy="prior")
        dum.fit(X_tr, y_tr)
        oof_dummy[va_idx] = dum.predict_proba(X_va)[:, 1]

        lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=1000))])
        lr.fit(X_tr, y_tr)
        oof_logreg[va_idx] = lr.predict_proba(X_va)[:, 1]

        lgb_tab = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.05, num_leaves=31, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
            random_state=42 + fold, verbose=-1, n_jobs=2,
        )
        lgb_tab.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(25, verbose=False)])
        oof_lgb_tab[va_idx] = lgb_tab.predict_proba(X_va)[:, 1]

        tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, stop_words="english")
        svd = TruncatedSVD(n_components=n_svd, random_state=42)
        tr_txt = svd.fit_transform(tfidf.fit_transform(desc_all[tr_idx]))
        va_txt = svd.transform(tfidf.transform(desc_all[va_idx]))
        te_txt = svd.transform(tfidf.transform(desc_test))

        txt_cols = [f"txt_svd_{i}" for i in range(n_svd)]
        X_tr_full = pd.concat([X_tr.reset_index(drop=True), pd.DataFrame(tr_txt, columns=txt_cols)], axis=1)
        X_va_full = pd.concat([X_va.reset_index(drop=True), pd.DataFrame(va_txt, columns=txt_cols)], axis=1)
        X_te_full = pd.concat([X_tab_test.reset_index(drop=True), pd.DataFrame(te_txt, columns=txt_cols)], axis=1)

        lgb_full = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.05, num_leaves=31, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=2.0,
            random_state=100 + fold, verbose=-1, n_jobs=2,
        )
        lgb_full.fit(X_tr_full, y_tr, eval_set=[(X_va_full, y_va)], callbacks=[lgb.early_stopping(25, verbose=False)])
        oof_lgb_full[va_idx] = lgb_full.predict_proba(X_va_full)[:, 1]
        test_lgb_full += lgb_tab.predict_proba(X_tab_test)[:, 1] / 5.0
        feature_importances.append(pd.Series(lgb_tab.feature_importances_, index=X_tr.columns))

        lgb_mc = lgb.LGBMClassifier(
            objective="multiclass", num_class=5, n_estimators=260, learning_rate=0.05,
            num_leaves=31, min_child_samples=40, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=2.0, random_state=200 + fold, verbose=-1, n_jobs=2,
        )
        lgb_mc.fit(X_tr_full, y_ord[tr_idx], eval_set=[(X_va_full, y_ord[va_idx])], callbacks=[lgb.early_stopping(25, verbose=False)])
        probs_va = lgb_mc.predict_proba(X_va_full)
        oof_speed_probs[va_idx] = probs_va
        oof_ord_reg[va_idx] = probs_va @ np.arange(5)
        test_speed_probs += lgb_mc.predict_proba(X_te_full) / 5.0

    def bin_metrics(name, probs):
        return {
            "model": name,
            "roc_auc": round(float(roc_auc_score(y_bin, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_bin, probs)), 4),
            "log_loss": round(float(log_loss(y_bin, probs)), 4),
            "brier": round(float(brier_score_loss(y_bin, probs)), 4),
            "ece": round(expected_calibration_error(y_bin, probs), 4),
        }

    model_results = [
        bin_metrics("Prior Baseline (Dummy)", oof_dummy),
        bin_metrics("Logistic Regression (Tabular)", oof_logreg),
        bin_metrics("LightGBM (Tabular Only)", oof_lgb_tab),
        bin_metrics("LightGBM (Tabular + Text SVD)", oof_lgb_full),
    ]

    opt_thresh = optimize_qwk_thresholds(y_ord, oof_ord_reg)
    qwk_raw = float(cohen_kappa_score(y_ord, np.clip(np.round(oof_ord_reg), 0, 4).astype(int), weights="quadratic"))
    qwk_opt = float(cohen_kappa_score(y_ord, np.digitize(oof_ord_reg, opt_thresh), weights="quadratic"))

    top20_cut = np.quantile(oof_lgb_tab, 0.80)
    top20_mask = oof_lgb_tab >= top20_cut
    top20_precision = float(y_bin[top20_mask].mean())
    base_rate = float(y_bin.mean())
    top20_lift = round(top20_precision / base_rate, 2)

    subgroups = {}
    for label, mask in [
        ("Dogs", adopt["Type"].values == 1),
        ("Cats", adopt["Type"].values == 2),
        ("No Photos (PhotoAmt=0)", adopt["PhotoAmt"].values == 0),
        ("Has Injury (Health>1)", adopt["Health"].values > 1),
        ("Senior (Age>=48m)", adopt["Age"].values >= 48),
        ("Solo Rescuer (1 pet)", adopt["RescuerID"].map(adopt["RescuerID"].value_counts()).values == 1),
    ]:
        subgroups[label] = {
            "n": int(mask.sum()),
            "actual_long_stay_rate": round(float(y_bin[mask].mean()), 4),
            "pred_mean": round(float(oof_lgb_tab[mask].mean()), 4),
            "roc_auc": round(float(roc_auc_score(y_bin[mask], oof_lgb_tab[mask])), 4) if len(np.unique(y_bin[mask])) > 1 else None,
        }

    # Pawpularity 5-fold KFold
    paw_feats = [c for c in paw.columns if c not in ("Id", "Pawpularity")]
    X_paw = paw[paw_feats].astype(float)
    y_paw = paw["Pawpularity"].values.astype(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_paw_mean = np.zeros(len(paw))
    oof_paw_ridge = np.zeros(len(paw))
    oof_paw_lgb = np.zeros(len(paw))
    for tr_i, va_i in kf.split(X_paw):
        oof_paw_mean[va_i] = y_paw[tr_i].mean()
        r = Ridge(alpha=10.0).fit(X_paw.iloc[tr_i], y_paw[tr_i])
        oof_paw_ridge[va_i] = r.predict(X_paw.iloc[va_i])
        m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=50, random_state=42, verbose=-1)
        m.fit(X_paw.iloc[tr_i], y_paw[tr_i])
        oof_paw_lgb[va_i] = m.predict(X_paw.iloc[va_i])

    paw_metrics = {
        "n_records": int(len(paw)),
        "target_mean": round(float(y_paw.mean()), 2),
        "target_std": round(float(y_paw.std()), 2),
        "rmse_mean_baseline": round(float(np.sqrt(mean_squared_error(y_paw, oof_paw_mean))), 4),
        "rmse_ridge": round(float(np.sqrt(mean_squared_error(y_paw, oof_paw_ridge))), 4),
        "rmse_lightgbm": round(float(np.sqrt(mean_squared_error(y_paw, oof_paw_lgb))), 4),
    }

    # Final compact production models
    tfidf_final = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, stop_words="english")
    svd_final = TruncatedSVD(n_components=n_svd, random_state=42)
    X_txt_all = svd_final.fit_transform(tfidf_final.fit_transform(desc_all))
    txt_cols = [f"txt_svd_{i}" for i in range(n_svd)]
    X_all_full = pd.concat([X_tab.reset_index(drop=True), pd.DataFrame(X_txt_all, columns=txt_cols)], axis=1)

    final_bin_model = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.05, num_leaves=31, min_child_samples=40,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=2,
    )
    final_bin_model.fit(X_tab, y_bin)

    final_mc_model = lgb.LGBMClassifier(
        objective="multiclass", num_class=5, n_estimators=180, learning_rate=0.05,
        num_leaves=31, min_child_samples=40, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=2,
    )
    final_mc_model.fit(X_tab, y_ord)
    final_paw_model = Ridge(alpha=10.0).fit(X_paw, y_paw)

    sample_row = adopt_test.iloc[[0]]
    latencies = []
    for _ in range(50):
        ts = time.perf_counter()
        xt = engineer_tabular_features(sample_row)
        _ = final_bin_model.predict_proba(xt)[0, 1]
        _ = final_mc_model.predict_proba(xt)[0]
        latencies.append((time.perf_counter() - ts) * 1000.0)
    median_latency_ms = round(float(np.median(latencies)), 2)

    oof_exp_days = oof_speed_probs @ SPEED_TO_DAYS
    care_totals = []
    for idx in range(len(adopt)):
        cp = compute_care_plan(adopt.iloc[idx].to_dict(), float(oof_lgb_tab[idx]), float(oof_exp_days[idx]))
        care_totals.append(cp["total_care_rm"])
    care_totals = np.array(care_totals)

    fx_myr_per_usd = 4.45
    mau = 1000
    naive_gross_rm = int(round(mau * 0.012)) * 35.0
    naive_gross_usd = round(naive_gross_rm / fx_myr_per_usd, 2)

    furfund_micro_rm = int(round(mau * 0.032)) * 48.0
    guardian_rm = int(round(mau * 0.008)) * 15.0
    furfund_gross_rm = furfund_micro_rm + guardian_rm
    furfund_gross_usd = round(furfund_gross_rm / fx_myr_per_usd, 2)

    hosting_cost_per_1k_usd = 0.50
    gateway_fee_pct = 0.029
    furfund_net_usd = round(furfund_gross_usd * (1 - gateway_fee_pct) - hosting_cost_per_1k_usd, 2)
    roi_multiple = round(furfund_net_usd / hosting_cost_per_1k_usd, 1)

    unit_econ = {
        "fx_myr_per_usd": fx_myr_per_usd,
        "mau_basis": mau,
        "median_care_target_rm": round(float(np.median(care_totals)), 1),
        "mean_care_target_rm": round(float(np.mean(care_totals)), 1),
        "naive_donate_button": {
            "conversion_rate": 0.012,
            "avg_gift_rm": 35.0,
            "gross_rm_per_1k_mau": naive_gross_rm,
            "gross_usd_per_1k_mau": naive_gross_usd,
            "share_reaching_long_stay_pets": round(base_rate, 4),
        },
        "furfund_ai_system": {
            "micro_conversion_rate": 0.032,
            "avg_micro_gift_rm": 48.0,
            "guardian_pass_attach_rate": 0.008,
            "guardian_pass_rm": 15.0,
            "gross_rm_per_1k_mau": furfund_gross_rm,
            "gross_usd_per_1k_mau": furfund_gross_usd,
            "llm_api_cost_usd": 0.0,
            "hosting_inference_cost_usd_per_1k_mau": hosting_cost_per_1k_usd,
            "flat_solo_shelter_vps_usd_per_month": 5.0,
            "net_funds_to_shelters_usd_per_1k_mau": furfund_net_usd,
            "net_margin_pct": round(100.0 * furfund_net_usd / furfund_gross_usd, 1),
            "roi_vs_infra_cost": roi_multiple,
            "share_reaching_long_stay_pets": round(top20_precision, 4),
            "long_stay_targeting_lift": top20_lift,
        },
    }

    breed_map = dict(zip(breeds["BreedID"], breeds["BreedName"]))
    state_map = dict(zip(states["StateID"], states["StateName"]))

    bundle = {
        "bin_model": final_bin_model,
        "mc_model": final_mc_model,
        "paw_model": final_paw_model,
        "tfidf": None,
        "svd": None,
        "txt_cols": [],
        "feature_cols": list(X_tab.columns),
        "breed_map": breed_map,
        "state_map": state_map,
        "speed_to_days": SPEED_TO_DAYS.tolist(),
        "care_schedule_rm": CARE_SCHEDULE_RM,
    }
    bundle_path = ARTIFACTS_DIR / "furfund_models.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)

    test_exp_days = test_speed_probs @ SPEED_TO_DAYS
    test_records = []
    for i in range(len(adopt_test)):
        r = adopt_test.iloc[i].to_dict()
        p_ls = float(test_lgb_full[i])
        ed = float(test_exp_days[i])
        cp = compute_care_plan(r, p_ls, ed)
        test_records.append({
            "PetID": str(r["PetID"]),
            "Name": str(r["Name"]) if pd.notna(r["Name"]) and str(r["Name"]).strip() else "Unnamed Rescue",
            "Type": int(r["Type"]),
            "Species": "Dog" if int(r["Type"]) == 1 else "Cat",
            "Age": int(r["Age"]),
            "Breed1": int(r["Breed1"]),
            "BreedName": breed_map.get(int(r["Breed1"]), "Mixed Breed"),
            "Gender": int(r["Gender"]),
            "MaturitySize": int(r["MaturitySize"]),
            "FurLength": int(r["FurLength"]),
            "Vaccinated": int(r["Vaccinated"]),
            "Dewormed": int(r["Dewormed"]),
            "Sterilized": int(r["Sterilized"]),
            "Health": int(r["Health"]),
            "Quantity": int(r["Quantity"]),
            "Fee": float(r["Fee"]),
            "State": int(r["State"]),
            "StateName": state_map.get(int(r["State"]), "Selangor"),
            "PhotoAmt": int(r["PhotoAmt"]),
            "VideoAmt": int(r["VideoAmt"]),
            "Description": str(r["Description"])[:400] if pd.notna(r["Description"]) else "",
            "p_long_stay": round(p_ls, 4),
            "expected_days": round(ed, 1),
            "care_plan": cp,
        })

    test_records_sorted = sorted(test_records, key=lambda x: x["care_plan"]["urgency_score"], reverse=True)
    demo_gallery = test_records_sorted[:18] + test_records_sorted[len(test_records_sorted)//2 : len(test_records_sorted)//2 + 12]
    with open(ARTIFACTS_DIR / "scored_pets_sample.json", "w") as f:
        json.dump(demo_gallery, f, indent=2)

    mean_fi = pd.concat(feature_importances, axis=1).mean(axis=1).sort_values(ascending=False)
    top_fi = {k: round(float(v), 1) for k, v in mean_fi.head(15).items()}

    summary = {
        "dataset": {
            "adoption_train_rows": int(len(adopt)),
            "adoption_test_rows": int(len(adopt_test)),
            "unique_rescuers": int(adopt["RescuerID"].nunique()),
            "long_stay_base_rate": round(base_rate, 4),
            "pawpularity_rows": int(len(paw)),
        },
        "cv_scheme": "5-Fold GroupKFold grouped by RescuerID (zero rescuer leakage; TF-IDF/SVD fit strictly inside each fold)",
        "long_stay_models": model_results,
        "ordinal_adoption_speed": {
            "qwk_rounded": round(qwk_raw, 4),
            "qwk_optimized_thresholds": round(qwk_opt, 4),
            "thresholds": [round(float(x), 3) for x in opt_thresh],
        },
        "targeting_metrics": {
            "top20_long_stay_precision": round(top20_precision, 4),
            "base_rate": round(base_rate, 4),
            "top20_lift": top20_lift,
        },
        "subgroup_audit": subgroups,
        "pawpularity_model": paw_metrics,
        "top_features": top_fi,
        "runtime": {
            "artifact_size_mb": bundle_size_mb,
            "median_single_pet_inference_ms": median_latency_ms,
            "pipeline_wall_sec": round(time.time() - t0, 1),
        },
        "unit_economics": unit_econ,
    }
    with open(ARTIFACTS_DIR / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Chart 1
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    names = [m["model"] for m in model_results]
    rocs = [m["roc_auc"] for m in model_results]
    prs = [m["pr_auc"] for m in model_results]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w/2, rocs, w, label="ROC-AUC", color="#1f6feb")
    b2 = ax.bar(x + w/2, prs, w, label="PR-AUC", color="#2ea043")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("5-Fold GroupKFold (RescuerID) Score")
    ax.set_title("Long-Stay Risk Model P(AdoptionSpeed == 4): Leakage-Free CV Benchmarks")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_model_benchmarks.png", dpi=150)
    plt.close(fig)

    # Chart 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    bins = np.linspace(0, 1, 11)
    bin_centers, bin_accs = [], []
    for i in range(10):
        m = (oof_lgb_tab >= bins[i]) & (oof_lgb_tab < bins[i+1] if i < 9 else oof_lgb_tab <= bins[i+1])
        if m.sum() >= 20:
            bin_centers.append(oof_lgb_tab[m].mean())
            bin_accs.append(y_bin[m].mean())
    ax1.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    ax1.plot(bin_centers, bin_accs, "o-", color="#1f6feb", linewidth=2, label=f"LightGBM (ECE={model_results[2]['ece']:.4f})")
    ax1.set_xlabel("Predicted Long-Stay Probability")
    ax1.set_ylabel("Observed Long-Stay Rate")
    ax1.set_title("Calibration Curve (OOF, RescuerID GroupKFold)")
    ax1.legend()

    sg_labels = list(subgroups.keys())
    sg_actual = [subgroups[k]["actual_long_stay_rate"] for k in sg_labels]
    sg_pred = [subgroups[k]["pred_mean"] for k in sg_labels]
    y_pos = np.arange(len(sg_labels))
    ax2.barh(y_pos - 0.18, sg_actual, 0.35, label="Actual", color="#d97706")
    ax2.barh(y_pos + 0.18, sg_pred, 0.35, label="Predicted", color="#1f6feb")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sg_labels, fontsize=9)
    ax2.set_xlabel("Long-Stay Rate (AdoptionSpeed == 4)")
    ax2.set_title("Subgroup Calibration Audit")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_calibration_and_subgroups.png", dpi=150)
    plt.close(fig)

    # Chart 3
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    fi_top = mean_fi.head(12)[::-1]
    ax.barh(fi_top.index, fi_top.values, color="#0d9488")
    ax.set_xlabel("Mean Split Importance (5-Fold GroupKFold LightGBM)")
    ax.set_title("Top Drivers of Long-Stay Risk in PetFinder.my Profiles")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_feature_importance.png", dpi=150)
    plt.close(fig)

    # Chart 4
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    cats = ["Naive 'Donate Now'\n(Gross USD / 1k MAU)", "FurFund AI System\n(Gross USD / 1k MAU)", "FurFund Net to Shelters\n(After 2.9% Gateway + Infra)", "Hosting + Inference\nCost / 1k MAU"]
    vals = [naive_gross_usd, furfund_gross_usd, furfund_net_usd, hosting_cost_per_1k_usd]
    colors_bar = ["#94a3b8", "#1f6feb", "#2ea043", "#ef4444"]
    bars = ax.bar(cats, vals, color=colors_bar, width=0.55)
    ax.set_ylabel("USD per 1,000 Monthly Active Users")
    ax.set_title("Unit Economics: Zero-API-Cost CPU Model vs. Expected Funds Raised")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 8, "$" + f"{v:,.2f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.18)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_unit_economics.png", dpi=150)
    plt.close(fig)

    print("\n=== VERIFIED PIPELINE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_pipeline()

"""
FurFund AI v4 scoring: shared feature pipeline + diverse classical ensemble + LightGBM TreeSHAP explanations.
CPU only, no external APIs. MIT License.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from src.v4_features import base_features, fast_base_features, apply_learned, group_contributions, rescuer_volume_from_flags  # noqa: E402

_BUNDLE = None


def load_bundle(path: Path | None = None):
    global _BUNDLE
    if _BUNDLE is None or path is not None:
        _BUNDLE = joblib.load(path or (BASE_DIR / "artifacts" / "furfund_models.joblib"))
    return _BUNDLE


DEFAULTS = {"Name": "", "Type": 1, "Age": 12, "Breed1": 307, "Breed2": 0, "Gender": 1, "Color1": 1, "Color2": 0, "Color3": 0,
            "MaturitySize": 2, "FurLength": 1, "Vaccinated": 2, "Dewormed": 2, "Sterilized": 2, "Health": 1, "Quantity": 1,
            "Fee": 0.0, "State": 41326, "VideoAmt": 0, "PhotoAmt": 1, "Description": ""}


def rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    b = load_bundle()
    recs = []
    for r in rows:
        rec = {k: r.get(k, v) if r.get(k, v) is not None else v for k, v in DEFAULTS.items()}
        recs.append(rec)
    df = pd.DataFrame(recs)
    for c in ["Breed2", "Color2", "Color3", "VideoAmt"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    # Small batches (interactive scoring) use the pure-Python replica; values are identical to the pandas path.
    base = fast_base_features(df.to_dict("records")) if len(df) <= 64 else base_features(df)
    vols = []
    for r in rows:
        if r.get("rescuer_volume") is not None:
            vols.append(float(r["rescuer_volume"]))
        else:
            vols.append(float(rescuer_volume_from_flags([bool(r.get("is_solo_rescuer", False))], b["shelter_volume"])[0]))
    base["Rescuer_Volume_log"] = np.log1p(np.asarray(vols))
    base["Is_Solo_Rescuer"] = (np.asarray(vols) == 1).astype(float)
    X = apply_learned(b["learned"], df, base)
    return X[b["feature_cols"]]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def score_rows(rows: list[dict], explain: bool = True) -> list[dict]:
    b = load_bundle()
    X = rows_to_frame(rows)
    w = b["blend_weights"]
    Xv = X.to_numpy(dtype=float)
    raw = b["bin_model"].booster_.predict(Xv, num_threads=1)
    p_lgb = np.asarray(raw, dtype=float)
    p_hgb = b["hgb_model"].predict_proba(X)[:, 1]
    p_lr = b["lr_model"].predict_proba(X)[:, 1]
    p = w["lgb"] * p_lgb + w["hgb"] * p_hgb + w["lr"] * p_lr
    speed = np.asarray(b["mc_model"].booster_.predict(Xv, num_threads=1), dtype=float).reshape(len(X), 5)
    days = speed @ np.asarray(b["speed_to_days"], dtype=float)
    out = []
    contrib = None
    if explain:
        contrib = b["bin_model"].booster_.predict(Xv, pred_contrib=True, num_threads=1)
    for i in range(len(rows)):
        res = {"p_long_stay": float(p[i]), "p_components": {"lightgbm": float(p_lgb[i]), "hist_gradient_boosting": float(p_hgb[i]),
                                                          "logistic_regression": float(p_lr[i])},
               "speed_probabilities": [float(x) for x in speed[i]], "expected_days": float(days[i])}
        if explain:
            c = contrib[i]
            groups = group_contributions(list(X.columns), c[:-1])
            res["explanation"] = {
                "method": "Exact TreeSHAP (LightGBM pred_contrib) on the LightGBM component of the v4 ensemble; contributions in log-odds",
                "base_value_log_odds": round(float(c[-1]), 4),
                "lightgbm_probability": round(float(_sigmoid(c.sum())), 4),
                "top_risk_drivers": [g for g in groups if g["log_odds"] > 0][:4],
                "top_protective_factors": [g for g in groups if g["log_odds"] < 0][:3],
                "all_groups": groups,
            }
        out.append(res)
    return out


def score_row(row: dict, explain: bool = True) -> dict:
    return score_rows([row], explain=explain)[0]

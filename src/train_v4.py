"""
FurFund AI v4 - leakage-free benchmark, diverse classical ensemble, ordinal model,
subgroup error analysis, TreeSHAP artifacts, and production bundle export.
MIT License.  Run:  python src/train_v4.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, cohen_kappa_score, log_loss,
                             mean_squared_error, roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from src.train_pipeline import engineer_tabular_features, expected_calibration_error, optimize_qwk_thresholds, CARE_SCHEDULE_RM, SPEED_TO_DAYS  # noqa: E402
from src.v4_features import base_features, build_fold_matrices, fit_learned, apply_learned, group_contributions  # noqa: E402

DATA_ADOPT = BASE_DIR / "data" / "adoption"
DATA_PAW = BASE_DIR / "data" / "pawpularity"
ART = BASE_DIR / "artifacts"
CHARTS = ART / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

LGB_PARAMS = dict(learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=3.0, verbose=-1, n_jobs=4)
BLEND_WEIGHTS = {"lgb": 0.40, "hgb": 0.25, "lr": 0.35}  # fixed before evaluation; nested selection is reported separately


def add_rescuer(X: pd.DataFrame, volume: np.ndarray) -> pd.DataFrame:
    X = X.copy()
    X["Rescuer_Volume_log"] = np.log1p(volume)
    X["Is_Solo_Rescuer"] = (np.asarray(volume) == 1).astype(float)
    return X


def fit_lgb_inner_es(A, ytr, gtr, seed, objective=None):
    """Early stopping on an inner rescuer-grouped holdout of the training fold only."""
    ia, ib = next(GroupKFold(n_splits=5).split(A, ytr, gtr))
    kw = dict(LGB_PARAMS)
    if objective:
        kw.update(objective=objective, num_class=5)
    m = lgb.LGBMClassifier(n_estimators=3000, random_state=seed, **kw)
    m.fit(A.iloc[ia], ytr[ia], eval_X=A.iloc[ib], eval_y=ytr[ib], callbacks=[lgb.early_stopping(60, verbose=False)])
    best = int(m.best_iteration_)
    m2 = lgb.LGBMClassifier(n_estimators=best, random_state=seed, **kw).fit(A, ytr)
    return m2, best


def hgb():
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=60,
                                          l2_regularization=2.0, early_stopping=True, validation_fraction=0.15, random_state=7)


def lr():
    return Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.3, max_iter=3000))])


def top20_lift(y, p):
    k = int(round(0.2 * len(p)))
    idx = np.argsort(-p, kind="stable")[:k]
    return float(y[idx].mean() / y.mean()), float(y[idx].mean())


def bin_metrics(name, y, p):
    lift, prec = top20_lift(y, p)
    return {"model": name, "roc_auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
            "log_loss": round(float(log_loss(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4),
            "ece": round(expected_calibration_error(y, p), 4), "top20_lift": round(lift, 3), "top20_precision": round(prec, 4)}


def nested_blend(y, folds, comps, grid):
    """Choose blend weights on the other folds' OOF predictions, apply to the held-out fold."""
    out = np.zeros(len(y)); chosen = []
    for tr, va in folds:
        best_w, best_s = None, -1.0
        for w in grid:
            p = sum(wi * c for wi, c in zip(w, comps))
            s = roc_auc_score(y[tr], p[tr])
            if s > best_s:
                best_s, best_w = s, w
        chosen.append([round(float(x), 2) for x in best_w])
        out[va] = sum(wi * c[va] for wi, c in zip(best_w, comps))
    return out, chosen


def main():
    t0 = time.time()
    adopt = pd.read_csv(DATA_ADOPT / "train.csv")
    breeds = pd.read_csv(DATA_ADOPT / "breed_labels.csv")
    states = pd.read_csv(DATA_ADOPT / "state_labels.csv")
    paw = pd.read_csv(DATA_PAW / "train.csv")
    y = (adopt["AdoptionSpeed"] == 4).astype(int).values
    y_ord = adopt["AdoptionSpeed"].values
    groups = adopt["RescuerID"].values
    desc = adopt["Description"].fillna("").astype(str)
    X0 = engineer_tabular_features(adopt)
    vol_all = adopt["RescuerID"].map(adopt["RescuerID"].value_counts()).values.astype(float)
    base_all = add_rescuer(base_features(adopt), vol_all)
    folds = list(GroupKFold(n_splits=5).split(X0, y, groups))

    O = {k: np.zeros(len(y)) for k in ["dummy", "logreg", "v1_lgb", "v1_lgb_svd", "v4_lgb", "v4_hgb", "v4_lr", "v4_lgb_norescuer"]}
    MC1 = np.zeros((len(y), 5)); MC4 = np.zeros((len(y), 5))
    iters, iters_mc, shap_abs = [], [], []
    fold_auc = {"v1_lgb": [], "v4_blend": []}
    fold_ids = np.zeros(len(y), dtype=int)

    for f, (tr, va) in enumerate(folds):
        fold_ids[va] = f
        ytr, gtr = y[tr], groups[tr]
        O["dummy"][va] = DummyClassifier(strategy="prior").fit(X0.iloc[tr], ytr).predict_proba(X0.iloc[va])[:, 1]
        O["logreg"][va] = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.5, max_iter=1000))]).fit(X0.iloc[tr], ytr).predict_proba(X0.iloc[va])[:, 1]
        # v1 LightGBM (tabular) reproduced exactly as in the v1/v3 pipeline
        m1 = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                                colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0, random_state=42 + f, verbose=-1, n_jobs=4)
        m1.fit(X0.iloc[tr], ytr, eval_X=X0.iloc[va], eval_y=y[va], callbacks=[lgb.early_stopping(25, verbose=False)])
        O["v1_lgb"][va] = m1.predict_proba(X0.iloc[va])[:, 1]
        # v1 LightGBM + text SVD (as in v1 pipeline)
        tf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, stop_words="english")
        sv = TruncatedSVD(n_components=20, random_state=42)
        a = sv.fit_transform(tf.fit_transform(desc.iloc[tr])); b = sv.transform(tf.transform(desc.iloc[va]))
        Xf_tr = np.hstack([X0.iloc[tr].values, a]); Xf_va = np.hstack([X0.iloc[va].values, b])
        m2 = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                                colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=2.0, random_state=100 + f, verbose=-1, n_jobs=4)
        m2.fit(Xf_tr, ytr, eval_X=Xf_va, eval_y=y[va], callbacks=[lgb.early_stopping(25, verbose=False)])
        O["v1_lgb_svd"][va] = m2.predict_proba(Xf_va)[:, 1]
        mc1 = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=260, learning_rate=0.05, num_leaves=31,
                                 min_child_samples=40, subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=2.0,
                                 random_state=200 + f, verbose=-1, n_jobs=4)
        mc1.fit(Xf_tr, y_ord[tr], eval_X=Xf_va, eval_y=y_ord[va], callbacks=[lgb.early_stopping(25, verbose=False)])
        MC1[va] = mc1.predict_proba(Xf_va)

        # v4 leak-free features
        A, B, _ = build_fold_matrices(adopt, y, groups, tr, va, base_all)
        ml, best = fit_lgb_inner_es(A, ytr, gtr, 300 + f)
        iters.append(best)
        O["v4_lgb"][va] = ml.predict_proba(B)[:, 1]
        O["v4_hgb"][va] = hgb().fit(A, ytr).predict_proba(B)[:, 1]
        O["v4_lr"][va] = lr().fit(A, ytr).predict_proba(B)[:, 1]
        An = A.drop(columns=["Rescuer_Volume_log", "Is_Solo_Rescuer"]); Bn = B.drop(columns=["Rescuer_Volume_log", "Is_Solo_Rescuer"])
        mn, _ = fit_lgb_inner_es(An, ytr, gtr, 300 + f)
        O["v4_lgb_norescuer"][va] = mn.predict_proba(Bn)[:, 1]
        contrib = ml.booster_.predict(B, pred_contrib=True)[:, :-1]
        shap_abs.append(np.abs(contrib).mean(axis=0))
        mc4, best_mc = fit_lgb_inner_es(A, y_ord[tr], gtr, 400 + f, objective="multiclass")
        iters_mc.append(best_mc)
        MC4[va] = mc4.predict_proba(B)
        print(f"fold {f}: lgb iters {best}, mc iters {best_mc}, {time.time() - t0:.0f}s", flush=True)

    w = BLEND_WEIGHTS
    O["v4_blend_fixed"] = w["lgb"] * O["v4_lgb"] + w["hgb"] * O["v4_hgb"] + w["lr"] * O["v4_lr"]
    grid = [(i / 20, j / 20, 1 - i / 20 - j / 20) for i in range(21) for j in range(21 - i)]
    O["v4_blend_nested"], chosen = nested_blend(y, folds, [O["v4_lgb"], O["v4_hgb"], O["v4_lr"]], grid)

    names = [("dummy", "Prevalence Baseline (Dummy)"), ("logreg", "Regularized Logistic Regression (v1 tabular)"),
             ("v1_lgb", "v1 LightGBM (Tabular) - reproduced"), ("v1_lgb_svd", "v1 LightGBM (Tabular + Text SVD) - reproduced"),
             ("v4_lgb_norescuer", "v4 LightGBM without rescuer-volume features"),
             ("v4_lgb", "v4 Feature-Engineered LightGBM"), ("v4_hgb", "v4 HistGradientBoosting"),
             ("v4_lr", "v4 Regularized Logistic Regression"),
             ("v4_blend_fixed", "v4 Diverse Ensemble (fixed 0.40 LGB + 0.25 HGB + 0.35 LR)"),
             ("v4_blend_nested", "v4 Diverse Ensemble (nested-selected weights)")]
    table = [bin_metrics(n, y, O[k]) for k, n in names]
    for f, (tr, va) in enumerate(folds):
        fold_auc["v1_lgb"].append(round(float(roc_auc_score(y[va], O["v1_lgb"][va])), 4))
        fold_auc["v4_blend"].append(round(float(roc_auc_score(y[va], O["v4_blend_nested"][va])), 4))

    def qwk(probs):
        e = probs @ np.arange(5)
        th = optimize_qwk_thresholds(y_ord, e)
        return {"qwk_optimized_thresholds": round(float(cohen_kappa_score(y_ord, np.digitize(e, th), weights="quadratic")), 4),
                "qwk_rounded": round(float(cohen_kappa_score(y_ord, np.clip(np.round(e), 0, 4).astype(int), weights="quadratic")), 4),
                "thresholds": [round(float(x), 3) for x in th]}
    qwk_v1, qwk_v4 = qwk(MC1), qwk(MC4)

    # ---------------- production models (fit on all training rows) ----------------
    state = fit_learned(adopt, y)
    X_all = apply_learned(state, adopt, base_all)
    feat_cols = list(X_all.columns)
    n_lgb = int(np.median(iters)); n_mc = int(np.median(iters_mc))
    final_lgb = lgb.LGBMClassifier(n_estimators=n_lgb, random_state=42, **LGB_PARAMS).fit(X_all, y)
    final_hgb = hgb().fit(X_all, y)
    final_lr = lr().fit(X_all, y)
    final_mc = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=n_mc, random_state=42, **LGB_PARAMS).fit(X_all, y_ord)
    paw_feats = [c for c in paw.columns if c not in ("Id", "Pawpularity")]
    final_paw = Ridge(alpha=10.0).fit(paw[paw_feats].astype(float), paw["Pawpularity"].values.astype(float))
    vc = adopt["RescuerID"].value_counts()
    shelter_volume = float(vc[vc > 1].median())

    breed_map = dict(zip(breeds["BreedID"].astype(int), breeds["BreedName"]))
    state_map = dict(zip(states["StateID"].astype(int), states["StateName"]))
    bundle = {
        "version": "4.0.0",
        "bin_model": final_lgb, "hgb_model": final_hgb, "lr_model": final_lr, "mc_model": final_mc, "paw_model": final_paw,
        "learned": state, "feature_cols": feat_cols, "blend_weights": BLEND_WEIGHTS, "shelter_volume": shelter_volume,
        "breed_map": breed_map, "state_map": state_map, "speed_to_days": SPEED_TO_DAYS.tolist(), "care_schedule_rm": CARE_SCHEDULE_RM,
        "lgb_iterations": n_lgb, "mc_iterations": n_mc,
    }
    bundle_path = ART / "furfund_models.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)
    joblib.dump(bundle, ART / "furfund_models_kaggle.joblib", compress=3)

    # latency: full single-listing path incl. feature engineering, text model, SVD, 3-model blend, ordinal, TreeSHAP
    sys.path.insert(0, str(BASE_DIR))
    from app import scoring_v4 as S4  # noqa: E402
    sample = adopt.iloc[7].to_dict()
    sample["is_solo_rescuer"] = True
    lat = []
    for i in range(60):
        ts = time.perf_counter()
        S4.score_row(sample, explain=True)
        if i >= 10:
            lat.append((time.perf_counter() - ts) * 1000)
    median_latency = round(float(np.median(lat)), 2)

    # ---------------- subgroup error analysis on OOF predictions ----------------
    p4 = O["v4_blend_nested"]; p1 = O["v1_lgb"]
    solo = vol_all == 1
    top_states = adopt["State"].value_counts().head(5).index.tolist()
    sub_defs = [("Dogs", adopt["Type"].values == 1), ("Cats", adopt["Type"].values == 2),
                ("Solo rescuer (1 listing)", solo), ("Multi-listing rescuer / shelter", ~solo),
                ("No photos", adopt["PhotoAmt"].values == 0), ("Injured (Health > 1)", adopt["Health"].values > 1),
                ("Senior (48+ months)", adopt["Age"].values >= 48), ("Puppy/kitten (<= 3 months)", adopt["Age"].values <= 3),
                ("Unvaccinated", adopt["Vaccinated"].values == 2), ("Description in BM", base_all["Is_BM_Desc"].values == 1)]
    sub_defs += [(f"State: {state_map.get(int(s), s)}", adopt["State"].values == s) for s in top_states]
    subgroups = {}
    for label, mask in sub_defs:
        if mask.sum() < 30 or len(np.unique(y[mask])) < 2:
            continue
        subgroups[label] = {"n": int(mask.sum()), "actual_long_stay_rate": round(float(y[mask].mean()), 4),
                            "v1_pred_mean": round(float(p1[mask].mean()), 4), "v4_pred_mean": round(float(p4[mask].mean()), 4),
                            "v1_roc_auc": round(float(roc_auc_score(y[mask], p1[mask])), 4),
                            "v4_roc_auc": round(float(roc_auc_score(y[mask], p4[mask])), 4),
                            "v4_ece": round(expected_calibration_error(y[mask], p4[mask]), 4),
                            "v4_brier": round(float(brier_score_loss(y[mask], p4[mask])), 4)}

    # failure modes: confident misses
    fn = (y == 1) & (p4 < 0.15)   # long-stay pets scored low risk
    fp = (y == 0) & (p4 > 0.60)   # adopted-sooner pets scored high risk
    def profile(mask):
        if mask.sum() == 0:
            return {"n": 0}
        d = adopt[mask]
        return {"n": int(mask.sum()), "share_solo_rescuer": round(float(solo[mask].mean()), 3),
                "share_dogs": round(float((d["Type"] == 1).mean()), 3), "median_age_months": float(d["Age"].median()),
                "median_photos": float(d["PhotoAmt"].median()), "share_no_photos": round(float((d["PhotoAmt"] == 0).mean()), 3),
                "median_desc_len": float(d["Description"].fillna("").str.len().median()),
                "share_unvaccinated": round(float((d["Vaccinated"] == 2).mean()), 3)}
    failure = {"long_stay_scored_below_0.15": profile(fn), "adopted_sooner_scored_above_0.60": profile(fp),
               "overall_reference": profile(np.ones(len(y), dtype=bool))}

    # calibration curve (10 quantile bins)
    def calib_curve(p, bins=10):
        q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[0] -= 1e-9
        idx = np.digitize(p, q[1:-1])
        return [{"bin": int(b), "pred_mean": round(float(p[idx == b].mean()), 4), "obs_rate": round(float(y[idx == b].mean()), 4),
                 "n": int((idx == b).sum())} for b in range(bins) if (idx == b).any()]

    shap_mean = np.mean(shap_abs, axis=0)
    shap_groups = group_contributions(list(A.columns), shap_mean)
    for r in shap_groups:
        r["mean_abs_log_odds"] = abs(r.pop("log_odds")); r.pop("direction")

    summary = json.loads((ART / "metrics_summary.json").read_text())
    v4 = {
        "cv_scheme": "5-fold GroupKFold by RescuerID; TF-IDF, SVD, text-risk model and target encodings fitted inside each training fold; target encoding and text-risk are inner-OOF (rescuer-grouped) on training rows; LightGBM early stopping uses an inner rescuer-grouped holdout of the training fold (outer validation labels never used).",
        "benchmark_table": table,
        "fold_roc_auc": fold_auc,
        "blend_weights_fixed": BLEND_WEIGHTS,
        "blend_weights_nested_per_fold": chosen,
        "ordinal_adoption_speed": {"v1": qwk_v1, "v4": qwk_v4},
        "subgroup_error_analysis": subgroups,
        "failure_modes": failure,
        "calibration_curve_v4": calib_curve(p4),
        "calibration_curve_v1": calib_curve(p1),
        "treeshap_group_importance": shap_groups,
        "runtime": {"bundle_mb": bundle_mb, "median_single_listing_ms_with_explanations": median_latency,
                    "lgb_iterations": n_lgb, "mc_iterations": n_mc, "n_features": len(feat_cols),
                    "pipeline_wall_sec": round(time.time() - t0, 1)},
        "features": {"v1_count": int(X0.shape[1]), "v4_count": len(feat_cols),
                     "added": [c for c in feat_cols if c not in X0.columns]},
    }
    summary["v4"] = v4
    summary["model_version"] = "4.0.0"
    (ART / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    (ART / "v4_benchmark.json").write_text(json.dumps(v4, indent=2))
    np.savez_compressed(ART / "v4_oof_predictions.npz", fold=fold_ids, y=y, **{k: v for k, v in O.items()})

    # ---------------- charts ----------------
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [t["model"].replace(" - reproduced", "").replace("v4 Diverse Ensemble", "v4 Ensemble") for t in table]
    x = np.arange(len(table)); bw = 0.38
    b1 = ax.bar(x - bw / 2, [t["roc_auc"] for t in table], bw, label="ROC-AUC", color="#1f6feb")
    b2 = ax.bar(x + bw / 2, [t["pr_auc"] for t in table], bw, label="PR-AUC", color="#2ea043")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylim(0, 0.9); ax.set_ylabel("5-fold GroupKFold (RescuerID)")
    ax.set_title("Long-Stay Risk P(AdoptionSpeed = 4): v1 vs v4 Leakage-Free Benchmarks")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(CHARTS / "05_v4_model_benchmarks.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for p, lab, col in [(p1, "v1 LightGBM", "#94a3b8"), (p4, "v4 Ensemble", "#1f6feb")]:
        cc = calib_curve(p)
        axes[0].plot([c["pred_mean"] for c in cc], [c["obs_rate"] for c in cc], "o-", label=f"{lab} (ECE {expected_calibration_error(y, p):.4f})", color=col)
    axes[0].plot([0, 0.8], [0, 0.8], "k--", lw=1, label="Perfect calibration")
    axes[0].set_xlabel("Mean predicted long-stay probability"); axes[0].set_ylabel("Observed long-stay rate")
    axes[0].set_title("Reliability (OOF, deciles)"); axes[0].legend(fontsize=8)
    sg = [(k, v) for k, v in subgroups.items()]
    ypos = np.arange(len(sg))
    axes[1].barh(ypos - 0.2, [v["v1_roc_auc"] for _, v in sg], 0.4, label="v1", color="#94a3b8")
    axes[1].barh(ypos + 0.2, [v["v4_roc_auc"] for _, v in sg], 0.4, label="v4", color="#1f6feb")
    axes[1].set_yticks(ypos); axes[1].set_yticklabels([f"{k} (n={v['n']})" for k, v in sg], fontsize=8)
    axes[1].set_xlim(0.5, 0.9); axes[1].set_xlabel("Subgroup ROC-AUC (OOF)"); axes[1].set_title("Subgroup Error Analysis"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CHARTS / "06_v4_calibration_subgroups.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    top = shap_groups[:12][::-1]
    ax.barh([r["label_en"] for r in top], [r["mean_abs_log_odds"] for r in top], color="#0d9488")
    ax.set_xlabel("Mean |TreeSHAP| contribution (log-odds), grouped, OOF validation folds")
    ax.set_title("v4 LightGBM: What Drives Long-Stay Risk")
    fig.tight_layout(); fig.savefig(CHARTS / "07_v4_treeshap_groups.png", dpi=150); plt.close(fig)

    print(pd.DataFrame(table).to_string(index=False))
    print("QWK v1", qwk_v1, "QWK v4", qwk_v4)
    print("nested weights", chosen, "fold auc", fold_auc)
    print("bundle MB", bundle_mb, "median ms", median_latency)
    print(json.dumps(subgroups, indent=1))
    print(json.dumps(failure, indent=1))
    print(json.dumps(shap_groups, indent=1))


if __name__ == "__main__":
    main()

"""
FurFund AI v4 - shared, leak-free feature engineering (training + serving).
MIT License

Every learned transform (TF-IDF, SVD, text-risk logistic regression, smoothed target
encodings) is fitted on training rows only and stored in the model bundle, so the web
app reproduces the exact training features for any fresh listing.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train_pipeline import engineer_tabular_features  # noqa: E402  (v1 feature set, reused unchanged)

BM_WORDS = r"\b(kucing|anjing|yang|dan|untuk|tidak|comel|jantan|betina|dengan|sudah|sangat|ini|anak|rumah|sayang|manja|boleh|atau|akan|kami|dia|mereka|belum|perlu|nak|ada)\b"
EN_WORDS = r"\b(the|and|is|to|of|for|with|very|she|he|her|his|this|dog|cat|puppy|kitten|home|love|loving|friendly|good|needs|looking)\b"
N_SVD = 24
TE_SMOOTHING = 20.0
TE_COLS = ("State", "Breed1")


def extra_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level features: language flags, description style, and domain interactions."""
    out = pd.DataFrame(index=df.index)
    d = df["Description"].fillna("").astype(str).str.lower()
    out["BM_Word_Count"] = d.str.count(BM_WORDS)
    out["EN_Word_Count"] = d.str.count(EN_WORDS)
    out["Is_BM_Desc"] = (out["BM_Word_Count"] > out["EN_Word_Count"]).astype(float)
    out["Desc_Sentences"] = d.str.count(r"[.!?]").astype(float)
    out["Desc_Digits"] = d.str.count(r"\d").astype(float)
    out["Desc_Has_Contact"] = d.str.contains(r"\d{7,}|whatsapp|call|hubungi|contact|sms|wasap|0\d\d-", regex=True).astype(float)
    out["Mentions_BM_Medical"] = d.str.contains(r"vaksin|mandul|kembiri|cacing|rawat", regex=True).astype(float)
    out["Mentions_BM_Traits"] = d.str.contains(r"comel|manja|jinak|aktif|nakal|sayang", regex=True).astype(float)
    out["Mentions_Special"] = d.str.contains(r"special needs|oku|blind|deaf|buta|pekak|disab|paraly|lumpuh|fiv|felv|cancer|kanser|amput", regex=True).astype(float)
    out["Mentions_GoodWith"] = d.str.contains(r"good with|ok with|gets along|sesuai dengan|boleh tinggal", regex=True).astype(float)
    out["Mentions_Fee_Adopt"] = d.str.contains(r"adoption fee|yuran", regex=True).astype(float)
    gaps = (df["Vaccinated"] == 2).astype(float) + (df["Dewormed"] == 2).astype(float) + (df["Sterilized"] == 2).astype(float)
    age = df["Age"].astype(float).clip(0, 300)
    out["Age_x_Gaps"] = np.log1p(age) * gaps
    out["Age_x_Unvacc"] = np.log1p(age) * (df["Vaccinated"] == 2).astype(float)
    out["Age_x_Unsteril"] = np.log1p(age) * (df["Sterilized"] == 2).astype(float)
    mixed = ((df["Breed2"] > 0) | (df["Breed1"] == 307)).astype(float)
    out["Fee_x_Mixed"] = np.log1p(df["Fee"].clip(0, 3000)) * mixed
    out["Fee_x_Purebred"] = np.log1p(df["Fee"].clip(0, 3000)) * (1 - mixed)
    out["Photo_x_Video"] = df["PhotoAmt"].clip(0, 30) * df["VideoAmt"].clip(0, 10)
    out["Media_Total"] = df["PhotoAmt"].clip(0, 30) + df["VideoAmt"].clip(0, 10)
    out["DescLen_per_Photo"] = df["Description"].fillna("").astype(str).str.len() / (1 + df["PhotoAmt"])
    out["Senior_x_Gaps"] = (age >= 48).astype(float) * gaps
    out["Baby_x_Unvacc"] = (age <= 3).astype(float) * (df["Vaccinated"] == 2).astype(float)
    out["Injury_x_NoPhoto"] = (df["Health"] > 1).astype(float) * (df["PhotoAmt"] == 0).astype(float)
    out["Qty_x_Type"] = df["Quantity"].clip(1, 30) * df["Type"]
    return out


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([engineer_tabular_features(df), extra_row_features(df)], axis=1)


def rescuer_volume_from_flags(is_solo: np.ndarray, shelter_volume: float) -> np.ndarray:
    """Fresh listing: the rescuer declares solo (volume 1) or shelter/multi-listing (median multi-listing volume)."""
    is_solo = np.asarray(is_solo, dtype=bool)
    return np.where(is_solo, 1.0, float(shelter_volume))


def _tfidf():
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)


def fit_learned(df_tr: pd.DataFrame, y_tr: np.ndarray) -> dict:
    desc = df_tr["Description"].fillna("").astype(str)
    tv = _tfidf()
    Xt = tv.fit_transform(desc)
    text_lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xt, y_tr)
    sv_tfidf = _tfidf()
    svd = TruncatedSVD(n_components=N_SVD, random_state=42)
    svd.fit(sv_tfidf.fit_transform(desc))
    prior = float(np.mean(y_tr))
    te = {}
    for col in TE_COLS:
        s = pd.DataFrame({"k": df_tr[col].values, "y": y_tr}).groupby("k")["y"].agg(["sum", "count"])
        te[col] = ((s["sum"] + TE_SMOOTHING * prior) / (s["count"] + TE_SMOOTHING)).to_dict()
    return {"text_tfidf": tv, "text_lr": text_lr, "svd_tfidf": sv_tfidf, "svd": svd, "te": te, "prior": prior}


def apply_learned(state: dict, df: pd.DataFrame, base: pd.DataFrame, text_risk: np.ndarray | None = None,
                  te_override: dict | None = None) -> pd.DataFrame:
    out = base.copy()
    for col in TE_COLS:
        if te_override is not None and col in te_override:
            out[f"TE_{col}"] = te_override[col]
        else:
            out[f"TE_{col}"] = df[col].map(state["te"][col]).fillna(state["prior"]).values.astype(float)
    desc = df["Description"].fillna("").astype(str)
    if text_risk is None:
        text_risk = state["text_lr"].predict_proba(state["text_tfidf"].transform(desc))[:, 1]
    out["Text_Risk"] = text_risk
    sv = state["svd"].transform(state["svd_tfidf"].transform(desc))
    for i in range(N_SVD):
        out[f"svd_{i}"] = sv[:, i]
    return out


def _smoothed_map(keys, y, prior):
    s = pd.DataFrame({"k": np.asarray(keys), "y": y}).groupby("k")["y"].agg(["sum", "count"])
    return ((s["sum"] + TE_SMOOTHING * prior) / (s["count"] + TE_SMOOTHING))


def inner_oof_learned(df_tr: pd.DataFrame, y_tr: np.ndarray, g_tr: np.ndarray, n_inner: int = 5) -> dict:
    """Out-of-fold values (by rescuer) of the learned features for the training rows of one outer fold."""
    n = len(df_tr)
    te_oof = {c: np.zeros(n) for c in TE_COLS}
    txt_oof = np.zeros(n)
    desc = df_tr["Description"].fillna("").astype(str).reset_index(drop=True)
    df_tr = df_tr.reset_index(drop=True)
    for a, b in GroupKFold(n_splits=n_inner).split(df_tr, y_tr, g_tr):
        prior = float(y_tr[a].mean())
        for c in TE_COLS:
            m = _smoothed_map(df_tr[c].values[a], y_tr[a], prior)
            te_oof[c][b] = pd.Series(df_tr[c].values[b]).map(m).fillna(prior).values
        tv = _tfidf()
        A = tv.fit_transform(desc.iloc[a])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(A, y_tr[a])
        txt_oof[b] = lr.predict_proba(tv.transform(desc.iloc[b]))[:, 1]
    return {"te": te_oof, "text": txt_oof}


def build_fold_matrices(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray, tr: np.ndarray, va: np.ndarray,
                        base_all: pd.DataFrame):
    """Leak-free train/validation matrices for one outer GroupKFold split."""
    state = fit_learned(df.iloc[tr], y[tr])
    inner = inner_oof_learned(df.iloc[tr], y[tr], groups[tr])
    A = apply_learned(state, df.iloc[tr].reset_index(drop=True), base_all.iloc[tr].reset_index(drop=True),
                      text_risk=inner["text"], te_override=inner["te"])
    B = apply_learned(state, df.iloc[va].reset_index(drop=True), base_all.iloc[va].reset_index(drop=True))
    return A, B, state


# ---------------------------------------------------------------------------
# Human-readable feature groups for TreeSHAP explanations (EN + BM)
# ---------------------------------------------------------------------------
FEATURE_GROUPS = [
    ("rescuer", ["Rescuer_Volume_log", "Is_Solo_Rescuer"], "Rescuer type (solo rescuer vs shelter)", "Jenis penyelamat (individu vs pusat perlindungan)"),
    ("age", ["Age", "Age_log1p", "Is_Baby", "Is_Senior"], "Age", "Umur"),
    ("photos", ["PhotoAmt", "No_Photo", "Low_Photo", "VideoAmt", "Photo_x_Video", "Media_Total"], "Photos & videos", "Gambar & video"),
    ("desc_text", ["Text_Risk"] + [f"svd_{i}" for i in range(N_SVD)], "Description wording (text model)", "Gaya penulisan penerangan (model teks)"),
    ("desc_style", ["Desc_Len", "Desc_Len_log1p", "Desc_Words", "Desc_Exclam", "Desc_Upper_Ratio", "Desc_Sentences", "Desc_Digits", "Desc_Has_Contact", "DescLen_per_Photo"], "Description length & style", "Panjang & gaya penerangan"),
    ("desc_keywords", ["Mentions_Urgent", "Mentions_Friendly", "Mentions_Medical", "Mentions_BM_Medical", "Mentions_BM_Traits", "Mentions_Special", "Mentions_GoodWith", "Mentions_Fee_Adopt", "BM_Word_Count", "EN_Word_Count", "Is_BM_Desc"], "Description keywords (EN/BM)", "Kata kunci penerangan (EN/BM)"),
    ("state", ["State", "TE_State"], "State / location", "Negeri / lokasi"),
    ("breed", ["Breed1", "Breed2", "Is_Mixed_Breed", "TE_Breed1"], "Breed", "Baka"),
    ("medical", ["Vaccinated", "Dewormed", "Sterilized", "Health", "Medical_Gaps", "Medical_Unknowns", "Has_Injury"], "Vaccination, sterilization & health", "Vaksinasi, pemandulan & kesihatan"),
    ("care_interaction", ["Age_x_Gaps", "Age_x_Unvacc", "Age_x_Unsteril", "Senior_x_Gaps", "Baby_x_Unvacc", "Injury_x_NoPhoto"], "Age x care-gap interaction", "Interaksi umur x jurang penjagaan"),
    ("fee", ["Fee", "Has_Fee", "Fee_log1p", "Fee_x_Mixed", "Fee_x_Purebred"], "Adoption fee", "Yuran pengambilan"),
    ("quantity", ["Quantity", "Qty_x_Type"], "Number of pets in listing", "Bilangan haiwan dalam penyenaraian"),
    ("species", ["Type"], "Species (dog/cat)", "Spesies (anjing/kucing)"),
    ("appearance", ["Gender", "Color1", "Color2", "Color3", "Num_Colors", "MaturitySize", "FurLength"], "Gender, colour, size & fur", "Jantina, warna, saiz & bulu"),
    ("name", ["Has_Name"], "Has a name", "Mempunyai nama"),
]
_GROUP_OF = {f: g[0] for g in FEATURE_GROUPS for f in g[1]}
_GROUP_LABEL = {g[0]: (g[2], g[3]) for g in FEATURE_GROUPS}


def group_contributions(feature_names: list[str], contrib: np.ndarray) -> list[dict]:
    """Aggregate per-feature TreeSHAP values (log-odds) into human-readable groups."""
    agg: dict[str, float] = {}
    for f, c in zip(feature_names, contrib):
        g = _GROUP_OF.get(f, f)
        agg[g] = agg.get(g, 0.0) + float(c)
    rows = []
    for g, v in agg.items():
        en, bm = _GROUP_LABEL.get(g, (g, g))
        rows.append({"group": g, "label_en": en, "label_bm": bm, "log_odds": round(v, 4),
                     "direction": "raises_risk" if v > 0 else "lowers_risk"})
    rows.sort(key=lambda r: -abs(r["log_odds"]))
    return rows


# ---------------------------------------------------------------------------
# Fast pure-Python replica of base_features for small batches (single fresh listing).
# Produces identical values to the pandas implementation (verified on all training rows).
# ---------------------------------------------------------------------------
_RE = {k: re.compile(v) for k, v in {
    "noname": r"no name|unnamed",
    "urgent": r"urgent|rescue|stray|abandon|injur|sick|help|vet|save|shelter",
    "friendly": r"friendly|sweet|playful|gentle|loving|cute|affectionate|calm",
    "medical": r"vaccin|deworm|spay|neuter|steril|clinic|medicat|surgery",
    "bm": BM_WORDS, "en": EN_WORDS, "sent": r"[.!?]", "digit": r"\d",
    "contact": r"\d{7,}|whatsapp|call|hubungi|contact|sms|wasap|0\d\d-",
    "bm_med": r"vaksin|mandul|kembiri|cacing|rawat", "bm_trait": r"comel|manja|jinak|aktif|nakal|sayang",
    "special": r"special needs|oku|blind|deaf|buta|pekak|disab|paraly|lumpuh|fiv|felv|cancer|kanser|amput",
    "goodwith": r"good with|ok with|gets along|sesuai dengan|boleh tinggal", "fee": r"adoption fee|yuran",
}.items()}


def _s(v) -> str:
    if v is None:
        return ""
    try:
        if isinstance(v, float) and np.isnan(v):
            return ""
    except TypeError:
        pass
    return str(v)


def fast_base_features(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for r in rows:
        g = lambda k, dflt=0: r.get(k, dflt) if r.get(k, dflt) is not None else dflt
        typ = float(g("Type", 1)); age = min(max(float(g("Age", 0)), 0.0), 300.0)
        b1 = float(g("Breed1")); b2 = float(g("Breed2"))
        c1 = float(g("Color1")); c2 = float(g("Color2")); c3 = float(g("Color3"))
        vac = float(g("Vaccinated", 2)); dew = float(g("Dewormed", 2)); ste = float(g("Sterilized", 2)); hea = float(g("Health", 1))
        qty = min(max(float(g("Quantity", 1)), 1.0), 30.0); fee = min(max(float(g("Fee", 0)), 0.0), 3000.0)
        vid = min(max(float(g("VideoAmt", 0)), 0.0), 10.0); pho = min(max(float(g("PhotoAmt", 0)), 0.0), 30.0)
        desc_raw = _s(r.get("Description")); name = _s(r.get("Name"))
        d = desc_raw.lower()
        gaps = float(vac == 2) + float(dew == 2) + float(ste == 2)
        mixed = float((b2 > 0) or (b1 == 307))
        f = {
            "Type": typ, "Age": age, "Age_log1p": float(np.log1p(age)), "Is_Baby": float(age <= 3), "Is_Senior": float(age >= 48),
            "Breed1": b1, "Breed2": b2, "Is_Mixed_Breed": mixed, "Gender": float(g("Gender", 1)),
            "Color1": c1, "Color2": c2, "Color3": c3, "Num_Colors": float(c1 > 0) + float(c2 > 0) + float(c3 > 0),
            "MaturitySize": float(g("MaturitySize", 2)), "FurLength": float(g("FurLength", 1)),
            "Vaccinated": vac, "Dewormed": dew, "Sterilized": ste, "Health": hea, "Medical_Gaps": gaps,
            "Medical_Unknowns": float(vac == 3) + float(dew == 3) + float(ste == 3), "Has_Injury": float(hea > 1),
            "Quantity": qty, "Fee": fee, "Has_Fee": float(fee > 0), "Fee_log1p": float(np.log1p(fee)),
            "State": float(g("State", 41326)), "VideoAmt": vid, "PhotoAmt": pho, "No_Photo": float(pho == 0), "Low_Photo": float(pho <= 1),
            "Has_Name": float(len(name.strip()) > 0 and not _RE["noname"].search(name.lower())),
            "Desc_Len": float(len(desc_raw)), "Desc_Len_log1p": float(np.log1p(len(desc_raw))),
            "Desc_Words": float(len(desc_raw.split())), "Desc_Exclam": float(desc_raw.count("!")),
            "Desc_Upper_Ratio": sum(1 for ch in desc_raw if ch.isupper()) / max(len(desc_raw), 1),
            "Mentions_Urgent": float(_RE["urgent"].search(d) is not None),
            "Mentions_Friendly": float(_RE["friendly"].search(d) is not None),
            "Mentions_Medical": float(_RE["medical"].search(d) is not None),
        }
        bm = float(len(_RE["bm"].findall(d))); en = float(len(_RE["en"].findall(d)))
        f.update({
            "BM_Word_Count": bm, "EN_Word_Count": en, "Is_BM_Desc": float(bm > en),
            "Desc_Sentences": float(len(_RE["sent"].findall(d))), "Desc_Digits": float(len(_RE["digit"].findall(d))),
            "Desc_Has_Contact": float(_RE["contact"].search(d) is not None),
            "Mentions_BM_Medical": float(_RE["bm_med"].search(d) is not None),
            "Mentions_BM_Traits": float(_RE["bm_trait"].search(d) is not None),
            "Mentions_Special": float(_RE["special"].search(d) is not None),
            "Mentions_GoodWith": float(_RE["goodwith"].search(d) is not None),
            "Mentions_Fee_Adopt": float(_RE["fee"].search(d) is not None),
            "Age_x_Gaps": float(np.log1p(age)) * gaps, "Age_x_Unvacc": float(np.log1p(age)) * float(vac == 2),
            "Age_x_Unsteril": float(np.log1p(age)) * float(ste == 2),
            "Fee_x_Mixed": float(np.log1p(fee)) * mixed, "Fee_x_Purebred": float(np.log1p(fee)) * (1 - mixed),
            "Photo_x_Video": pho * vid, "Media_Total": pho + vid, "DescLen_per_Photo": len(desc_raw) / (1 + pho),
            "Senior_x_Gaps": float(age >= 48) * gaps, "Baby_x_Unvacc": float(age <= 3) * float(vac == 2),
            "Injury_x_NoPhoto": float(hea > 1) * float(pho == 0), "Qty_x_Type": qty * typ,
        })
        recs.append(f)
    return pd.DataFrame(recs)

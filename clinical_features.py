"""Clinical feature engineering: ICD-10 hierarchy/HCC mapping, lab trajectories,
medication/polypharmacy features, utilisation history — mirrors the worked
example in Section A5.1 of the project brief.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Simplified HCC (Hierarchical Condition Category) risk-weight table.
# Real CMS HCC models have 80+ categories; this captures the clinically
# dominant chronic conditions used elsewhere in this project.
HCC_WEIGHTS = {
    "E11": 0.302,   # Diabetes without complication
    "N18.3": 0.069,  # CKD stage 3
    "I50": 0.368,    # Heart failure
    "J44": 0.335,    # COPD
    "I25": 0.174,    # Ischaemic heart disease
    "F32": 0.181,    # Major depressive disorder
}

CHARLSON_WEIGHTS = {
    "E11": 1, "N18.3": 2, "I50": 1, "J44": 1, "I25": 1, "F32": 0, "M17": 0, "E66": 0,
    "I10": 0, "E78.5": 0,
}

DDI_TABLE_IMPORT = None  # populated lazily to avoid circular import


def build_diagnosis_features(diagnoses: pd.DataFrame) -> pd.DataFrame:
    grouped = diagnoses.groupby("patient_id")["icd10_code"].apply(list)
    rows = []
    for pid, codes in grouped.items():
        hcc_score = sum(HCC_WEIGHTS.get(c, 0.0) for c in codes)
        hcc_count = sum(1 for c in codes if c in HCC_WEIGHTS)
        charlson = sum(CHARLSON_WEIGHTS.get(c, 0) for c in codes)
        rows.append({
            "patient_id": pid,
            "n_chronic_conditions": len(codes),
            "hcc_risk_score": round(hcc_score, 3),
            "hcc_count": hcc_count,
            "charlson_index": charlson,
            "has_diabetes": int("E11" in codes),
            "has_ckd": int("N18.3" in codes),
            "has_heart_failure": int("I50" in codes),
            "has_copd": int("J44" in codes),
        })
    return pd.DataFrame(rows)


def build_lab_features(labs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, g in labs.groupby("patient_id"):
        g = g.sort_values("visit")
        a1c = g["hba1c"].to_numpy()
        egfr = g["egfr"].to_numpy()
        a1c_slope = float(np.polyfit(g["visit"], a1c, 1)[0]) if len(g) > 1 else 0.0
        egfr_slope = float(np.polyfit(g["visit"], egfr, 1)[0]) if len(g) > 1 else 0.0
        rows.append({
            "patient_id": pid,
            "hba1c_latest": round(float(a1c[-1]), 2),
            "hba1c_trend_slope": round(a1c_slope, 3),
            "egfr_latest": round(float(egfr[-1]), 1),
            "egfr_trend_slope": round(egfr_slope, 3),
            "hba1c_worsening": int(a1c_slope > 0.15),
            "egfr_declining": int(egfr_slope < -1.5),
        })
    return pd.DataFrame(rows)


def build_medication_features(meds: pd.DataFrame) -> pd.DataFrame:
    from data.acquisition.synthetic_generator import DDI_TABLE

    rows = []
    for pid, g in meds.groupby("patient_id"):
        drugs = set(g["drug"])
        n_classes = g["drug_class"].nunique()
        major = moderate = 0
        drug_list = list(drugs)
        for i in range(len(drug_list)):
            for j in range(i + 1, len(drug_list)):
                pair = frozenset({drug_list[i], drug_list[j]})
                if pair in DDI_TABLE:
                    sev, _ = DDI_TABLE[pair]
                    if sev == "major":
                        major += 1
                    else:
                        moderate += 1
        rows.append({
            "patient_id": pid,
            "medication_count": len(drugs),
            "drug_class_diversity": n_classes,
            "ddi_major_count": major,
            "ddi_moderate_count": moderate,
            "polypharmacy_flag": int(len(drugs) >= 5),
        })
    return pd.DataFrame(rows)


def build_patient_feature_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    patients = tables["patients"]
    diag_feat = build_diagnosis_features(tables["diagnoses"])
    lab_feat = build_lab_features(tables["labs"])
    med_feat = build_medication_features(tables["medications"])
    util = tables["utilisation"]

    df = patients.merge(diag_feat, on="patient_id", how="left")
    df = df.merge(lab_feat, on="patient_id", how="left")
    df = df.merge(med_feat, on="patient_id", how="left")
    df = df.merge(util, on="patient_id", how="left")

    fill_zero = [
        "n_chronic_conditions", "hcc_risk_score", "hcc_count", "charlson_index",
        "has_diabetes", "has_ckd", "has_heart_failure", "has_copd",
        "medication_count", "drug_class_diversity", "ddi_major_count",
        "ddi_moderate_count", "polypharmacy_flag",
    ]
    for c in fill_zero:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    df["hba1c_latest"] = df["hba1c_latest"].fillna(5.5)
    df["hba1c_trend_slope"] = df["hba1c_trend_slope"].fillna(0.0)
    df["egfr_latest"] = df["egfr_latest"].fillna(90.0)
    df["egfr_trend_slope"] = df["egfr_trend_slope"].fillna(0.0)
    df["hba1c_worsening"] = df["hba1c_worsening"].fillna(0).astype(int)
    df["egfr_declining"] = df["egfr_declining"].fillna(0).astype(int)

    # 12-month forward cost target proxy: apply a modest trend uplift to current cost
    # (in production this would be the *next* 12-month claims window; synthetic data
    # only has one 12-month snapshot so we derive a labelled target with noise).
    rng = np.random.default_rng(7)
    trend_uplift = 1.0 + 0.05 * df["n_chronic_conditions"] + 0.08 * df["hba1c_worsening"] \
        + 0.10 * df["egfr_declining"]
    noise = rng.lognormal(mean=0, sigma=0.15, size=len(df))
    df["forward_12m_cost"] = (df["total_claims_cost_12m"] * trend_uplift * noise).round(2)
    return df

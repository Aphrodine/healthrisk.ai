"""
Synthetic healthcare-financial data generator.

Real access to MIMIC-IV (PhysioNet credentialed), ClinicalTrials.gov, FDA FAERS,
WHO GHO and CDC WONDER either requires a signed Data Use Agreement (MIMIC-IV) or
live network calls to public APIs. Neither is available in this build/CI
environment, so this module generates statistically realistic synthetic cohorts
that preserve the *structure* HealthRisk AI depends on:

  - ICD-10-style diagnosis codes with realistic comorbidity co-occurrence
  - Longitudinal lab trajectories (HbA1c, eGFR) with clinically plausible trends
  - Medication profiles with a known drug-drug interaction table
  - Hospital financial + clinical-quality panels
  - Pharmaceutical pipeline / clinical-trial signal panels

Swap `mode: live` in configs/config.yaml and implement the fetch_* functions
below against the real endpoints once credentialed access is available; the
downstream feature engineering / model code is agnostic to how the raw tables
were produced, as long as the schemas below are respected.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass


ICD10_CHRONIC = {
    "E11": ("Type 2 diabetes", 0.14, 3200),
    "I10": ("Essential hypertension", 0.30, 1400),
    "E78.5": ("Hyperlipidaemia", 0.22, 900),
    "N18.3": ("Chronic kidney disease stage 3", 0.06, 5200),
    "I50": ("Heart failure", 0.03, 9800),
    "J44": ("COPD", 0.05, 4600),
    "F32": ("Major depressive disorder", 0.08, 1600),
    "M17": ("Osteoarthritis of knee", 0.07, 2100),
    "I25": ("Ischaemic heart disease", 0.06, 7400),
    "E66": ("Obesity", 0.18, 1100),
}

# Approximate synergistic cost multiplier for comorbidity pairs (diabetes + CKD, etc.)
COMORBIDITY_SYNERGY = {
    frozenset({"E11", "N18.3"}): 2.1,
    frozenset({"E11", "I50"}): 1.8,
    frozenset({"I10", "I25"}): 1.6,
    frozenset({"E11", "I10"}): 1.3,
    frozenset({"J44", "I50"}): 2.4,
}

DRUG_CLASSES = {
    "metformin": "Biguanide",
    "lisinopril": "ACE inhibitor",
    "atorvastatin": "Statin",
    "amlodipine": "Calcium channel blocker",
    "insulin_glargine": "Insulin",
    "furosemide": "Loop diuretic",
    "albuterol": "Bronchodilator",
    "sertraline": "SSRI",
    "warfarin": "Anticoagulant",
    "ibuprofen": "NSAID",
}

# (drug_a, drug_b) -> (severity, mechanism)
DDI_TABLE = {
    frozenset({"metformin", "lisinopril"}): ("moderate", "renal clearance interaction, lactic acidosis risk"),
    frozenset({"warfarin", "ibuprofen"}): ("major", "additive bleeding risk"),
    frozenset({"lisinopril", "furosemide"}): ("moderate", "hypotension / renal function risk"),
    frozenset({"sertraline", "warfarin"}): ("moderate", "increased anticoagulant effect"),
}


@dataclass
class SyntheticDataConfig:
    n_patients: int = 20000
    n_hospitals: int = 15
    n_pharma_companies: int = 20
    n_insurance_members: int = 50000
    seed: int = 42


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_patients(cfg: SyntheticDataConfig) -> pd.DataFrame:
    rng = _rng(cfg.seed)
    n = cfg.n_patients
    age = np.clip(rng.normal(58, 17, n), 18, 95).round(0)
    sex = rng.choice(["F", "M"], n)
    region = rng.choice(["Northeast", "Southeast", "Midwest", "Southwest", "West"], n)
    plan = rng.choice(["Medicare Advantage", "Commercial", "Medicaid"], n, p=[0.35, 0.45, 0.20])
    return pd.DataFrame({
        "patient_id": np.arange(1, n + 1),
        "age": age.astype(int),
        "sex": sex,
        "region": region,
        "plan_type": plan,
    })


def generate_diagnoses(patients: pd.DataFrame, cfg: SyntheticDataConfig) -> pd.DataFrame:
    """Assign ICD-10 chronic condition codes with age-scaled prevalence."""
    rng = _rng(cfg.seed + 1)
    rows = []
    for _, p in patients.iterrows():
        age_factor = 1.0 + max(0, p["age"] - 50) * 0.02
        for code, (label, base_prev, _cost) in ICD10_CHRONIC.items():
            if rng.random() < min(0.9, base_prev * age_factor):
                rows.append({"patient_id": p["patient_id"], "icd10_code": code, "label": label})
    return pd.DataFrame(rows)


def generate_lab_trajectories(patients: pd.DataFrame, diagnoses: pd.DataFrame,
                               cfg: SyntheticDataConfig) -> pd.DataFrame:
    """4-visit HbA1c / eGFR trajectories, worse trends for diabetic / CKD patients."""
    rng = _rng(cfg.seed + 2)
    diabetic_ids = set(diagnoses.loc[diagnoses.icd10_code == "E11", "patient_id"])
    ckd_ids = set(diagnoses.loc[diagnoses.icd10_code == "N18.3", "patient_id"])
    rows = []
    for pid in patients.patient_id:
        base_a1c = rng.normal(7.2, 0.6) if pid in diabetic_ids else rng.normal(5.5, 0.3)
        trend_a1c = rng.normal(0.25, 0.15) if pid in diabetic_ids else rng.normal(0.0, 0.05)
        base_egfr = rng.normal(55, 8) if pid in ckd_ids else rng.normal(85, 10)
        trend_egfr = rng.normal(-2.5, 1.2) if pid in ckd_ids else rng.normal(-0.3, 0.5)
        for visit in range(4):
            rows.append({
                "patient_id": pid,
                "visit": visit,
                "hba1c": round(max(4.5, base_a1c + trend_a1c * visit + rng.normal(0, 0.15)), 2),
                "egfr": round(max(5, base_egfr + trend_egfr * visit + rng.normal(0, 2.0)), 1),
            })
    return pd.DataFrame(rows)


def generate_medications(patients: pd.DataFrame, diagnoses: pd.DataFrame,
                          cfg: SyntheticDataConfig) -> pd.DataFrame:
    rng = _rng(cfg.seed + 3)
    diag_by_pid = diagnoses.groupby("patient_id")["icd10_code"].apply(set)
    rows = []
    for pid in patients.patient_id:
        codes = diag_by_pid.get(pid, set())
        drugs = []
        if "E11" in codes:
            drugs += ["metformin"] + (["insulin_glargine"] if rng.random() < 0.25 else [])
        if "I10" in codes:
            drugs += ["lisinopril"] if rng.random() < 0.7 else ["amlodipine"]
        if "E78.5" in codes:
            drugs.append("atorvastatin")
        if "I50" in codes and rng.random() < 0.6:
            drugs.append("furosemide")
        if "J44" in codes:
            drugs.append("albuterol")
        if "F32" in codes and rng.random() < 0.5:
            drugs.append("sertraline")
        if rng.random() < 0.08:
            drugs.append("warfarin")
        if rng.random() < 0.10:
            drugs.append("ibuprofen")
        for d in set(drugs):
            rows.append({"patient_id": pid, "drug": d, "drug_class": DRUG_CLASSES.get(d, "Other")})
    return pd.DataFrame(rows)


def generate_utilisation(patients: pd.DataFrame, diagnoses: pd.DataFrame,
                          cfg: SyntheticDataConfig) -> pd.DataFrame:
    """12-month utilisation + cost, driven by comorbidity burden and synergy."""
    rng = _rng(cfg.seed + 4)
    diag_by_pid = diagnoses.groupby("patient_id")["icd10_code"].apply(set)
    rows = []
    for pid in patients.patient_id:
        codes = diag_by_pid.get(pid, set())
        base_cost = 1800.0
        for code in codes:
            base_cost += ICD10_CHRONIC[code][2]
        # comorbidity synergy multipliers
        codes_list = list(codes)
        for i in range(len(codes_list)):
            for j in range(i + 1, len(codes_list)):
                pair = frozenset({codes_list[i], codes_list[j]})
                if pair in COMORBIDITY_SYNERGY:
                    base_cost *= COMORBIDITY_SYNERGY[pair]
        noise = rng.lognormal(mean=0, sigma=0.4)
        total_cost = round(base_cost * noise, 2)
        hospitalisations = rng.poisson(0.15 + 0.05 * len(codes))
        ed_visits = rng.poisson(0.3 + 0.08 * len(codes))
        readmit_30d = 1 if (hospitalisations > 0 and rng.random() < 0.15 + 0.03 * len(codes)) else 0
        rows.append({
            "patient_id": pid,
            "hospitalisations_12m": int(hospitalisations),
            "ed_visits_12m": int(ed_visits),
            "readmit_30d": readmit_30d,
            "total_claims_cost_12m": total_cost,
        })
    return pd.DataFrame(rows)


def generate_hospitals(cfg: SyntheticDataConfig) -> pd.DataFrame:
    rng = _rng(cfg.seed + 5)
    n = cfg.n_hospitals
    op_margin = rng.normal(2.0, 2.5, n)
    dscr = np.clip(rng.normal(1.9, 0.5, n), 0.5, 4.0)
    days_cash = np.clip(rng.normal(75, 35, n), 5, 250)
    readmit_rate = np.clip(rng.normal(15.5, 3.0, n), 5, 30)
    cmi = np.clip(rng.normal(1.4, 0.2, n), 0.8, 2.2)
    hcahps = np.clip(rng.normal(3.3, 0.6, n), 1, 5)
    ed_boarding = np.clip(rng.normal(5.5, 2.5, n), 0.5, 15)
    medicare_share = np.clip(rng.normal(0.45, 0.12, n), 0.1, 0.85)
    medicaid_share = np.clip(rng.normal(0.20, 0.08, n), 0.02, 0.5)
    revenue_m = np.clip(rng.normal(450, 200, n), 60, 1800)
    return pd.DataFrame({
        "hospital_id": [f"HOSP-{i+1:03d}" for i in range(n)],
        "annual_revenue_m": revenue_m.round(1),
        "operating_margin_pct": op_margin.round(2),
        "dscr": dscr.round(2),
        "days_cash_on_hand": days_cash.round(0),
        "readmission_rate_30d_pct": readmit_rate.round(1),
        "case_mix_index": cmi.round(2),
        "hcahps_stars": hcahps.round(1),
        "ed_boarding_hours": ed_boarding.round(1),
        "medicare_share": medicare_share.round(3),
        "medicaid_share": medicaid_share.round(3),
    })


def generate_pharma_companies(cfg: SyntheticDataConfig) -> pd.DataFrame:
    rng = _rng(cfg.seed + 6)
    n = cfg.n_pharma_companies
    phases = rng.choice(["Phase I", "Phase II", "Phase III", "Filed"], n, p=[0.25, 0.35, 0.3, 0.1])
    phase_success = {"Phase I": 0.63, "Phase II": 0.31, "Phase III": 0.58, "Filed": 0.85}
    indications = rng.choice(
        ["Oncology", "Cardiometabolic", "Immunology", "Neurology", "Rare disease"], n
    )
    market_cap_b = np.clip(rng.lognormal(mean=1.0, sigma=1.1, size=n), 0.2, 60)
    cash_m = np.clip(rng.lognormal(mean=5.5, sigma=1.0, size=n), 20, 3000)
    enrollment_pct = np.clip(rng.normal(78, 20, n), 10, 105)
    peak_sales_b = np.clip(rng.lognormal(mean=0.2, sigma=0.9, size=n), 0.1, 8)
    return pd.DataFrame({
        "ticker": [f"PHRM{i+1:02d}" for i in range(n)],
        "lead_indication": indications,
        "lead_phase": phases,
        "phase_success_prob": [round(phase_success[p] * rng.uniform(0.85, 1.15), 3) for p in phases],
        "market_cap_b": market_cap_b.round(2),
        "cash_on_hand_m": cash_m.round(1),
        "enrollment_pct_of_target": enrollment_pct.round(1),
        "peak_sales_estimate_b": peak_sales_b.round(2),
        "discount_rate": round(rng.uniform(0.08, 0.12), 3),
    })


def generate_all(cfg: SyntheticDataConfig | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or SyntheticDataConfig()
    patients = generate_patients(cfg)
    diagnoses = generate_diagnoses(patients, cfg)
    labs = generate_lab_trajectories(patients, diagnoses, cfg)
    meds = generate_medications(patients, diagnoses, cfg)
    util = generate_utilisation(patients, diagnoses, cfg)
    hospitals = generate_hospitals(cfg)
    pharma = generate_pharma_companies(cfg)
    return {
        "patients": patients,
        "diagnoses": diagnoses,
        "labs": labs,
        "medications": meds,
        "utilisation": util,
        "hospitals": hospitals,
        "pharma": pharma,
    }


if __name__ == "__main__":
    import os
    out_dir = "artifacts/data/raw"
    os.makedirs(out_dir, exist_ok=True)
    tables = generate_all()
    for name, df in tables.items():
        df.to_csv(f"{out_dir}/{name}.csv", index=False)
        print(f"{name}: {df.shape}")

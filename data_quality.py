"""Data quality assessment protocol (Section A4.3): six-stage checks —
completeness, accuracy/consistency, timeliness, conformity, deduplication.
Applied to the synthetic tables as a stand-in for real MIMIC-IV/claims
ingestion QA."""
from __future__ import annotations

import pandas as pd


def completeness_audit(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isna().mean().sort_values(ascending=False)
    return missing.rename("missing_fraction").to_frame()


def consistency_checks(patients: pd.DataFrame, diagnoses: pd.DataFrame) -> list[str]:
    """Logical relationship checks (Section A4.3 example: pregnancy codes
    should not appear for male patients — generalised here to age-range
    sanity checks since the synthetic cohort has no pregnancy codes)."""
    issues = []
    if (patients["age"] < 0).any() or (patients["age"] > 120).any():
        issues.append("age out of plausible [0, 120] range")
    valid_ids = set(patients["patient_id"])
    orphan_diagnoses = set(diagnoses["patient_id"]) - valid_ids
    if orphan_diagnoses:
        issues.append(f"{len(orphan_diagnoses)} diagnosis rows reference unknown patient_id")
    return issues


def deduplication_check(patients: pd.DataFrame) -> dict:
    n_total = len(patients)
    n_unique = patients["patient_id"].nunique()
    return {"n_total": n_total, "n_unique": n_unique, "n_duplicates": n_total - n_unique}


def conformity_check_icd10(diagnoses: pd.DataFrame, valid_codes: set[str]) -> list[str]:
    invalid = set(diagnoses["icd10_code"].unique()) - valid_codes
    return sorted(invalid)


def run_quality_report(tables: dict[str, pd.DataFrame]) -> dict:
    from data.acquisition.synthetic_generator import ICD10_CHRONIC
    report = {
        "completeness": {
            name: completeness_audit(df)["missing_fraction"].to_dict()
            for name, df in tables.items()
        },
        "consistency_issues": consistency_checks(tables["patients"], tables["diagnoses"]),
        "deduplication": deduplication_check(tables["patients"]),
        "conformity_invalid_icd10_codes": conformity_check_icd10(
            tables["diagnoses"], set(ICD10_CHRONIC.keys())
        ),
    }
    return report

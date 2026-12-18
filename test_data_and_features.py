import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import pytest

from data.acquisition.synthetic_generator import generate_all, SyntheticDataConfig
from data.features.clinical_features import build_patient_feature_table
from data.features.financial_features import (
    build_hospital_credit_features, build_pharma_signal_features, rnpv,
)
from data.processing.data_quality import run_quality_report, deduplication_check


@pytest.fixture(scope="module")
def tables():
    return generate_all(SyntheticDataConfig(n_patients=1500, n_hospitals=15, n_pharma_companies=20))


@pytest.fixture(scope="module")
def patient_features(tables):
    return build_patient_feature_table(tables)


def test_generate_all_shapes(tables):
    assert len(tables["patients"]) == 1500
    assert len(tables["hospitals"]) == 15
    assert len(tables["pharma"]) == 20
    assert set(tables["diagnoses"]["patient_id"]).issubset(set(tables["patients"]["patient_id"]))


def test_no_duplicate_patients(tables):
    assert tables["patients"]["patient_id"].is_unique


def test_patient_feature_table_no_nans_in_core_cols(patient_features):
    core = ["hcc_risk_score", "n_chronic_conditions", "hba1c_latest", "egfr_latest",
            "forward_12m_cost"]
    assert patient_features[core].isna().sum().sum() == 0


def test_forward_cost_nonnegative(patient_features):
    assert (patient_features["forward_12m_cost"] >= 0).all()


def test_hospital_credit_features(tables):
    hf = build_hospital_credit_features(tables["hospitals"])
    assert "quality_trajectory_score" in hf.columns
    assert (hf["quality_trajectory_score"] >= 0).all()
    assert (hf["readmission_penalty_exposure_m"] >= 0).all()


def test_pharma_signal_features(tables):
    pf = build_pharma_signal_features(tables["pharma"])
    assert "rnpv_b" in pf.columns
    assert (pf["rnpv_b"] >= 0).all()


def test_rnpv_matches_manual_calc():
    # single cash flow, single probability, single year
    val = rnpv(cash_flows=[100], probabilities=[0.5], discount_rate=0.10, years=[1])
    expected = 0.5 * 100 / 1.10
    assert abs(val - expected) < 1e-2  # rnpv() rounds to 2 decimal places


def test_rnpv_zero_probability_gives_zero():
    assert rnpv([100, 200], [0, 0], 0.1, [1, 2]) == 0.0


def test_deduplication_check_no_duplicates(tables):
    result = deduplication_check(tables["patients"])
    assert result["n_duplicates"] == 0


def test_quality_report_no_consistency_issues(tables):
    report = run_quality_report(tables)
    assert report["consistency_issues"] == []
    assert report["conformity_invalid_icd10_codes"] == []

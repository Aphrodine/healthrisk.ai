import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import pytest

from data.acquisition.synthetic_generator import generate_all, SyntheticDataConfig
from data.features.clinical_features import build_patient_feature_table
from models.tabular.gbm_models import train_xgb_cost_model, FEATURE_COLS
from financial.insurance.actuarial_module import risk_stratify_book
from explainability.shap_analysis import (
    compute_shap_values, global_feature_importance, member_level_explanation,
    counterfactual_risk_tier, build_model_card, build_pdp_report,
)


@pytest.fixture(scope="module")
def fitted_model_and_data():
    tables = generate_all(SyntheticDataConfig(n_patients=800))
    pf = build_patient_feature_table(tables)
    model = train_xgb_cost_model(pf)
    return model, pf


def test_compute_shap_values_shape(fitted_model_and_data):
    model, pf = fitted_model_and_data
    explainer, shap_values, sample = compute_shap_values(model, pf, sample_size=100)
    assert shap_values.shape[0] == len(sample)
    assert shap_values.shape[1] == len(FEATURE_COLS)


def test_global_feature_importance_sorted(fitted_model_and_data):
    model, pf = fitted_model_and_data
    explainer, shap_values, sample = compute_shap_values(model, pf, sample_size=100)
    gfi = global_feature_importance(shap_values, FEATURE_COLS)
    assert list(gfi["mean_abs_shap"]) == sorted(gfi["mean_abs_shap"], reverse=True)


def test_member_level_explanation_has_prediction(fitted_model_and_data):
    model, pf = fitted_model_and_data
    explainer, shap_values, sample = compute_shap_values(model, pf, sample_size=100)
    row = pf.iloc[0]
    expl = member_level_explanation(explainer, model, row)
    assert "predicted_12m_cost" in expl
    assert len(expl["top_contributing_features"]) <= 6


def test_counterfactual_returns_nonempty_list(fitted_model_and_data):
    model, pf = fitted_model_and_data
    pf = risk_stratify_book(pf)
    row = pf.iloc[0]
    cf = counterfactual_risk_tier(row, row["risk_tier"])
    assert isinstance(cf, list) and len(cf) >= 1


def test_build_model_card_contains_sections():
    card = build_model_card(
        "Test Model", "Regression task", {"r2": 0.9}, "Synthetic data", ["Small sample"],
    )
    assert "# Model Card: Test Model" in card
    assert "## Evaluation Metrics" in card
    assert "## Known Limitations" in card


def test_partial_dependence_report(fitted_model_and_data, tmp_path):
    model, pf = fitted_model_and_data
    out_png = str(tmp_path / "pdp.png")
    report = build_pdp_report(model, pf, features=["hcc_risk_score", "age"])
    assert "hcc_risk_score" in report["tables"]
    assert "age" in report["tables"]
    assert os.path.exists(report["figure_path"])
    assert len(report["tables"]["age"]) > 0

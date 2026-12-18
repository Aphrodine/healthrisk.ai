import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import pytest

from data.acquisition.synthetic_generator import generate_all, SyntheticDataConfig
from data.features.clinical_features import build_patient_feature_table
from data.features.financial_features import build_hospital_credit_features, build_pharma_signal_features

from financial.insurance.actuarial_module import (
    fit_glm_premium_baseline, price_premium, shap_style_premium_breakdown,
    estimate_ibnr_chain_ladder, loss_ratio_report, risk_stratify_book,
)
from financial.credit_risk.hospital_credit_module import (
    traditional_pd_score, enhanced_pd_score, implied_credit_rating,
    bond_spread_impact_bps, early_warning_flags, build_credit_scorecard,
)
from financial.pharma.pharma_module import (
    enrollment_signal, binary_event_expected_value, position_sizing_signal,
    build_pharma_portfolio_signals, portfolio_summary_metrics,
)
from simulation.healthrisk_lab import (
    PortfolioState, generate_scenario, apply_scenario_to_state, run_simulation,
    certification_tier, SCENARIO_TYPES, GAME_MODES,
)
import numpy as np


@pytest.fixture(scope="module")
def tables():
    return generate_all(SyntheticDataConfig(n_patients=1000, n_hospitals=15, n_pharma_companies=20))


@pytest.fixture(scope="module")
def patient_features(tables):
    return build_patient_feature_table(tables)


# ---- Insurance ----

def test_glm_premium_positive(patient_features):
    glm = fit_glm_premium_baseline(patient_features)
    preds = glm.predict(patient_features[["age", "has_diabetes", "has_ckd", "has_heart_failure", "has_copd"]])
    premiums = price_premium(preds)
    assert (premiums > 0).all()


def test_shap_style_breakdown_sums_correctly(patient_features):
    row = patient_features.iloc[0]
    breakdown = shap_style_premium_breakdown(row)
    manual_sum = round(sum(v for k, v in breakdown.items() if k != "total_monthly_premium"), 2)
    assert breakdown["total_monthly_premium"] == manual_sum


def test_ibnr_chain_ladder_reserve_nonneg():
    result = estimate_ibnr_chain_ladder([1000, 1400, 1600, 1650])
    assert result["ibnr_reserve"] >= 0


def test_loss_ratio_flags():
    r = loss_ratio_report(1_000_000, 900_000)
    assert r["underpricing_risk_flag"] is True
    r2 = loss_ratio_report(1_000_000, 500_000)
    assert r2["regulatory_scrutiny_flag"] is True


def test_risk_stratify_book_has_three_tiers(patient_features):
    df = risk_stratify_book(patient_features)
    assert df["risk_tier"].dropna().nunique() <= 3


# ---- Hospital credit ----

def test_enhanced_pd_gte_traditional_for_deteriorating_hospital():
    row = pd.Series({
        "dscr": 2.0, "days_cash_on_hand": 95, "operating_margin_pct": 2.1,
        "readmission_rate_30d_pct": 16.8, "hcahps_stars": 3.0,
        "ed_boarding_hours": 6.5, "case_mix_index": 1.35,
    })
    trad = traditional_pd_score(row)
    enh = enhanced_pd_score(row)
    assert enh >= trad


def test_implied_credit_rating_monotonic():
    assert implied_credit_rating(0.0005) in ("AA",)
    assert implied_credit_rating(0.5) not in ("AA", "A")


def test_bond_spread_impact_positive_for_worsening_pd():
    assert bond_spread_impact_bps(0.018, 0.032) > 0


def test_early_warning_flags_detects_liquidity_stress():
    row = pd.Series({
        "readmission_rate_30d_pct": 10, "hcahps_stars": 4.5, "case_mix_index": 1.6,
        "ed_boarding_hours": 3, "days_cash_on_hand": 20, "medicaid_share": 0.1,
    })
    flags = early_warning_flags(row)
    assert "liquidity_stress" in flags


def test_credit_scorecard_full(tables):
    scorecard = build_credit_scorecard(tables["hospitals"])
    assert len(scorecard) == len(tables["hospitals"])
    assert (scorecard["pd_enhanced_1yr"] >= 0).all()


# ---- Pharma ----

def test_enrollment_signal_thresholds():
    assert enrollment_signal(95) == "POSITIVE"
    assert enrollment_signal(75) == "NEUTRAL"
    assert enrollment_signal(40) == "NEGATIVE"


def test_binary_event_ev_between_bounds():
    ev = binary_event_expected_value(5.0, 0.5)
    assert ev["downside_market_cap_b"] < ev["expected_value_b"] < ev["upside_market_cap_b"]


def test_position_sizing_sell_on_negative_signal():
    pos = position_sizing_signal(pipeline_ratio=1.5, ev_upside_pct=-15, enroll_signal="NEGATIVE")
    assert pos["signal"] == "SELL / AVOID"
    assert pos["recommended_position_pct"] == 0.0


def test_pharma_portfolio_signals_full(tables):
    pharma_signal_df = build_pharma_signal_features(tables["pharma"])
    port = build_pharma_portfolio_signals(pharma_signal_df)
    assert len(port) == len(tables["pharma"])
    summary = portfolio_summary_metrics(port)
    assert 0 <= summary["hit_rate"] <= 1


# ---- Simulation engine ----

def test_scenario_generation_valid_types():
    rng = np.random.default_rng(1)
    for q in range(1, 21):
        s = generate_scenario(rng, q)
        assert s["type"] in SCENARIO_TYPES + ["quiet_quarter"]
        assert 0 <= s["severity"] <= 1


def test_apply_scenario_changes_state():
    rng = np.random.default_rng(2)
    state = PortfolioState()
    before = state.total_value_m()
    impact = apply_scenario_to_state(state, {"quarter": 1, "type": "pandemic_outbreak", "severity": 0.8}, rng)
    after = state.total_value_m()
    assert impact["type"] == "pandemic_outbreak"
    assert before != after  # portfolio value moved


def test_run_simulation_full_10_year_master_mode():
    result = run_simulation(seed=11, mode="master")
    assert result["n_quarters"] == 40
    assert len(result["log"]) == 40
    score_dict = result["score"].as_dict()
    assert 0 <= score_dict["TOTAL (/1000)"] <= 1000


@pytest.mark.parametrize("mode", list(GAME_MODES.keys()))
def test_all_four_game_modes_run(mode):
    result = run_simulation(seed=13, mode=mode)
    assert result["mode"] == mode
    assert len(result["log"]) == result["n_quarters"]
    assert 0 <= result["mode_score"] <= result["mode_ceiling"]
    assert 0 <= result["mode_score_rescaled_to_1000"] <= 1000


def test_single_domain_modes_freeze_other_books():
    result = run_simulation(seed=9, mode="actuarial_challenge")
    log = result["log"]
    assert log["hospital_bonds_m"].nunique() == 1
    assert log["pharma_equity_m"].nunique() == 1
    assert log["insurance_book_m"].nunique() > 1


def test_default_duration_matches_brief_per_mode():
    assert GAME_MODES["actuarial_challenge"]["n_quarters"] == 20
    assert GAME_MODES["hospital_credit_analyst"]["n_quarters"] == 40
    assert GAME_MODES["pharma_portfolio_manager"]["n_quarters"] == 20
    assert GAME_MODES["master"]["n_quarters"] == 40


def test_certification_tiers():
    assert certification_tier(850) == "HealthRisk Expert (Gold)"
    assert certification_tier(700) == "HealthRisk Specialist (Silver)"
    assert certification_tier(550) == "HealthRisk Analyst (Bronze)"
    assert certification_tier(200) == "Not yet certified"

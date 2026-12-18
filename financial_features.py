"""Financial feature engineering: hospital credit ratios, insurance actuarial
features, pharmaceutical pipeline signal features (Section A5.2 / A5.3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_hospital_credit_features(hospitals: pd.DataFrame) -> pd.DataFrame:
    df = hospitals.copy()
    df["liquidity_stress_flag"] = (df["days_cash_on_hand"] < 60).astype(int)
    df["readmission_penalty_risk_flag"] = (df["readmission_rate_30d_pct"] > 15.5).astype(int)
    df["payer_mix_risk_flag"] = (df["medicaid_share"] > 0.30).astype(int)
    df["quality_trajectory_score"] = (
        0.35 * (df["readmission_rate_30d_pct"] / 30)
        + 0.25 * (1 - df["hcahps_stars"] / 5)
        + 0.20 * (df["ed_boarding_hours"] / 15)
        + 0.20 * (1 - df["case_mix_index"] / 2.2)
    ).round(3)
    # Estimated CMS readmission penalty exposure (~0.27% of revenue per pp above avg)
    df["readmission_penalty_exposure_m"] = np.clip(
        (df["readmission_rate_30d_pct"] - 15.5) * 0.0027 * df["annual_revenue_m"], 0, None
    ).round(2)
    return df


def build_insurance_member_features(clinical_df: pd.DataFrame) -> pd.DataFrame:
    df = clinical_df.copy()
    # SHAP-style additive premium decomposition components (simplified, matches A8.2 logic)
    df["risk_tier"] = pd.cut(
        df["hcc_risk_score"] + 0.1 * df["n_chronic_conditions"],
        bins=[-0.01, 0.15, 0.45, 100],
        labels=["Tier 1 (low)", "Tier 2 (moderate)", "Tier 3 (high)"],
    )
    return df


def rnpv(cash_flows: list[float], probabilities: list[float], discount_rate: float,
         years: list[float]) -> float:
    """Risk-adjusted NPV: rNPV = sum(P(success_i) * CF_i / (1+r)^t_i)."""
    total = 0.0
    for cf, p, t in zip(cash_flows, probabilities, years):
        total += p * cf / ((1 + discount_rate) ** t)
    return round(total, 2)


def build_pharma_signal_features(pharma: pd.DataFrame) -> pd.DataFrame:
    df = pharma.copy()
    df["enrollment_signal"] = np.where(df["enrollment_pct_of_target"] >= 90, "positive",
                                 np.where(df["enrollment_pct_of_target"] >= 70, "neutral", "negative"))
    # Simplified single-asset rNPV: peak sales -> assumed steady-state annual cash flow
    # realised over a 10 year commercial window, discounted from launch (~2 years out).
    df["annual_cf_at_peak_b"] = (df["peak_sales_estimate_b"] * 0.35).round(3)  # ~35% margin proxy
    df["rnpv_b"] = df.apply(
        lambda r: rnpv(
            cash_flows=[r["annual_cf_at_peak_b"]] * 8,
            probabilities=[r["phase_success_prob"]] * 8,
            discount_rate=r["discount_rate"],
            years=list(range(3, 11)),
        ),
        axis=1,
    )
    df["pipeline_to_market_cap_ratio"] = (df["rnpv_b"] / df["market_cap_b"]).round(3)
    df["cash_runway_months"] = (df["cash_on_hand_m"] / (df["market_cap_b"] * 8)).round(1)  # rough burn proxy
    return df

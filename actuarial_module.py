"""Insurance actuarial module (Section A2.1 / D2.3): GLM baseline premium
pricing, HealthRisk-AI-enhanced pricing, IBNR reserve estimation (chain
ladder proxy), member risk stratification, MLR / loss-ratio reporting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor


GLM_RATING_FACTORS = ["age", "has_diabetes", "has_ckd", "has_heart_failure", "has_copd"]


def fit_glm_premium_baseline(df: pd.DataFrame, target_col: str = "forward_12m_cost"):
    """Traditional GLM baseline using only demographic + coarse diagnosis flags
    (mirrors 'age, sex, region, plan design' rating factors in A2.1)."""
    model = PoissonRegressor(alpha=0.5, max_iter=500)
    model.fit(df[GLM_RATING_FACTORS], np.clip(df[target_col], 1, None))
    return model


def price_premium(base_cost_pred: np.ndarray, risk_margin_pct: float = 0.08,
                   admin_load_pct: float = 0.12, profit_margin_pct: float = 0.05) -> np.ndarray:
    """Premium = Expected Claims Cost + Risk Margin + Admin Loading + Profit Margin."""
    loaded = base_cost_pred * (1 + risk_margin_pct + admin_load_pct + profit_margin_pct)
    return loaded / 12.0  # monthly premium


def shap_style_premium_breakdown(row: pd.Series, base_rate: float = 520.0) -> dict:
    """Simplified additive premium decomposition matching the SHAP example in A8.2
    (a genuine SHAP TreeExplainer breakdown is produced in explainability/shap_analysis.py
    for the trained ensemble; this gives the same illustrative per-member narrative)."""
    contributions = {"base_rate_plan_region": base_rate}
    contributions["age"] = round(max(0, row["age"] - 40) * 3.0, 2)
    if row.get("has_diabetes", 0):
        contributions["diabetes_diagnosis"] = 95.0
    if row.get("has_ckd", 0):
        contributions["chronic_kidney_disease"] = 65.0
    if row.get("hba1c_worsening", 0):
        contributions["worsening_hba1c_trend"] = 45.0
    if row.get("egfr_declining", 0) == 0 and row.get("has_ckd", 0):
        contributions["stable_renal_function"] = -20.0
    if row.get("hospitalisations_12m", 0) == 0:
        contributions["no_prior_hospitalisations"] = -20.0
    contributions["total_monthly_premium"] = round(sum(contributions.values()), 2)
    return contributions


def estimate_ibnr_chain_ladder(monthly_paid_claims: np.ndarray) -> dict:
    """Simplified chain-ladder IBNR estimate on a triangle of monthly paid
    claims development (cumulative), returning ultimate loss & IBNR reserve."""
    triangle = np.array(monthly_paid_claims, dtype=float)
    n = len(triangle)
    cumulative = np.cumsum(triangle)
    if n < 2 or cumulative[-2] <= 0:
        dev_factor = 1.05
    else:
        dev_factor = cumulative[-1] / cumulative[-2]
    ultimate = cumulative[-1] * dev_factor
    ibnr = ultimate - cumulative[-1]
    return {
        "cumulative_paid": round(float(cumulative[-1]), 2),
        "development_factor": round(float(dev_factor), 4),
        "ultimate_loss_estimate": round(float(ultimate), 2),
        "ibnr_reserve": round(float(ibnr), 2),
    }


def loss_ratio_report(earned_premium: float, incurred_claims: float,
                       expense_ratio: float = 0.15) -> dict:
    loss_ratio = incurred_claims / earned_premium if earned_premium else np.nan
    combined_ratio = loss_ratio + expense_ratio
    return {
        "loss_ratio": round(loss_ratio, 4),
        "combined_ratio": round(combined_ratio, 4),
        "underpricing_risk_flag": bool(loss_ratio > 0.85),
        "regulatory_scrutiny_flag": bool(loss_ratio < 0.60),
    }


def risk_stratify_book(df: pd.DataFrame, risk_col: str = "hcc_risk_score") -> pd.DataFrame:
    df = df.copy()
    df["risk_tier"] = pd.cut(
        df[risk_col] + 0.1 * df.get("n_chronic_conditions", 0),
        bins=[-0.01, 0.15, 0.45, 100],
        labels=["Tier 1", "Tier 2", "Tier 3"],
    )
    return df

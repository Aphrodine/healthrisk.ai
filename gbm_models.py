"""XGBoost / LightGBM tabular baselines for healthcare cost prediction
(Section A7.1 / A7.2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error, r2_score

FEATURE_COLS = [
    "age", "n_chronic_conditions", "hcc_risk_score", "hcc_count", "charlson_index",
    "has_diabetes", "has_ckd", "has_heart_failure", "has_copd",
    "hba1c_latest", "hba1c_trend_slope", "egfr_latest", "egfr_trend_slope",
    "hba1c_worsening", "egfr_declining", "medication_count", "drug_class_diversity",
    "ddi_major_count", "ddi_moderate_count", "polypharmacy_flag",
    "hospitalisations_12m", "ed_visits_12m", "readmit_30d",
]
TARGET_COL = "forward_12m_cost"


def train_xgb_cost_model(df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS,
                          target_col: str = TARGET_COL, params: dict | None = None):
    params = params or dict(
        objective="reg:tweedie", tweedie_variance_power=1.5, learning_rate=0.03,
        max_depth=6, min_child_weight=50, subsample=0.8, colsample_bytree=0.7,
        n_estimators=400, random_state=42,
    )
    model = xgb.XGBRegressor(**params)
    model.fit(df[feature_cols], df[target_col])
    return model


def train_lgb_cost_model(df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS,
                          target_col: str = TARGET_COL, params: dict | None = None):
    params = params or dict(
        objective="tweedie", learning_rate=0.03, max_depth=7, num_leaves=63,
        n_estimators=400, random_state=42, verbosity=-1,
    )
    model = lgb.LGBMRegressor(**params)
    model.fit(df[feature_cols], df[target_col])
    return model


def evaluate_cost_model(model, df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS,
                         target_col: str = TARGET_COL) -> dict:
    preds = model.predict(df[feature_cols])
    preds = np.clip(preds, 0, None)
    actual = df[target_col].to_numpy()
    predictive_ratio = float(preds.sum() / actual.sum())
    mape = float(mean_absolute_percentage_error(actual, preds))
    r2 = float(r2_score(actual, preds))
    return {
        "predictive_ratio": round(predictive_ratio, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4),
    }


def cross_validated_feature_importance(df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS,
                                        target_col: str = TARGET_COL, n_splits: int = 5) -> pd.DataFrame:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    importances = np.zeros(len(feature_cols))
    for train_idx, _ in kf.split(df):
        model = train_xgb_cost_model(df.iloc[train_idx], feature_cols, target_col)
        importances += model.feature_importances_
    importances /= n_splits
    return pd.DataFrame({"feature": feature_cols, "importance": importances}) \
        .sort_values("importance", ascending=False).reset_index(drop=True)

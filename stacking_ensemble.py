"""Stacking ensemble (Section A7.3): Level-0 = XGBoost + LightGBM + clinical
NLP notes-signal + graph features; Level-1 meta-learner = Ridge regression,
trained with time-aware-style K-fold CV (patient-level fold split, since the
synthetic snapshot has no temporal axis to leak across)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_percentage_error

from models.tabular.gbm_models import (
    train_xgb_cost_model, train_lgb_cost_model, FEATURE_COLS, TARGET_COL,
)


def build_level0_predictions(df: pd.DataFrame, nlp_signal: np.ndarray,
                              graph_cols: list[str], n_splits: int = 5,
                              seed: int = 42) -> pd.DataFrame:
    """Out-of-fold Level-0 predictions to avoid leakage into the meta-learner."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_xgb = np.zeros(len(df))
    oof_lgb = np.zeros(len(df))
    idx = df.index.to_numpy()
    for train_i, val_i in kf.split(df):
        train_df, val_df = df.iloc[train_i], df.iloc[val_i]
        xgb_m = train_xgb_cost_model(train_df)
        lgb_m = train_lgb_cost_model(train_df)
        oof_xgb[val_i] = xgb_m.predict(val_df[FEATURE_COLS])
        oof_lgb[val_i] = lgb_m.predict(val_df[FEATURE_COLS])

    level0 = pd.DataFrame({
        "xgb_pred": np.clip(oof_xgb, 0, None),
        "lgb_pred": np.clip(oof_lgb, 0, None),
        "nlp_cost_signal": np.clip(nlp_signal, 0, None),
    }, index=df.index)
    for c in graph_cols:
        level0[c] = df[c].to_numpy()
    return level0


def fit_meta_learner(level0: pd.DataFrame, target: pd.Series, alpha: float = 1.0) -> Ridge:
    meta = Ridge(alpha=alpha, positive=False)
    meta.fit(level0, target)
    return meta


def ensemble_predict(meta: Ridge, level0: pd.DataFrame) -> np.ndarray:
    return np.clip(meta.predict(level0), 0, None)


def evaluate_ensemble_vs_baselines(df: pd.DataFrame, nlp_signal: np.ndarray,
                                    graph_cols: list[str]) -> dict:
    level0 = build_level0_predictions(df, nlp_signal, graph_cols)
    target = df[TARGET_COL]
    meta = fit_meta_learner(level0, target)
    ensemble_preds = ensemble_predict(meta, level0)

    results = {}
    for name, preds in [
        ("xgboost_only", level0["xgb_pred"]),
        ("lightgbm_only", level0["lgb_pred"]),
        ("stacking_ensemble", ensemble_preds),
    ]:
        results[name] = {
            "r2": round(r2_score(target, preds), 4),
            "mape": round(mean_absolute_percentage_error(target, preds), 4),
            "predictive_ratio": round(float(np.sum(preds) / np.sum(target)), 4),
        }
    results["meta_learner_weights"] = dict(zip(level0.columns, meta.coef_.round(4)))
    return results, meta, level0

"""Model explainability module (Section A8): SHAP analysis for the XGBoost
cost model, plus a counterfactual generator for insurance risk-tier
reassignment (Section A8.3)."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import shap

from models.tabular.gbm_models import FEATURE_COLS, TARGET_COL


def compute_shap_values(model, df: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS,
                         sample_size: int = 500, seed: int = 42):
    sample = df.sample(min(sample_size, len(df)), random_state=seed)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample[feature_cols])
    return explainer, shap_values, sample


def global_feature_importance(shap_values: np.ndarray, feature_cols: list[str]) -> pd.DataFrame:
    mean_abs = np.abs(shap_values).mean(axis=0)
    return pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs}) \
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def member_level_explanation(explainer, model, row: pd.Series,
                              feature_cols: list[str] = FEATURE_COLS, base_rate: float = 520.0) -> dict:
    """Per-member SHAP decomposition, framed as the additive premium
    narrative from Section A8.2."""
    x = row[feature_cols].to_frame().T.astype(float)
    shap_vals = explainer.shap_values(x)[0]
    contributions = dict(zip(feature_cols, shap_vals.round(2)))
    top = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
    predicted_cost = float(model.predict(x)[0])
    return {
        "predicted_12m_cost": round(predicted_cost, 2),
        "base_value": round(float(explainer.expected_value), 2),
        "top_contributing_features": top,
    }


def counterfactual_risk_tier(row: pd.Series, current_tier: str) -> list[str]:
    """Counterfactual explanations answering 'what would change the risk
    tier', mirroring the worked example in Section A8.3."""
    options = []
    if row.get("hba1c_worsening", 0):
        options.append(
            f"HbA1c trend reduction (currently worsening at slope "
            f"{row.get('hba1c_trend_slope', 0):.2f}/visit) — achievable with medication "
            f"intensification, would remove the worsening-trend penalty"
        )
    if row.get("hospitalisations_12m", 0) > 0:
        options.append(
            "One fewer hospitalisation in the trailing 12 months would remove the "
            "utilisation-driven premium loading"
        )
    if row.get("egfr_declining", 0):
        options.append(
            "Stabilising eGFR trajectory (currently declining) via nephrology "
            "follow-up would remove the renal-decline penalty"
        )
    if not options:
        options.append("No high-leverage single-factor change identified — member is "
                        "already at a low-risk clinical trajectory")
    return options


def build_model_card(model_name: str, task: str, metrics: dict, training_data: str,
                      limitations: list[str]) -> str:
    """Generates a Google Model Card-style markdown block for a given component."""
    lines = [
        f"# Model Card: {model_name}",
        "",
        f"**Task:** {task}",
        "",
        "## Training Data",
        training_data,
        "",
        "## Evaluation Metrics",
    ]
    for k, v in metrics.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Known Limitations"]
    for lim in limitations:
        lines.append(f"- {lim}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Partial dependence plots (Part D2.4, Day 14 deliverable: "Partial
# dependence plots for key features").
# ---------------------------------------------------------------------------

def compute_partial_dependence(model, df: pd.DataFrame, feature: str,
                                feature_cols: list[str] = FEATURE_COLS,
                                grid_resolution: int = 20) -> pd.DataFrame:
    """1-D partial dependence: average model prediction as `feature` is swept
    across its observed range with all other features held at their actual
    values (Friedman's PDP, computed directly via sklearn's
    `partial_dependence` against the fitted GBM)."""
    from sklearn.inspection import partial_dependence

    X = df[feature_cols].astype(float)
    result = partial_dependence(
        model, X, features=[feature_cols.index(feature)],
        grid_resolution=grid_resolution, kind="average",
    )
    grid = result["grid_values"][0] if "grid_values" in result else result["values"][0]
    avg_pred = result["average"][0]
    return pd.DataFrame({feature: grid, "avg_predicted_cost": avg_pred})


def plot_partial_dependence(model, df: pd.DataFrame, features: list[str],
                             feature_cols: list[str] = FEATURE_COLS,
                             out_path: str = "reports/partial_dependence_plots.png") -> str:
    """Renders a grid of PDP curves for the given features and saves a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(features)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for i, feat in enumerate(features):
        ax = axes[i // ncols][i % ncols]
        pdp_df = compute_partial_dependence(model, df, feat, feature_cols)
        ax.plot(pdp_df[feat], pdp_df["avg_predicted_cost"], marker="o", markersize=3)
        ax.set_xlabel(feat)
        ax.set_ylabel("avg. predicted 12m cost ($)")
        ax.set_title(f"PDP: {feat}")
        ax.grid(alpha=0.3)

    for j in range(len(features), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def build_pdp_report(model, df: pd.DataFrame, features: list[str],
                      feature_cols: list[str] = FEATURE_COLS) -> dict:
    """Returns per-feature PDP tables (for reports/JSON) alongside the
    combined PNG figure path."""
    tables = {feat: compute_partial_dependence(model, df, feat, feature_cols).to_dict(orient="records")
              for feat in features}
    png_path = plot_partial_dependence(model, df, features, feature_cols)
    return {"figure_path": png_path, "tables": tables}

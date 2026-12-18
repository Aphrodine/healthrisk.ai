"""
End-to-end HealthRisk AI pipeline runner.

Executes the full flow described in Part D of the project brief:
data generation -> feature engineering -> clinical NLP -> graph features ->
survival analysis -> tabular baselines -> stacking ensemble -> insurance /
credit risk / pharma modules -> explainability -> HealthRisk Lab simulation,
and writes summary reports to reports/.

Run: python run_pipeline.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import yaml
import mlflow

from data.acquisition.synthetic_generator import generate_all, SyntheticDataConfig
from data.features.clinical_features import build_patient_feature_table
from data.features.financial_features import build_hospital_credit_features, build_pharma_signal_features
from data.processing.data_quality import run_quality_report

from models.clinical_nlp.clinical_embedder import build_notes_corpus, ClinicalEmbedder
from models.graph_network.graph_features import build_graph_features
from models.survival.survival_models import (
    simulate_time_to_readmission, fit_cox_model, fit_random_survival_forest,
    fit_deepsurv, fit_dynamic_deephit,
)
from models.tabular.gbm_models import train_xgb_cost_model, train_lgb_cost_model, evaluate_cost_model, FEATURE_COLS, TARGET_COL
from models.ensemble.stacking_ensemble import build_level0_predictions, fit_meta_learner, ensemble_predict

from financial.insurance.actuarial_module import (
    fit_glm_premium_baseline, price_premium, estimate_ibnr_chain_ladder, loss_ratio_report,
    risk_stratify_book, shap_style_premium_breakdown,
)
from financial.credit_risk.hospital_credit_module import build_credit_scorecard
from financial.pharma.pharma_module import build_pharma_portfolio_signals, portfolio_summary_metrics

from explainability.shap_analysis import (
    compute_shap_values, global_feature_importance, member_level_explanation,
    counterfactual_risk_tier, build_model_card, build_pdp_report,
)
from simulation.healthrisk_lab import run_simulation, certification_tier


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    t0 = time.time()
    cfg = load_config()
    os.makedirs("reports", exist_ok=True)
    os.makedirs("artifacts/data/raw", exist_ok=True)
    os.makedirs("artifacts/data/features", exist_ok=True)
    os.makedirs("docs/model_cards", exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("HealthRisk-AI")
    mlflow_run = mlflow.start_run(run_name=f"pipeline-{int(t0)}")
    mlflow.log_params({
        "n_patients": cfg["data"]["n_patients"],
        "n_hospitals": cfg["data"]["n_hospitals"],
        "n_pharma_companies": cfg["data"]["n_pharma_companies"],
        "random_seed": cfg["data"]["random_seed"],
        "xgb_learning_rate": cfg["models"]["xgboost"]["learning_rate"],
        "xgb_max_depth": cfg["models"]["xgboost"]["max_depth"],
        "lgb_learning_rate": cfg["models"]["lightgbm"]["learning_rate"],
        "cox_penalizer": cfg["models"]["survival"]["cox_penalizer"],
        "ensemble_meta_learner": cfg["models"]["ensemble"]["meta_learner"],
        "simulation_n_quarters": cfg["simulation"]["n_quarters"],
    })
    mlflow.log_artifact("configs/config.yaml", artifact_path="config")

    print("=" * 70)
    print("HEALTHRISK AI — END-TO-END PIPELINE")
    print("=" * 70)

    # 1. Data acquisition (synthetic — see data/acquisition/synthetic_generator.py docstring)
    print("\n[1/8] Generating synthetic healthcare-financial cohort...")
    dcfg = SyntheticDataConfig(
        n_patients=cfg["data"]["n_patients"],
        n_hospitals=cfg["data"]["n_hospitals"],
        n_pharma_companies=cfg["data"]["n_pharma_companies"],
        seed=cfg["data"]["random_seed"],
    )
    tables = generate_all(dcfg)
    for name, df in tables.items():
        df.to_csv(f"artifacts/data/raw/{name}.csv", index=False)
    print(f"    patients={len(tables['patients'])}, hospitals={len(tables['hospitals'])}, "
          f"pharma={len(tables['pharma'])}")
    quality_report = run_quality_report(tables)
    with open("reports/data_quality_report.json", "w") as f:
        json.dump(quality_report, f, indent=2, default=str)
    print(f"    data quality: {len(quality_report['consistency_issues'])} consistency issues, "
          f"{quality_report['deduplication']['n_duplicates']} duplicate patients")

    # 2. Feature engineering
    print("\n[2/8] Engineering clinical + financial features...")
    patient_features = build_patient_feature_table(tables)
    hospital_features = build_hospital_credit_features(tables["hospitals"])
    pharma_features = build_pharma_signal_features(tables["pharma"])
    patient_features.to_csv("artifacts/data/features/patient_features.csv", index=False)

    # 3. Clinical NLP module
    print("\n[3/8] Training clinical NLP module (notes -> cost signal)...")
    notes = build_notes_corpus(patient_features, tables["diagnoses"], tables["medications"])
    merged = notes.merge(patient_features, on="patient_id")
    embedder = ClinicalEmbedder(n_components=32).fit(merged["note_text"], merged[TARGET_COL])
    nlp_signal_all = embedder.predict_cost_signal(merged["note_text"])
    nlp_r2 = embedder.r2_on_notes_alone(merged["note_text"], merged[TARGET_COL])
    print(f"    notes-alone R^2 = {nlp_r2} (target > 0.15)")
    mlflow.log_metric("clinical_nlp_notes_alone_r2", nlp_r2)

    # 4. Graph network features
    print("\n[4/8] Building comorbidity + drug-interaction graph features...")
    graph_features = build_graph_features(patient_features, tables["diagnoses"], tables["medications"])
    patient_features = patient_features.merge(graph_features, on="patient_id")
    graph_cols = ["graph_comorbidity_synergy", "graph_polypharmacy_risk", "graph_condition_centrality"]

    # 5. Survival analysis
    print("\n[5/8] Fitting survival models (Cox PH, RSF, DeepSurv, Dynamic-DeepHit)...")
    surv_df = simulate_time_to_readmission(patient_features)
    cph, cox_c_index = fit_cox_model(surv_df, penalizer=cfg["models"]["survival"]["cox_penalizer"])
    rsf, rsf_c_index = fit_random_survival_forest(surv_df.sample(min(3000, len(surv_df)), random_state=1))
    deepsurv_net, deepsurv_c_index = fit_deepsurv(surv_df, epochs=400)
    ddh_net, ddh_c_index = fit_dynamic_deephit(surv_df, tables["labs"], epochs=800)
    print(f"    Cox C-index = {cox_c_index}, RSF C-index = {rsf_c_index}, "
          f"DeepSurv C-index = {deepsurv_c_index}, Dynamic-DeepHit C-index = {ddh_c_index} "
          f"(target > 0.70)")
    mlflow.log_metrics({
        "survival_cox_c_index": cox_c_index,
        "survival_rsf_c_index": rsf_c_index,
        "survival_deepsurv_c_index": deepsurv_c_index,
        "survival_dynamic_deephit_c_index": ddh_c_index,
    })

    # 6. Tabular baselines + stacking ensemble
    print("\n[6/8] Training XGBoost/LightGBM baselines and stacking ensemble...")
    xgb_model = train_xgb_cost_model(patient_features)
    lgb_model = train_lgb_cost_model(patient_features)
    xgb_metrics = evaluate_cost_model(xgb_model, patient_features)
    lgb_metrics = evaluate_cost_model(lgb_model, patient_features)

    level0 = build_level0_predictions(patient_features, nlp_signal_all, graph_cols)
    meta = fit_meta_learner(level0, patient_features[TARGET_COL])
    ensemble_preds = ensemble_predict(meta, level0)
    ensemble_r2 = float(np.corrcoef(ensemble_preds, patient_features[TARGET_COL])[0, 1] ** 2)
    print(f"    XGBoost predictive_ratio={xgb_metrics['predictive_ratio']}, "
          f"LightGBM predictive_ratio={lgb_metrics['predictive_ratio']}")
    print(f"    Stacking ensemble out-of-fold R^2 (approx) = {round(ensemble_r2, 4)}")
    mlflow.log_metrics({
        "xgb_predictive_ratio": xgb_metrics["predictive_ratio"],
        "xgb_mape": xgb_metrics["mape"],
        "xgb_r2": xgb_metrics["r2"],
        "lgb_predictive_ratio": lgb_metrics["predictive_ratio"],
        "lgb_mape": lgb_metrics["mape"],
        "lgb_r2": lgb_metrics["r2"],
        "ensemble_oof_r2_approx": round(ensemble_r2, 4),
    })

    # 7. Financial modules
    print("\n[7/8] Running insurance, hospital credit, and pharma modules...")
    glm = fit_glm_premium_baseline(patient_features)
    glm_preds = glm.predict(patient_features[["age", "has_diabetes", "has_ckd", "has_heart_failure", "has_copd"]])
    premiums = price_premium(glm_preds)
    ibnr = estimate_ibnr_chain_ladder([1000, 1450, 1680, 1760, 1800])
    loss_ratio = loss_ratio_report(earned_premium=premiums.sum() * 12, incurred_claims=patient_features[TARGET_COL].sum())
    risk_book = risk_stratify_book(patient_features)

    credit_scorecard = build_credit_scorecard(tables["hospitals"])
    pharma_portfolio = build_pharma_portfolio_signals(pharma_features)
    pharma_summary = portfolio_summary_metrics(pharma_portfolio)

    # 8. Explainability + HealthRisk Lab simulation
    print("\n[8/8] Running SHAP explainability and HealthRisk Lab simulation (Master Mode)...")
    explainer, shap_values, sample = compute_shap_values(xgb_model, patient_features, sample_size=500)
    gfi = global_feature_importance(shap_values, FEATURE_COLS)
    example_row = risk_book.iloc[0]
    example_explanation = member_level_explanation(explainer, xgb_model, example_row)
    example_counterfactual = counterfactual_risk_tier(example_row, example_row["risk_tier"])

    pdp_report = build_pdp_report(
        xgb_model, patient_features,
        features=["hcc_risk_score", "n_chronic_conditions", "age", "hba1c_trend_slope"],
    )

    sim_result = run_simulation(seed=17, mode="master")
    sim_score = sim_result["score"].as_dict()
    sim_result["log"].to_csv("reports/healthrisk_lab_simulation_log.csv", index=False)

    # Also run the three single-domain modes for the full B1.3 game-mode coverage
    other_modes_summary = {}
    for m in ["actuarial_challenge", "hospital_credit_analyst", "pharma_portfolio_manager"]:
        r = run_simulation(seed=17, mode=m)
        other_modes_summary[m] = {
            "label": r["mode_label"],
            "n_quarters": r["n_quarters"],
            "mode_score": r["mode_score"],
            "mode_ceiling": r["mode_ceiling"],
            "rescaled_to_1000": r["mode_score_rescaled_to_1000"],
            "certification": certification_tier(r["mode_score_rescaled_to_1000"]),
        }

    # ---- Write reports ----
    summary = {
        "data": {"n_patients": len(tables["patients"]), "n_hospitals": len(tables["hospitals"]),
                  "n_pharma_companies": len(tables["pharma"])},
        "clinical_nlp": {"notes_alone_r2": nlp_r2, "target": ">0.15"},
        "survival": {"cox_c_index": cox_c_index, "rsf_c_index": rsf_c_index,
                     "deepsurv_c_index": deepsurv_c_index, "dynamic_deephit_c_index": ddh_c_index,
                     "target": ">0.70"},
        "tabular_baselines": {"xgboost": xgb_metrics, "lightgbm": lgb_metrics},
        "insurance": {
            "avg_monthly_premium": round(float(premiums.mean()), 2),
            "ibnr": ibnr,
            "loss_ratio_report": loss_ratio,
        },
        "hospital_credit": credit_scorecard.to_dict(orient="records"),
        "pharma_portfolio_summary": pharma_summary,
        "explainability": {
            "top_features": gfi.head(10).to_dict(orient="records"),
            "example_member_explanation": {
                "predicted_12m_cost": example_explanation["predicted_12m_cost"],
                "top_contributing_features": [
                    (f, float(v)) for f, v in example_explanation["top_contributing_features"]
                ],
            },
            "example_counterfactual": example_counterfactual,
            "partial_dependence_figure": pdp_report["figure_path"],
        },
        "healthrisk_lab_master_mode": {
            "n_quarters": sim_result["n_quarters"],
            "score": sim_score,
            "certification": certification_tier(sim_score["TOTAL (/1000)"]),
        },
        "healthrisk_lab_other_modes": other_modes_summary,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    with open("reports/pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    gfi.to_csv("reports/global_feature_importance.csv", index=False)
    credit_scorecard.to_csv("reports/hospital_credit_scorecard.csv", index=False)
    pharma_portfolio.to_csv("reports/pharma_portfolio_signals.csv", index=False)

    mlflow.log_metrics({
        "healthrisk_lab_master_total": sim_score["TOTAL (/1000)"],
        "avg_monthly_premium": summary["insurance"]["avg_monthly_premium"],
        "insurance_loss_ratio": loss_ratio["loss_ratio"],
    })
    mlflow.log_artifacts("reports", artifact_path="reports")

    # Model cards
    with open("docs/model_cards/cost_prediction_ensemble.md", "w") as f:
        f.write(build_model_card(
            "HealthRisk AI — 12-Month Cost Prediction Stacking Ensemble",
            "Regression: predict 12-month forward healthcare claims cost per member",
            {"xgboost_predictive_ratio": xgb_metrics["predictive_ratio"],
             "xgboost_mape": xgb_metrics["mape"], "xgboost_r2": xgb_metrics["r2"]},
            "Synthetic cohort generated by data/acquisition/synthetic_generator.py "
            "(stands in for credentialed MIMIC-IV + CMS claims access).",
            ["Trained on synthetic data; real-world recalibration required before deployment.",
             "Clinical NLP + GNN components are CPU-friendly reference implementations, "
             "not fine-tuned ClinicalBERT / trained GAT models — see module docstrings for "
             "the production swap-in path."],
        ))

    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETE in {summary['elapsed_seconds']}s")
    print(f"HealthRisk Lab Master Mode score: {sim_score['TOTAL (/1000)']}/1000 "
          f"-> {summary['healthrisk_lab_master_mode']['certification']}")
    print("Reports written to reports/, model cards to docs/model_cards/")
    print(f"MLflow run: {mlflow_run.info.run_id} (tracking uri: sqlite:///mlruns.db, "
          f"experiment: HealthRisk-AI)")
    print("=" * 70)

    mlflow.log_metric("elapsed_seconds", summary["elapsed_seconds"])
    mlflow.end_run()


if __name__ == "__main__":
    main()

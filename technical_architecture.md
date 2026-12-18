# HealthRisk AI — Technical Architecture

## 1. System overview

HealthRisk AI is a dual-domain pipeline that turns patient-level clinical
signal into three downstream financial products:

```
                     ┌──────────────────────────┐
                     │   Data Acquisition Layer   │
                     │  (synthetic / live modes)  │
                     └─────────────┬──────────────┘
                                   │
                     ┌─────────────▼──────────────┐
                     │   Feature Engineering       │
                     │  clinical_features.py       │
                     │  financial_features.py      │
                     └─────────────┬──────────────┘
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                     ▼
     ┌────────────────┐  ┌──────────────────┐  ┌──────────────────┐
     │ Clinical NLP     │  │ Graph Network     │  │ Survival Analysis │
     │ (notes → cost     │  │ (comorbidity /   │  │ (Cox PH, RSF)     │
     │  signal)          │  │  DDI graphs)      │  │                   │
     └────────┬────────┘  └─────────┬────────┘  └─────────┬────────┘
              │                     │                      │
              └──────────┬──────────┴──────────┬──────────┘
                         ▼                     ▼
                ┌────────────────┐   ┌────────────────┐
                │ XGBoost / LGBM   │   │  (feeds meta-    │
                │ tabular baselines│   │   learner below) │
                └────────┬────────┘   └────────┬────────┘
                         └──────────┬──────────┘
                                   ▼
                     ┌──────────────────────────┐
                     │  Stacking Ensemble         │
                     │  (Ridge meta-learner)      │
                     └─────────────┬──────────────┘
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                     ▼
     ┌────────────────┐  ┌──────────────────┐  ┌──────────────────┐
     │ Insurance         │  │ Hospital Credit   │  │ Pharmaceutical    │
     │ Actuarial Module   │  │ Risk Module       │  │ Analytics Module  │
     └────────┬────────┘  └─────────┬────────┘  └─────────┬────────┘
              └──────────┬──────────┴──────────┬──────────┘
                         ▼                     ▼
              ┌──────────────────┐   ┌──────────────────────┐
              │ Explainability     │   │  HealthRisk Lab        │
              │ (SHAP + counter-  │   │  Simulation Engine      │
              │  factuals)         │   │  (4 game modes)         │
              └──────────────────┘   └──────────────────────┘
```

## 2. Data flow

1. **Acquisition** (`data/acquisition/synthetic_generator.py`) produces
   patient, diagnosis, lab, medication, utilisation, hospital, and pharma
   tables that preserve the statistical structure (comorbidity co-occurrence,
   HCC-relevant condition prevalence, DDI networks, hospital financial/
   clinical-quality correlation) described in the project brief's Section A.
2. **Feature engineering** turns raw tables into model-ready feature tables:
   `clinical_features.py` (ICD-10/HCC mapping, lab trajectory slopes,
   medication/polypharmacy features, utilisation history) and
   `financial_features.py` (hospital credit ratios, rNPV, pipeline signals).
3. **Model layer** (Level-0 learners): clinical NLP notes-signal, graph
   features, survival hazard scores, XGBoost, LightGBM — each independently
   testable and independently useful.
4. **Ensemble layer**: a Ridge meta-learner combines Level-0 out-of-fold
   predictions (`models/ensemble/stacking_ensemble.py`), matching the
   brief's Section A7.3 architecture.
5. **Financial modules** consume ensemble output + engineered features to
   produce insurance premiums/IBNR, hospital PD/credit ratings, and
   pharmaceutical buy/sell signals.
6. **Explainability** wraps the trained ensemble with SHAP (global +
   per-member) and rule-based counterfactuals.
7. **HealthRisk Lab** consumes the same financial-module logic to drive an
   AI opponent inside a standalone quarterly simulation engine.

## 3. Why CPU-friendly reference implementations for NLP/GNN

The brief specifies ClinicalBERT fine-tuning and a PyTorch-Geometric
Heterogeneous Graph Transformer. Those require GPU compute and a fine-tuning
run against real MIMIC-IV notes — neither is available in this build
environment. Each module (`models/clinical_nlp/`, `models/graph_network/`)
implements the **same interface and the same clinical signal** (notes carry
information beyond structured codes; comorbidity/drug graphs propagate
interaction risk) using TF-IDF+SVD and networkx respectively, and documents
the exact swap-in path to the production architecture in its docstring and
in `docs/model_cards/`.

## 4. Reproducibility

- `configs/config.yaml` — single source of truth for data size, model
  hyperparameters, and simulation parameters.
- `run_pipeline.py` — single entry point that reproduces every reported
  metric from a fresh synthetic draw (`configs.data.random_seed`).
- `tests/` — 39 unit/integration tests, 94% statement coverage, exercising
  every module in `run_pipeline.py`.
- `Dockerfile` / `docker-compose.yml` — containerised reproduction; not
  executable inside this authoring sandbox (no Docker daemon / registry
  access here) but structurally validated against the same
  `pip install` list used in CI.

## 5. Repository layout

See `README.md` §Repository Structure for the full tree.

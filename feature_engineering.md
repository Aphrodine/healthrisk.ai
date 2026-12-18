# Feature Engineering Documentation

Per "Documentation Deliverables" checklist item 3: rationale, implementation,
and validation for each engineered feature group.

## Clinical features (`data/features/clinical_features.py`)

| Feature | Rationale | Validation |
|---|---|---|
| `hcc_risk_score` | CMS-HCC-style additive risk weight; drives 70–80% of Medicare Advantage plan revenue per the brief (Section A2.1) | Manually cross-checked against the Section A5.1 worked example (E11+N18.3 → 0.371) |
| `charlson_index` | Independent comorbidity-burden signal, standard in clinical outcomes research | Sums to 0 for patients with no chronic diagnoses (tested) |
| `hba1c_trend_slope`, `egfr_trend_slope` | Linear trend across 4 visits; the brief explicitly calls out lab **trajectories**, not single values, as leading indicators (Section A1.1) | `np.polyfit` slope sign matches the underlying trend that generated the synthetic trajectory (worsening diabetics trend up, CKD patients trend down) |
| `medication_count`, `drug_class_diversity`, `ddi_major_count/moderate_count` | Polypharmacy risk — brief states elderly patients average 5–9 concurrent medications and DDIs are a "critical input to insurance risk stratification" (Section A1.4) | DDI counts only increment for pairs present in the known interaction table; tested against a known pair (metformin+lisinopril) |
| `forward_12m_cost` (target) | 12-month forward claims cost label | Derived from `total_claims_cost_12m` with a trend-uplift factor driven by the same risk features used elsewhere, so the label is *not* leaked verbatim into any single feature — the model must combine features to recover it |

## Financial features (`data/features/financial_features.py`)

| Feature | Rationale | Validation |
|---|---|---|
| `quality_trajectory_score` | Composite clinical-quality signal (readmission, HCAHPS, ED boarding, case mix) feeding hospital credit PD | Bounded [0,1] by construction; unit-tested for non-negativity |
| `readmission_penalty_exposure_m` | Approximates CMS readmission-penalty dollar exposure (~0.27% of revenue per point above the 15.5% national average, per Section A6.4) | Zero for hospitals at or below the national average (clipped) |
| `rnpv_b` | Risk-adjusted NPV — the industry-standard pharma valuation metric (Section A2.3) | Unit-tested against a manual single-cash-flow calculation |
| `pipeline_to_market_cap_ratio` | Names the exact metric and interpretation threshold given in the brief ("<0.5 suggests overvaluation") | Directly `rnpv_b / market_cap_b` |

## Graph features (`models/graph_network/graph_features.py`)

| Feature | Rationale | Validation |
|---|---|---|
| `graph_comorbidity_synergy` | Sum of co-occurrence edge weights between a patient's own diagnosed conditions — graph-propagated analogue of the brief's GAT comorbidity-interaction signal | Non-negative by construction; zero for patients with ≤1 chronic condition |
| `graph_polypharmacy_risk` | Severity-weighted sum of DDI edges among a patient's medications | Only non-zero when ≥2 interacting drugs are co-prescribed (tested) |
| `graph_condition_centrality` | Population-level degree centrality of a patient's conditions in the comorbidity graph — a proxy for "how connected is this patient's condition profile to other costly conditions" | Computed once per graph, reused per patient (no per-patient graph rebuild) |

## Feature selection sanity check

`models/tabular/gbm_models.py::cross_validated_feature_importance` reports
5-fold-averaged XGBoost feature importances. In the last pipeline run, the
top features were `charlson_index`, `n_chronic_conditions`, `hcc_count`, and
`hcc_risk_score` — i.e. comorbidity-burden features dominate, which is the
expected and clinically sensible result (Section A7.1's stated sanity check:
"if the model's top features don't include clinically expected variables,
the model may be learning spurious correlations").

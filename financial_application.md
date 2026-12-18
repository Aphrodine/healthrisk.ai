# Financial Application Document

Demonstrates understanding of insurance actuarial science, hospital credit
risk, and pharmaceutical portfolio analytics, per the "Documentation
Deliverables" checklist item 5.

## 1. Health insurance actuarial module (`financial/insurance/actuarial_module.py`)

- **Premium formula**: `Premium = Expected Claims Cost + Risk Margin +
  Admin Loading + Profit Margin` (`price_premium`), applied to a GLM
  (Poisson regression — matches the brief's "GLM-based premium pricing")
  baseline that uses only coarse demographic/diagnosis-flag rating factors,
  intentionally mirroring the brief's description of *traditional* actuarial
  pricing before HealthRisk AI enhancement.
- **SHAP-style premium decomposition** (`shap_style_premium_breakdown`):
  reproduces the additive narrative format from Section A8.2 ("Your premium
  of $X/month includes: +$Y due to age..."), and is cross-checked against a
  genuine SHAP TreeExplainer breakdown of the trained ensemble in
  `explainability/shap_analysis.py::member_level_explanation`.
- **IBNR reserving** (`estimate_ibnr_chain_ladder`): a chain-ladder
  development-factor estimate on a cumulative-paid-claims triangle, the
  simplest form of the "chain ladder and Bornhuetter-Ferguson methods"
  named in the brief (Module 4 practical exercise).
- **Loss ratio / combined ratio** (`loss_ratio_report`): implements
  `LR = Incurred Claims / Earned Premiums` and flags both the
  underpricing risk threshold (>85%) and the regulatory-scrutiny threshold
  (<60%) named in Section A2.1.
- **Risk stratification** (`risk_stratify_book`): buckets members into
  three risk tiers from HCC score + comorbidity count, feeding the
  counterfactual "what would move a member to a lower tier" explanation in
  `explainability/shap_analysis.py::counterfactual_risk_tier`.

## 2. Hospital credit risk module (`financial/credit_risk/hospital_credit_module.py`)

- **Traditional PD** (`traditional_pd_score`): financial-ratios-only proxy
  using DSCR, days cash on hand, and operating margin — the brief's
  explicit description of how rating agencies (Moody's/S&P/Fitch) currently
  price hospital credit risk.
- **Enhanced PD** (`enhanced_pd_score`): adds a clinical-quality penalty
  term (readmission rate, HCAHPS, ED boarding, case-mix decline), directly
  reproducing the worked example in Section A6.4 where a hospital's implied
  rating moves from BBB+ to BBB− once clinical leading indicators are
  incorporated.
- **Bond spread impact** (`bond_spread_impact_bps`): converts a PD delta
  into an approximate spread-widening figure, calibrated so the same
  magnitude of PD change used in the brief's worked example (1.8%→3.2%)
  produces a comparable spread move (tens of basis points).
- **Early warning flags**: implements all six clinical leading indicators
  of financial distress named in Section A2.2 (rising readmissions,
  declining satisfaction, rising infection proxy via quality score,
  declining case mix, ED boarding, payer-mix vulnerability).

## 3. Pharmaceutical analytics module (`financial/pharma/pharma_module.py`)

- **rNPV valuation** — see `data/features/financial_features.py::rnpv`,
  used to derive `pipeline_to_market_cap_ratio`, the exact metric named in
  Section A2.3 ("Ratios below 0.5 suggest overvaluation or pipeline
  weakness").
- **Enrollment velocity signal** (`enrollment_signal`): reproduces the
  POSITIVE/NEUTRAL/NEGATIVE trichotomy from the worked example in Section
  A5.3.
- **Binary-event expected value** (`binary_event_expected_value`):
  computes an upside/downside market-cap scenario and a probability-weighted
  expected value, following the exact structure of the Section A6.5 worked
  example (0.52 × upside + 0.48 × downside).
- **Position sizing** (`position_sizing_signal`): translates the expected-
  value signal into a bounded portfolio allocation, reflecting the brief's
  repeated emphasis on limiting single-name exposure given binary trial-
  outcome risk ("position sizing limited to 2% of portfolio").

## 4. Cross-domain output

`run_pipeline.py` ties all three modules to a single ensemble-derived
clinical risk signal, so a member's clinical trajectory simultaneously
informs their insurance premium, the hospital treating them (via aggregate
readmission-rate pressure), and (indirectly, via the shared quarterly shock
scenarios) the pharmaceutical portfolio inside HealthRisk Lab — this is the
"intelligence gap" closure the brief's Executive Summary describes as the
project's core value proposition.

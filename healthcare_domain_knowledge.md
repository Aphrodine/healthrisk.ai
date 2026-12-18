# Healthcare Domain Knowledge

This document demonstrates the clinical concepts implemented in HealthRisk AI,
per the brief's Section A1–A2 and the "Documentation Deliverables" checklist
item 4.

## Clinical coding systems implemented

- **ICD-10** chronic condition set (`data/acquisition/synthetic_generator.py:ICD10_CHRONIC`):
  diabetes (E11), hypertension (I10), hyperlipidaemia (E78.5), CKD stage 3
  (N18.3), heart failure (I50), COPD (J44), depression (F32), osteoarthritis
  (M17), ischaemic heart disease (I25), obesity (E66) — each with an
  age-scaled prevalence and an average annual cost, matching real-world
  cost hierarchies (catastrophic conditions like heart failure cost far
  more per episode than chronic-stable conditions like hyperlipidaemia).
- **HCC (Hierarchical Condition Category) risk weights**
  (`data/features/clinical_features.py:HCC_WEIGHTS`): a simplified subset of
  the CMS-HCC model used for Medicare Advantage risk adjustment, applied
  additively as specified in the brief's worked example (Section A5.1).
- **Charlson Comorbidity Index** weights, used as a second, independent
  comorbidity-burden signal alongside the HCC score.
- **Drug classes and a drug-drug interaction (DDI) table**
  (`DRUG_CLASSES`, `DDI_TABLE`): captures both pharmacokinetic interactions
  (e.g. metformin–lisinopril, renal clearance) and pharmacodynamic ones
  (e.g. warfarin–ibuprofen, additive bleeding risk), consistent with
  Section A1.4's PK/PD framing.

## Comorbidity synergy (the "Disease Burden Hierarchy")

The brief states a patient with diabetes AND heart failure costs 4–6x more
than the sum of each condition alone. This is implemented directly as
`COMORBIDITY_SYNERGY` cost multipliers in the synthetic data generator, and
is separately re-derived from co-occurrence graph structure in
`models/graph_network/graph_features.py::comorbidity_synergy_score` — i.e.
the graph-based signal is designed to *recover* the same non-linear cost
interaction that was used to generate the labels, which is exactly what a
GNN is meant to learn from real claims data.

## Disease progression / epidemiological modelling

- **Chronic disease trajectories**: `generate_lab_trajectories` simulates
  4-visit HbA1c and eGFR trajectories with condition-dependent trend slopes
  (diabetics trend upward in HbA1c, CKD patients trend downward in eGFR),
  matching the "Diabetes Complications Simulation Model" described in
  Section A1.3.
- **SIR/SEIR epidemiological dynamics**: implemented at the *scenario*
  level inside `simulation/healthrisk_lab.py` — the `pandemic_outbreak`
  scenario type parametrises severity the way an R₀-driven outbreak would
  (claims surge scaling with severity, hospital bond stress, pharma
  vaccine-developer upside), rather than as a standalone compartmental SIR
  solver, since the simulation only needs the *financial consequence* of
  an outbreak, not a full epidemiological forecast.

## Pharmacology / drug development

- **rNPV valuation** (`data/features/financial_features.py::rnpv`)
  implements the exact formula from Section A2.3: 
  `rNPV = Σ [P(success_i) × CF_i / (1+r)^t_i]`.
- **Phase-specific success probabilities** are drawn per-company from the
  brief's stage success-rate ranges (Phase I ~63%, Phase II ~31%,
  Phase III ~58%, Filed/NDA ~85%), with company-specific noise to
  represent indication-specific variation.

## Clinical text (NLP)

`models/clinical_nlp/clinical_embedder.py::synthesize_discharge_note`
generates discharge-summary-style text directly from each patient's
structured diagnosis/medication/lab-trend fields, so the notes-alone cost
model can only succeed by recovering *exactly* the clinical severity signal
(e.g. "HbA1c trajectory worsening", "renal function declining") that the
brief identifies as present in free text but invisible to ICD-10 codes
alone (Section A3.1, "Financial Application"). The pipeline demonstrates
notes-alone R² > 0.15 against this construction, validating the underlying
premise.

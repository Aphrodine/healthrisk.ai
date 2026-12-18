# HealthRisk Lab — Game Design Document

## Concept

HealthRisk Lab is a quarterly-cycle simulation in which the player manages a
$500M diversified healthcare-financial portfolio — a health insurance book,
a hospital municipal-bond portfolio, a pharmaceutical equity book, and a
healthcare-sector credit facility — against a sequence of health-financial
shocks, competing against an AI opponent that uses the HealthRisk AI model
suite's decision logic.

Implemented in `simulation/healthrisk_lab.py`. This build ships **Master
Mode** (all four books simultaneously, 40 quarters / 10 years) as the
primary playable mode; the standalone single-book modes (Actuarial
Challenge, Hospital Credit Analyst, Pharmaceutical Portfolio Manager) are
directly derivable by scoring only the relevant `ScoreCard` category and
running the same engine with the other three books frozen — the scenario
engine and scoring logic do not need to change.

## Scenario engine (10 distinct shock types)

| Scenario | Primary impact |
|---|---|
| `pandemic_outbreak` | Insurance claims surge, hospital bond stress, pharma vaccine/diagnostic upside, credit facility draws |
| `drug_safety_crisis` | Pharma equity hit, modest insurance treatment-switching cost |
| `regulatory_reimbursement_change` | Hospital bond hit, credit facility draws |
| `hospital_system_merger` | Hospital bond gain (scale) + quality improvement |
| `seasonal_flu_wave` | Modest recurring insurance claims impact |
| `gene_therapy_approval` | Pharma upside, insurance reserve pressure (high-cost one-time treatment) |
| `biosimilar_launch` | Pharma hit (incumbent), insurance cost saving |
| `cyberattack_ehr_outage` | Hospital bond + quality-score hit |
| `opioid_litigation_ruling` | Pharma equity hit |
| `rural_hospital_closure` | Hospital bond hit, credit facility draws |

Each quarter, a scenario is drawn stochastically (65% "quiet quarter" —
matching the brief's emphasis that players must not overreact to every
signal — 35% an active shock with a randomised severity in [0.05, 1.0]).

## AI opponent

`ai_opponent_response()` implements the same *qualitative* logic as the
brief's worked "Optimal Player Response" examples in Section B3.2: for a
pandemic scenario it scales IBNR reserve increases and vaccine/diagnostic
pharma rotation with shock severity rather than reacting in a fixed,
scenario-blind way, and for a regulatory reimbursement shock it reduces
Medicare-dependent bond exposure proportionally.

## Scoring — 1000-point framework (Section B2.1)

| Category | Points | Signal used in this build |
|---|---|---|
| Insurance Management | 250 | Proximity of the reserve-adjusted MLR proxy to the 80–85% optimal band |
| Hospital Credit Analysis | 250 | Portfolio-average `hospital_bond_quality` after shocks |
| Pharmaceutical Alpha | 200 | Pharma book value relative to its starting $100M |
| Credit Facility Management | 150 | Inverse of the facility drawn-down fraction |
| Cross-Asset Risk Management | 100 | Inverse of realised shock severity absorbed each quarter |
| Speed & Decision Quality | 50 | Whether the AI-opponent-equivalent action was available/taken each quarter |

Per-quarter fractional scores are summed and capped at each category's
point ceiling in `run_simulation()`, so a full 40-quarter run naturally
saturates well-managed categories near their ceiling (as intended — a
player/AI that never lets reserves, bond quality, or facility draws drift
far from target should score close to the maximum).

## Certification tiers (Section B5)

Implemented in `certification_tier()`:

- **Bronze** (HealthRisk Analyst): ≥500 in the run
- **Silver** (HealthRisk Specialist): ≥650
- **Gold** (HealthRisk Expert): ≥800
- Below 500: not yet certified

(Platinum — top 1% across seasons — requires a persisted leaderboard across
many runs/users, which is a hosting concern outside this repository's
scope; the score/certification primitives it would be built on are all
here.)

## Educational objectives

Each scenario type forces the player to reason across at least two of the
four books simultaneously (e.g. a pandemic scenario requires reserve,
bond, pharma, *and* credit-facility decisions in the same quarter), which
is the explicit pedagogical goal stated in the brief's Problem Statement:
developing "integrated health-financial analytical capability" rather than
siloed single-domain skill.

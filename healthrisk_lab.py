"""
HealthRisk Lab — gamified simulation engine (Part B of the brief).

Quarterly-cycle simulation over a $500M diversified healthcare-financial
portfolio (insurance book, hospital bonds, pharma equities, credit facility),
with a scenario engine (10 distinct shock types), an AI opponent using the
HealthRisk AI model suite, and the 1000-point scoring framework from
Section B2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


SCENARIO_TYPES = [
    "pandemic_outbreak", "drug_safety_crisis", "regulatory_reimbursement_change",
    "hospital_system_merger", "seasonal_flu_wave", "gene_therapy_approval",
    "biosimilar_launch", "cyberattack_ehr_outage", "opioid_litigation_ruling",
    "rural_hospital_closure",
]

# Book-level field groups, used to freeze non-participating books in the
# single-domain game modes (Section B1.3, Modes 1-3).
BOOK_FIELDS = {
    "insurance": ["insurance_book_m", "ibnr_reserve_pct"],
    "hospital_bonds": ["hospital_bonds_m", "hospital_bond_quality"],
    "pharma": ["pharma_equity_m", "pharma_allocation"],
    "credit_facility": ["credit_facility_m", "credit_draws_pct"],
}

# Mode -> (active books, default duration in quarters, scoring categories,
# ceiling used for certification-tier rescaling). Mirrors Section B1.3.
GAME_MODES = {
    "actuarial_challenge": {
        "label": "Mode 1 - Actuarial Challenge",
        "active_books": {"insurance"},
        "n_quarters": 20,
        "score_categories": ["insurance_points"],
        "ceiling": 250,
    },
    "hospital_credit_analyst": {
        "label": "Mode 2 - Hospital Credit Analyst",
        "active_books": {"hospital_bonds"},
        "n_quarters": 40,
        "score_categories": ["hospital_credit_points"],
        "ceiling": 250,
    },
    "pharma_portfolio_manager": {
        "label": "Mode 3 - Pharmaceutical Portfolio Manager",
        "active_books": {"pharma"},
        "n_quarters": 20,
        "score_categories": ["pharma_points"],
        "ceiling": 200,
    },
    "master": {
        "label": "Mode 4 - Integrated Portfolio (Master Mode)",
        "active_books": {"insurance", "hospital_bonds", "pharma", "credit_facility"},
        "n_quarters": 40,
        "score_categories": ["insurance_points", "hospital_credit_points", "pharma_points",
                              "credit_facility_points", "cross_asset_points", "speed_points"],
        "ceiling": 1000,
    },
}


@dataclass
class PortfolioState:
    insurance_book_m: float = 150.0
    hospital_bonds_m: float = 150.0
    pharma_equity_m: float = 100.0
    credit_facility_m: float = 100.0
    ibnr_reserve_pct: float = 1.0        # multiple of "normal" reserve level
    hospital_bond_quality: float = 1.0   # 1.0 = investment grade average, lower = riskier
    pharma_allocation: dict = field(default_factory=lambda: {"vaccine_diagnostic": 0.15, "other": 0.85})
    credit_draws_pct: float = 0.30       # fraction of facility drawn
    quarter: int = 0
    history: list = field(default_factory=list)

    def total_value_m(self) -> float:
        return self.insurance_book_m + self.hospital_bonds_m + self.pharma_equity_m + self.credit_facility_m


@dataclass
class ScoreCard:
    insurance_points: float = 0.0
    hospital_credit_points: float = 0.0
    pharma_points: float = 0.0
    credit_facility_points: float = 0.0
    cross_asset_points: float = 0.0
    speed_points: float = 0.0

    def total(self) -> float:
        return (self.insurance_points + self.hospital_credit_points + self.pharma_points
                + self.credit_facility_points + self.cross_asset_points + self.speed_points)

    def as_dict(self) -> dict:
        return {
            "Insurance Management (/250)": round(self.insurance_points, 1),
            "Hospital Credit Analysis (/250)": round(self.hospital_credit_points, 1),
            "Pharmaceutical Alpha (/200)": round(self.pharma_points, 1),
            "Credit Facility Management (/150)": round(self.credit_facility_points, 1),
            "Cross-Asset Risk Management (/100)": round(self.cross_asset_points, 1),
            "Speed & Decision Quality (/50)": round(self.speed_points, 1),
            "TOTAL (/1000)": round(self.total(), 1),
        }


def generate_scenario(rng: np.random.Generator, quarter: int) -> dict:
    """Poisson-ish scenario arrival: most quarters are quiet, occasional shocks."""
    if rng.random() < 0.35:
        stype = rng.choice(SCENARIO_TYPES)
        severity = float(np.clip(rng.normal(0.5, 0.2), 0.05, 1.0))
        return {"quarter": quarter, "type": stype, "severity": round(severity, 2)}
    return {"quarter": quarter, "type": "quiet_quarter", "severity": 0.0}


def apply_scenario_to_state(state: PortfolioState, scenario: dict, rng: np.random.Generator) -> dict:
    """Applies a shock's financial impact to portfolio state; returns an impact log."""
    stype, sev = scenario["type"], scenario["severity"]
    impact = {"quarter": scenario["quarter"], "type": stype, "severity": sev}

    if stype == "pandemic_outbreak":
        claims_surge_m = state.insurance_book_m * 0.20 * sev
        state.insurance_book_m -= claims_surge_m
        state.ibnr_reserve_pct = max(state.ibnr_reserve_pct, 1.0 + sev)
        bond_hit = state.hospital_bonds_m * 0.10 * sev
        state.hospital_bonds_m -= bond_hit
        state.hospital_bond_quality *= (1 - 0.15 * sev)
        pharma_gain = state.pharma_equity_m * 0.30 * sev * state.pharma_allocation["vaccine_diagnostic"]
        state.pharma_equity_m += pharma_gain
        state.credit_draws_pct = min(0.9, state.credit_draws_pct + 0.15 * sev)
        impact.update({"claims_surge_m": round(claims_surge_m, 2), "bond_hit_m": round(bond_hit, 2),
                        "pharma_gain_m": round(pharma_gain, 2)})

    elif stype == "drug_safety_crisis":
        pharma_hit = state.pharma_equity_m * 0.15 * sev
        state.pharma_equity_m -= pharma_hit
        insurance_hit = state.insurance_book_m * 0.03 * sev
        state.insurance_book_m -= insurance_hit
        impact.update({"pharma_hit_m": round(pharma_hit, 2), "insurance_hit_m": round(insurance_hit, 2)})

    elif stype == "regulatory_reimbursement_change":
        bond_hit = state.hospital_bonds_m * 0.06 * sev
        state.hospital_bonds_m -= bond_hit
        state.hospital_bond_quality *= (1 - 0.05 * sev)
        state.credit_draws_pct = min(0.9, state.credit_draws_pct + 0.05 * sev)
        impact.update({"bond_hit_m": round(bond_hit, 2)})

    elif stype == "hospital_system_merger":
        bond_gain = state.hospital_bonds_m * 0.04 * sev
        state.hospital_bonds_m += bond_gain
        state.hospital_bond_quality = min(1.2, state.hospital_bond_quality * (1 + 0.03 * sev))
        impact.update({"bond_gain_m": round(bond_gain, 2)})

    elif stype == "seasonal_flu_wave":
        claims_m = state.insurance_book_m * 0.05 * sev
        state.insurance_book_m -= claims_m
        impact.update({"claims_m": round(claims_m, 2)})

    elif stype == "gene_therapy_approval":
        pharma_gain = state.pharma_equity_m * 0.12 * sev
        state.pharma_equity_m += pharma_gain
        reserve_pressure = state.insurance_book_m * 0.02 * sev
        state.insurance_book_m -= reserve_pressure
        impact.update({"pharma_gain_m": round(pharma_gain, 2), "reserve_pressure_m": round(reserve_pressure, 2)})

    elif stype == "biosimilar_launch":
        pharma_hit = state.pharma_equity_m * 0.05 * sev
        state.pharma_equity_m -= pharma_hit
        insurance_saving = state.insurance_book_m * 0.01 * sev
        state.insurance_book_m += insurance_saving
        impact.update({"pharma_hit_m": round(pharma_hit, 2), "insurance_saving_m": round(insurance_saving, 2)})

    elif stype == "cyberattack_ehr_outage":
        bond_hit = state.hospital_bonds_m * 0.03 * sev
        state.hospital_bonds_m -= bond_hit
        state.hospital_bond_quality *= (1 - 0.04 * sev)
        impact.update({"bond_hit_m": round(bond_hit, 2)})

    elif stype == "opioid_litigation_ruling":
        pharma_hit = state.pharma_equity_m * 0.08 * sev
        state.pharma_equity_m -= pharma_hit
        impact.update({"pharma_hit_m": round(pharma_hit, 2)})

    elif stype == "rural_hospital_closure":
        bond_hit = state.hospital_bonds_m * 0.05 * sev
        state.hospital_bonds_m -= bond_hit
        state.hospital_bond_quality *= (1 - 0.06 * sev)
        state.credit_draws_pct = min(0.9, state.credit_draws_pct + 0.04 * sev)
        impact.update({"bond_hit_m": round(bond_hit, 2)})

    else:
        # quiet quarter: modest positive drift on all books
        drift = 0.005
        state.insurance_book_m *= (1 + drift)
        state.hospital_bonds_m *= (1 + drift * 0.6)
        state.pharma_equity_m *= (1 + drift * 1.5)

    return impact


def ai_opponent_response(state: PortfolioState, scenario: dict) -> dict:
    """AI opponent mirrors the 'optimal player response' logic described in the
    worked examples of Section B3.2 — proportional, uncertainty-aware reactions."""
    stype, sev = scenario["type"], scenario["severity"]
    actions = {}
    if stype == "pandemic_outbreak":
        actions["ibnr_reserve_increase_pct"] = round(15 + 15 * sev, 1)
        actions["pharma_rebalance_to_vaccine_pct"] = round(min(30, 15 + 20 * sev), 1)
        actions["hospital_bond_derisk_pct"] = round(10 + 10 * sev, 1)
    elif stype == "drug_safety_crisis":
        actions["short_affected_pharma_pct"] = round(5 + 5 * sev, 1)
        actions["rotate_to_alternatives_pct"] = round(3 + 3 * sev, 1)
    elif stype == "regulatory_reimbursement_change":
        actions["reduce_medicare_dependent_bond_exposure_pct"] = round(5 + 5 * sev, 1)
    else:
        actions["monitoring_only"] = True
    return actions


def score_quarter(state: PortfolioState, impact: dict, ai_impact: dict, n_quarters: int = 40) -> ScoreCard:
    """Simplified per-quarter scoring contribution, scaled to the 1000-point
    framework in Section B2.1 (full-season totals are summed across quarters
    and normalised in `run_simulation`). `n_quarters` is the mode's actual
    session length, so a 20-quarter mode's per-quarter increments are sized
    to reach its own ceiling over 20 quarters, not diluted by a hardcoded
    40-quarter denominator."""
    sc = ScoreCard()
    mlr_proxy = np.clip(0.80 + 0.05 * abs(state.ibnr_reserve_pct - 1.1), 0.7, 1.0)
    sc.insurance_points = 250 * (1 - abs(mlr_proxy - 0.825) / 0.825) / n_quarters
    sc.hospital_credit_points = 250 * np.clip(state.hospital_bond_quality, 0, 1.2) / n_quarters
    pharma_health = np.clip(state.pharma_equity_m / 100.0, 0.5, 1.5)
    sc.pharma_points = 200 * pharma_health / n_quarters
    sc.credit_facility_points = 150 * (1 - state.credit_draws_pct) / n_quarters
    sc.cross_asset_points = 100 * (1 - min(1, abs(impact.get("severity", 0)) * 0.3)) / n_quarters
    sc.speed_points = 50 / n_quarters if ai_impact else 50 / n_quarters * 0.8
    return sc


def _snapshot_fields(state: PortfolioState, fields: list[str]) -> dict:
    return {f: (dict(getattr(state, f)) if isinstance(getattr(state, f), dict) else getattr(state, f))
            for f in fields}


def _restore_fields(state: PortfolioState, snapshot: dict) -> None:
    for f, val in snapshot.items():
        setattr(state, f, val)


def run_simulation(n_quarters: int | None = None, seed: int = 7,
                    initial_state: PortfolioState | None = None,
                    mode: str = "master"):
    """Runs a HealthRisk Lab session in the given game mode.

    mode: one of "actuarial_challenge", "hospital_credit_analyst",
    "pharma_portfolio_manager", "master" (Section B1.3). Single-domain
    modes freeze the books outside their scope (no shock impact applied to
    them) and score only their relevant category; `n_quarters` defaults to
    each mode's brief-specified duration if not overridden.
    """
    if mode not in GAME_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(GAME_MODES)}.")
    mode_cfg = GAME_MODES[mode]
    n_quarters = n_quarters or mode_cfg["n_quarters"]
    inactive_books = set(BOOK_FIELDS) - mode_cfg["active_books"]
    frozen_fields = [f for b in inactive_books for f in BOOK_FIELDS[b]]

    rng = np.random.default_rng(seed)
    state = initial_state or PortfolioState()
    log = []
    total_score = ScoreCard()

    for q in range(1, n_quarters + 1):
        scenario = generate_scenario(rng, q)
        frozen_snapshot = _snapshot_fields(state, frozen_fields)
        impact = apply_scenario_to_state(state, scenario, rng)
        _restore_fields(state, frozen_snapshot)  # undo any shock impact on out-of-scope books

        ai_actions = ai_opponent_response(state, scenario)
        q_score = score_quarter(state, impact, ai_actions, n_quarters=n_quarters)

        total_score.insurance_points += q_score.insurance_points
        total_score.hospital_credit_points += q_score.hospital_credit_points
        total_score.pharma_points += q_score.pharma_points
        total_score.credit_facility_points += q_score.credit_facility_points
        total_score.cross_asset_points += q_score.cross_asset_points
        total_score.speed_points += q_score.speed_points

        state.quarter = q
        log.append({
            "quarter": q, "scenario": scenario["type"], "severity": scenario["severity"],
            "portfolio_value_m": round(state.total_value_m(), 2),
            "insurance_book_m": round(state.insurance_book_m, 2),
            "hospital_bonds_m": round(state.hospital_bonds_m, 2),
            "pharma_equity_m": round(state.pharma_equity_m, 2),
            "credit_facility_m": round(state.credit_facility_m, 2),
            "hospital_bond_quality": round(state.hospital_bond_quality, 3),
            "ai_actions": ai_actions,
        })

    # normalise category totals to their point ceilings
    cap = {"insurance_points": 250, "hospital_credit_points": 250, "pharma_points": 200,
           "credit_facility_points": 150, "cross_asset_points": 100, "speed_points": 50}
    for field_name, ceiling in cap.items():
        val = getattr(total_score, field_name)
        setattr(total_score, field_name, min(ceiling, val))

    # zero out categories outside this mode's scope (single-domain modes
    # only ever accrue points in their own category, but be explicit)
    for cat in cap:
        if cat not in mode_cfg["score_categories"]:
            setattr(total_score, cat, 0.0)

    mode_score = sum(getattr(total_score, c) for c in mode_cfg["score_categories"])
    mode_score_rescaled_to_1000 = round(mode_score * (1000 / mode_cfg["ceiling"]), 1)

    return {
        "mode": mode,
        "mode_label": mode_cfg["label"],
        "n_quarters": n_quarters,
        "final_state": state,
        "score": total_score,
        "mode_score": round(mode_score, 1),
        "mode_ceiling": mode_cfg["ceiling"],
        "mode_score_rescaled_to_1000": mode_score_rescaled_to_1000,
        "log": pd.DataFrame(log),
    }


def certification_tier(total_score: float) -> str:
    if total_score >= 800:
        return "HealthRisk Expert (Gold)"
    if total_score >= 650:
        return "HealthRisk Specialist (Silver)"
    if total_score >= 500:
        return "HealthRisk Analyst (Bronze)"
    return "Not yet certified"

"""Pharmaceutical equity analytics module (Section A2.3 / D2.3): rNPV
valuation, clinical trial signal generation, portfolio position sizing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.features.financial_features import rnpv


def enrollment_signal(pct_of_target: float) -> str:
    if pct_of_target >= 90:
        return "POSITIVE"
    if pct_of_target >= 70:
        return "NEUTRAL"
    return "NEGATIVE"


def binary_event_expected_value(market_cap_b: float, success_prob: float,
                                 upside_multiple: float = 1.9, downside_multiple: float = 0.4) -> dict:
    upside = market_cap_b * upside_multiple
    downside = market_cap_b * downside_multiple
    ev = success_prob * upside + (1 - success_prob) * downside
    upside_pct = (upside / market_cap_b - 1) * 100
    downside_pct = (downside / market_cap_b - 1) * 100
    ev_upside_pct = (ev / market_cap_b - 1) * 100
    return {
        "upside_market_cap_b": round(upside, 2),
        "downside_market_cap_b": round(downside, 2),
        "expected_value_b": round(ev, 2),
        "upside_pct": round(upside_pct, 1),
        "downside_pct": round(downside_pct, 1),
        "expected_upside_pct": round(ev_upside_pct, 1),
    }


def position_sizing_signal(pipeline_ratio: float, ev_upside_pct: float,
                            enroll_signal: str, max_position_pct: float = 5.0) -> dict:
    if enroll_signal == "NEGATIVE" or ev_upside_pct < -10:
        signal, size = "SELL / AVOID", 0.0
    elif ev_upside_pct > 15 and pipeline_ratio < 1.0:
        signal, size = "BUY", min(max_position_pct, 3.0)
    elif ev_upside_pct > 0:
        signal, size = "MODERATE BUY", min(max_position_pct, 2.0)
    else:
        signal, size = "HOLD", 1.0
    return {"signal": signal, "recommended_position_pct": size}


def build_pharma_portfolio_signals(pharma_signal_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in pharma_signal_df.iterrows():
        ev = binary_event_expected_value(r["market_cap_b"], r["phase_success_prob"])
        pos = position_sizing_signal(r["pipeline_to_market_cap_ratio"], ev["expected_upside_pct"],
                                      r["enrollment_signal"])
        rows.append({
            "ticker": r["ticker"],
            "lead_indication": r["lead_indication"],
            "lead_phase": r["lead_phase"],
            "rnpv_b": r["rnpv_b"],
            "pipeline_to_market_cap_ratio": r["pipeline_to_market_cap_ratio"],
            "expected_value_b": ev["expected_value_b"],
            "expected_upside_pct": ev["expected_upside_pct"],
            "signal": pos["signal"],
            "recommended_position_pct": pos["recommended_position_pct"],
        })
    return pd.DataFrame(rows)


def portfolio_summary_metrics(portfolio_df: pd.DataFrame, benchmark_hit_rate: float = 0.55) -> dict:
    buys = portfolio_df[portfolio_df["signal"].isin(["BUY", "MODERATE BUY"])]
    hit_rate = (buys["expected_upside_pct"] > 0).mean() if len(buys) else 0.0
    return {
        "n_positions_recommended": int((portfolio_df["recommended_position_pct"] > 0).sum()),
        "total_allocation_pct": round(portfolio_df["recommended_position_pct"].sum(), 1),
        "hit_rate": round(float(hit_rate), 3),
        "meets_hit_rate_target": bool(hit_rate >= benchmark_hit_rate),
        "avg_expected_upside_pct": round(float(buys["expected_upside_pct"].mean()), 1) if len(buys) else 0.0,
    }

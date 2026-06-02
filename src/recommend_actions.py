"""Translate risk drivers into concise PMO interventions."""

from __future__ import annotations

import pandas as pd


ACTION_RULES = [
    ("blocker_age_p90", "Escalate dependency owner and set a 48-hour resolution checkpoint."),
    ("scope_volatility_index", "Freeze non-critical change requests until the next milestone review."),
    ("resource_overload_flag", "Rebalance workload, reduce WIP, or add temporary delivery capacity."),
    ("defect_burst_score", "Add a quality gate and defect triage before the next milestone."),
    ("decision_latency", "Move pending decisions into the executive review queue."),
    ("schedule_slip_rate", "Launch a recovery plan with weekly schedule-variance tracking."),
    ("dependency_pressure", "Map cross-team dependencies and assign accountable owners."),
]


DISPLAY_NAMES = {
    "blocker_age_p90": "Blocker ageing",
    "scope_volatility_index": "Scope volatility",
    "resource_overload_flag": "Resource overload",
    "defect_burst_score": "Defect burst",
    "decision_latency": "Decision latency",
    "schedule_slip_rate": "Schedule slippage",
    "dependency_pressure": "Dependency pressure",
}


def recommend_actions(row: pd.Series) -> tuple[str, str]:
    values = {
        "blocker_age_p90": row["blocker_age_p90"] / 35,
        "scope_volatility_index": row["scope_volatility_index"] / 2.2,
        "resource_overload_flag": row["resource_overload_flag"],
        "defect_burst_score": row["defect_burst_score"] / 2.4,
        "decision_latency": row["decision_latency"] / 18,
        "schedule_slip_rate": max(0, -row["schedule_slip_rate"]) / 2.2,
        "dependency_pressure": row["dependency_pressure"] / 22,
    }
    ranked = sorted(values, key=values.get, reverse=True)
    primary = ranked[0]
    action = dict(ACTION_RULES)[primary]
    return DISPLAY_NAMES[primary], action

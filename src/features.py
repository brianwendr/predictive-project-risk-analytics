"""Feature engineering for weekly PMO early-warning signals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "complexity_score",
    "team_size",
    "planned_duration_weeks",
    "budget_k_usd",
    "vendor_dependency",
    "cross_team_dependency_count",
    "week",
    "schedule_variance_pct",
    "backlog_items",
    "blocked_items",
    "avg_issue_age_days",
    "p90_issue_age_days",
    "requirement_change_count",
    "resource_utilization_pct",
    "defect_open_count",
    "critical_defect_count",
    "decision_pending_count",
    "avg_decision_age_days",
    "schedule_slip_rate",
    "backlog_growth_rate",
    "blocker_age_p90",
    "scope_volatility_index",
    "resource_overload_flag",
    "defect_burst_score",
    "decision_latency",
    "dependency_pressure",
    "recovery_momentum",
    "pmo_rule_score",
]


def _rolling_slope(values: pd.Series) -> float:
    clean = values.dropna().to_numpy()
    if len(clean) < 2:
        return 0.0
    return float(np.polyfit(np.arange(len(clean)), clean, 1)[0])


def engineer_features(data_dir: Path, output_path: Path | None = None) -> pd.DataFrame:
    projects = pd.read_csv(data_dir / "projects.csv")
    weekly = pd.read_csv(data_dir / "weekly_status.csv")
    labels = pd.read_csv(data_dir / "risk_labels.csv")

    frame = weekly.merge(projects, on="project_id", how="left").merge(
        labels, on=["project_id", "week"], how="left"
    )
    frame = frame.sort_values(["project_id", "week"]).reset_index(drop=True)
    group = frame.groupby("project_id", group_keys=False)

    frame["schedule_slip_rate"] = group["schedule_variance_pct"].transform(
        lambda s: s.rolling(4, min_periods=2).apply(_rolling_slope, raw=False)
    ).fillna(0)
    frame["backlog_growth_rate"] = group["backlog_items"].pct_change(4).replace(
        [np.inf, -np.inf], 0
    ).fillna(0).clip(-2, 4)
    frame["blocker_age_p90"] = frame["p90_issue_age_days"]
    frame["scope_volatility_index"] = group["requirement_change_count"].transform(
        lambda s: s.rolling(4, min_periods=1).std()
    ).fillna(0)
    frame["resource_overload_flag"] = (frame["resource_utilization_pct"] > 90).astype(int)
    rolling_defects = group["critical_defect_count"].transform(
        lambda s: s.rolling(4, min_periods=1).mean()
    )
    frame["defect_burst_score"] = (frame["critical_defect_count"] - rolling_defects).clip(lower=0)
    frame["decision_latency"] = frame["decision_pending_count"] * frame["avg_decision_age_days"]
    frame["dependency_pressure"] = (
        frame["cross_team_dependency_count"] + 1.8 * frame["blocked_items"] + 0.5 * frame["vendor_dependency"]
    )
    issue_recovery = -group["blocked_items"].diff().fillna(0)
    defect_recovery = -group["critical_defect_count"].diff().fillna(0)
    frame["recovery_momentum"] = issue_recovery + defect_recovery
    frame["pmo_rule_score"] = (
        0.25 * (-frame["schedule_variance_pct"]).clip(lower=0)
        + 0.20 * frame["blocker_age_p90"]
        + 0.20 * frame["scope_volatility_index"] * 10
        + 0.15 * frame["resource_overload_flag"] * 10
        + 0.10 * frame["defect_burst_score"] * 10
        + 0.10 * frame["decision_latency"]
    ).clip(0, 100)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
    return frame

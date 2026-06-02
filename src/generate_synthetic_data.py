"""Generate a realistic, non-confidential synthetic PMO portfolio."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_TYPES = ("software", "hardware", "data", "infra")
IMPORTANCE_LEVELS = ("low", "medium", "high")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def generate_portfolio(output_dir: Path, n_projects: int = 180, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    project_ids = [f"P{i:04d}" for i in range(1, n_projects + 1)]
    project_type = rng.choice(PROJECT_TYPES, n_projects, p=[0.38, 0.25, 0.2, 0.17])
    complexity = rng.integers(3, 11, n_projects)
    team_size = rng.integers(6, 61, n_projects)
    duration = rng.integers(16, 45, n_projects)
    vendor_dependency = rng.binomial(1, 0.42, n_projects)
    dependency_count = np.clip(rng.poisson(3 + complexity * 0.7), 0, 20)
    importance = rng.choice(IMPORTANCE_LEVELS, n_projects, p=[0.25, 0.5, 0.25])
    budget = np.round(rng.uniform(140, 900, n_projects) * (0.6 + complexity / 6), 1)

    projects = pd.DataFrame(
        {
            "project_id": project_ids,
            "project_type": project_type,
            "complexity_score": complexity,
            "team_size": team_size,
            "planned_duration_weeks": duration,
            "budget_k_usd": budget,
            "strategic_importance": importance,
            "vendor_dependency": vendor_dependency,
            "cross_team_dependency_count": dependency_count,
        }
    )

    weekly_rows: list[dict] = []
    issue_rows: list[dict] = []
    defect_rows: list[dict] = []
    change_rows: list[dict] = []
    label_rows: list[dict] = []

    for project in projects.itertuples(index=False):
        latent_risk = (
            -2.1
            + 0.18 * project.complexity_score
            + 0.08 * project.cross_team_dependency_count
            + 0.55 * project.vendor_dependency
            + rng.normal(0, 0.65)
        )
        cumulative_actual = 0.0
        cumulative_plan = 0.0
        issue_counter = 0
        defect_counter = 0
        change_counter = 0
        delay_pressure_history: list[float] = []

        for week in range(1, project.planned_duration_weeks + 1):
            lifecycle = week / project.planned_duration_weeks
            volatility = rng.normal(0, 0.75)
            scope_changes = max(0, int(rng.poisson(max(0.2, 0.45 + 0.42 * latent_risk + 0.9 * lifecycle))))
            blocked_items = max(0, int(rng.poisson(max(0.2, 0.6 + 0.5 * latent_risk + 0.1 * project.cross_team_dependency_count))))
            backlog_items = max(
                0,
                int(
                    rng.normal(
                        13 + 2.8 * project.complexity_score + week * max(0, latent_risk) * 0.75,
                        8,
                    )
                ),
            )
            avg_issue_age = max(1.0, rng.normal(5 + 3.6 * latent_risk + blocked_items * 1.1, 3))
            p90_issue_age = max(avg_issue_age + 2, avg_issue_age * rng.uniform(1.45, 2.25))
            utilization = np.clip(rng.normal(76 + 5 * latent_risk + scope_changes * 2.4, 9), 45, 118)
            open_defects = max(0, int(rng.poisson(max(0.2, 2 + 0.7 * project.complexity_score + 1.5 * latent_risk + 2 * lifecycle))))
            critical_defects = max(0, int(rng.poisson(max(0.08, 0.3 + 0.3 * latent_risk + 0.12 * open_defects))))
            pending_decisions = max(0, int(rng.poisson(max(0.1, 0.5 + 0.65 * latent_risk + scope_changes * 0.25))))
            avg_decision_age = max(0.0, rng.normal(2.0 + pending_decisions * 1.35 + latent_risk, 1.7))

            weekly_plan = 100 / project.planned_duration_weeks
            delivery_factor = np.clip(
                1
                - 0.045 * blocked_items
                - 0.03 * scope_changes
                - 0.018 * critical_defects
                - 0.012 * pending_decisions
                + rng.normal(0, 0.13),
                0.22,
                1.35,
            )
            cumulative_plan = min(100, cumulative_plan + weekly_plan)
            cumulative_actual = min(100, cumulative_actual + weekly_plan * delivery_factor)
            schedule_variance = cumulative_actual - cumulative_plan

            delivery_pressure = (
                -0.12 * schedule_variance
                + 0.055 * p90_issue_age
                + 0.35 * scope_changes
                + 0.7 * (utilization > 92)
                + 0.38 * critical_defects
                + 0.28 * pending_decisions
                + 0.05 * project.cross_team_dependency_count
                + volatility
            )
            delay_pressure_history.append(delivery_pressure)
            forward_pressure = np.mean(delay_pressure_history[-4:])
            delay_probability = float(_sigmoid(np.array([-2.35 + 0.54 * forward_pressure]))[0])
            escalation_probability = float(
                _sigmoid(
                    np.array(
                        [
                            -3.55
                            + 0.44 * forward_pressure
                            + 0.5 * (critical_defects >= 3)
                            + 0.4 * (pending_decisions >= 3)
                            + 0.3 * (project.strategic_importance == "high")
                        ]
                    )
                )[0]
            )
            delay_label = int(delay_probability + rng.normal(0, 0.08) > 0.58)
            escalation_label = int(escalation_probability + rng.normal(0, 0.07) > 0.56)
            expected_delay_days = max(0, int(round(2.8 * forward_pressure + rng.normal(1.5, 3))))
            risk_level = int(
                min(
                    3,
                    (delay_probability > 0.38)
                    + (delay_probability > 0.60)
                    + ((delay_probability > 0.76) or (escalation_probability > 0.62)),
                )
            )

            weekly_rows.append(
                {
                    "project_id": project.project_id,
                    "week": week,
                    "planned_progress_pct": round(cumulative_plan, 2),
                    "actual_progress_pct": round(cumulative_actual, 2),
                    "schedule_variance_pct": round(schedule_variance, 2),
                    "backlog_items": backlog_items,
                    "blocked_items": blocked_items,
                    "avg_issue_age_days": round(avg_issue_age, 2),
                    "p90_issue_age_days": round(p90_issue_age, 2),
                    "requirement_change_count": scope_changes,
                    "resource_utilization_pct": round(utilization, 2),
                    "defect_open_count": open_defects,
                    "critical_defect_count": critical_defects,
                    "decision_pending_count": pending_decisions,
                    "avg_decision_age_days": round(avg_decision_age, 2),
                }
            )
            label_rows.append(
                {
                    "project_id": project.project_id,
                    "week": week,
                    "delay_next_milestone": delay_label,
                    "escalation_next_4w": escalation_label,
                    "final_delay_days": expected_delay_days,
                    "risk_level": risk_level,
                }
            )

            for _ in range(blocked_items):
                issue_counter += 1
                issue_rows.append(
                    {
                        "issue_id": f"{project.project_id}-I{issue_counter:04d}",
                        "project_id": project.project_id,
                        "week": week,
                        "severity": rng.choice(["medium", "high", "critical"], p=[0.42, 0.42, 0.16]),
                        "issue_type": rng.choice(["dependency", "technical", "resource", "scope"]),
                        "aging_days": int(max(1, rng.normal(p90_issue_age * 0.8, 5))),
                        "owner_group": rng.choice(["engineering", "product", "vendor", "executive"]),
                    }
                )
            for _ in range(open_defects):
                defect_counter += 1
                defect_rows.append(
                    {
                        "defect_id": f"{project.project_id}-D{defect_counter:04d}",
                        "project_id": project.project_id,
                        "week": week,
                        "severity": rng.choice(["low", "medium", "high", "critical"], p=[0.22, 0.42, 0.25, 0.11]),
                        "status": rng.choice(["open", "resolved"], p=[0.66, 0.34]),
                    }
                )
            for _ in range(scope_changes):
                change_counter += 1
                change_rows.append(
                    {
                        "change_id": f"{project.project_id}-C{change_counter:04d}",
                        "project_id": project.project_id,
                        "week": week,
                        "change_type": rng.choice(["requirement", "design", "schedule", "vendor"]),
                        "impact": rng.choice(["low", "medium", "high"], p=[0.38, 0.43, 0.19]),
                    }
                )

    projects.to_csv(output_dir / "projects.csv", index=False)
    pd.DataFrame(weekly_rows).to_csv(output_dir / "weekly_status.csv", index=False)
    pd.DataFrame(issue_rows).to_csv(output_dir / "issues.csv", index=False)
    pd.DataFrame(defect_rows).to_csv(output_dir / "defects.csv", index=False)
    pd.DataFrame(change_rows).to_csv(output_dir / "change_requests.csv", index=False)
    pd.DataFrame(label_rows).to_csv(output_dir / "risk_labels.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--projects", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_portfolio(args.output_dir, args.projects, args.seed)
    print(f"Generated synthetic PMO portfolio in {args.output_dir}")


if __name__ == "__main__":
    main()

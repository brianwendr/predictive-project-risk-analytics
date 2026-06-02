"""Train interpretable PMO risk models and generate portfolio artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS, engineer_features
from src.recommend_actions import recommend_actions


def _split_by_project(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    projects = sorted(frame["project_id"].unique())
    cutoff = int(len(projects) * 0.8)
    train_projects = set(projects[:cutoff])
    return frame[frame["project_id"].isin(train_projects)].copy(), frame[~frame["project_id"].isin(train_projects)].copy()


def _classification_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    prediction = (probabilities >= 0.5).astype(int)
    return {
        "precision": round(precision_score(y_true, prediction, zero_division=0), 3),
        "recall": round(recall_score(y_true, prediction, zero_division=0), 3),
        "f1": round(f1_score(y_true, prediction, zero_division=0), 3),
        "pr_auc": round(average_precision_score(y_true, probabilities), 3),
        "roc_auc": round(roc_auc_score(y_true, probabilities), 3),
    }


def _escape(text: object) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _write_svg(path: Path, title: str, body: str, width: int = 960, height: int = 560) -> None:
    path.write_text(
        f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">
<style>
  .bg{{fill:#f7faf9}} .panel{{fill:#fff;stroke:#d8e1e0}} .title{{font:700 26px Arial;fill:#203334}}
  .label{{font:600 15px Arial;fill:#31494b}} .small{{font:500 13px Arial;fill:#657578}}
  .axis{{stroke:#b8c6c7;stroke-width:1}} .grid{{stroke:#e5ebeb;stroke-width:1}}
</style>
<rect class="bg" width="100%" height="100%" rx="18"/>
<text class="title" x="44" y="54">{_escape(title)}</text>
{body}
</svg>"""
    )


def _make_figures(test: pd.DataFrame, figures_dir: Path, delay_model: RandomForestClassifier) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    latest = test.sort_values("week").groupby("project_id").tail(1).sort_values("delay_probability", ascending=False).head(18)
    importance = pd.Series(delay_model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False).head(12)
    bars = []
    max_importance = max(importance.max(), 0.01)
    for index, (feature, value) in enumerate(importance.items()):
        y = 94 + index * 34
        bars.append(f'<text class="label" x="44" y="{y + 15}">{_escape(feature)}</text>')
        bars.append(f'<rect x="340" y="{y}" width="{470 * value / max_importance:.1f}" height="20" rx="4" fill="#2f6f73"/>')
        bars.append(f'<text class="small" x="850" y="{y + 15}">{value:.3f}</text>')
    _write_svg(figures_dir / "feature_importance.svg", "Delay Model Feature Importance", "".join(bars), height=550)

    cells = []
    cell_width = 130
    for row_index, row in enumerate(latest.itertuples()):
        y = 100 + row_index * 24
        cells.append(f'<text class="small" x="44" y="{y + 16}">{row.project_id}</text>')
        for col_index, value in enumerate([row.delay_probability, row.escalation_probability, row.pmo_rule_score / 100]):
            color = "#b34d42" if value > 0.7 else "#d7893b" if value > 0.48 else "#4d8069"
            x = 170 + col_index * cell_width
            cells.append(f'<rect x="{x}" y="{y}" width="116" height="20" rx="3" fill="{color}" opacity="{0.35 + value * 0.65:.2f}"/>')
            cells.append(f'<text class="small" x="{x + 43}" y="{y + 15}" fill="#fff">{value:.2f}</text>')
    cells.append('<text class="label" x="170" y="86">Delay risk</text><text class="label" x="300" y="86">Escalation</text><text class="label" x="430" y="86">PMO score</text>')
    _write_svg(figures_dir / "portfolio_risk_heatmap.svg", "Portfolio Risk Heatmap", "".join(cells), width=650, height=570)

    cm = confusion_matrix(test["delay_next_milestone"], (test["delay_probability"] >= 0.5).astype(int))
    matrix = []
    for row_index in range(2):
        for col_index in range(2):
            x, y = 280 + col_index * 160, 150 + row_index * 120
            value = int(cm[row_index, col_index])
            matrix.append(f'<rect x="{x}" y="{y}" width="145" height="105" rx="8" fill="#4c6388" opacity="{0.25 + value / max(cm.max(), 1) * 0.7:.2f}"/>')
            matrix.append(f'<text class="title" x="{x + 58}" y="{y + 62}" fill="#fff">{value}</text>')
    matrix.append('<text class="label" x="300" y="130">Predicted: no delay</text><text class="label" x="452" y="130">Predicted: delay</text>')
    matrix.append('<text class="label" x="90" y="210">Actual: no delay</text><text class="label" x="90" y="330">Actual: delay</text>')
    _write_svg(figures_dir / "confusion_matrix.svg", "Delay Prediction Confusion Matrix", "".join(matrix), height=430)

    lead_time = (
        test[test["delay_probability"] >= 0.45]
        .groupby("project_id")["week"]
        .min()
        .to_frame("warning_week")
        .join(test[test["delay_next_milestone"] == 1].groupby("project_id")["week"].min().rename("event_week"))
        .dropna()
    )
    lead_time["lead_weeks"] = (lead_time["event_week"] - lead_time["warning_week"]).clip(lower=0)
    lead_counts = lead_time["lead_weeks"].clip(upper=8).astype(int).value_counts().reindex(range(9), fill_value=0)
    lead_bars = ['<line class="axis" x1="80" y1="460" x2="860" y2="460"/>']
    max_count = max(int(lead_counts.max()), 1)
    for week, value in lead_counts.items():
        x = 100 + week * 82
        height = 310 * value / max_count
        lead_bars.append(f'<rect x="{x}" y="{460-height:.1f}" width="54" height="{height:.1f}" rx="4" fill="#4c6388"/>')
        lead_bars.append(f'<text class="small" x="{x + 21}" y="488">{week}</text><text class="small" x="{x + 21}" y="{445-height:.1f}">{value}</text>')
    lead_bars.append('<text class="label" x="350" y="526">Weeks before first observed delay signal</text>')
    _write_svg(figures_dir / "early_warning_lead_time.svg", "Early-Warning Lead Time Distribution", "".join(lead_bars))

    selected = latest.iloc[0]["project_id"]
    timeline = test[test["project_id"] == selected]
    def points(column: str) -> str:
        max_week = max(timeline["week"].max(), 1)
        return " ".join(f"{80 + row.week / max_week * 800:.1f},{450 - getattr(row, column) * 330:.1f}" for row in timeline.itertuples())
    timeline_svg = (
        '<line class="axis" x1="80" y1="450" x2="880" y2="450"/><line class="axis" x1="80" y1="120" x2="80" y2="450"/>'
        '<line x1="80" y1="252" x2="880" y2="252" stroke="#a65b4b" stroke-dasharray="6 6"/>'
        f'<polyline points="{points("delay_probability")}" fill="none" stroke="#2f6f73" stroke-width="4"/>'
        f'<polyline points="{points("escalation_probability")}" fill="none" stroke="#b07c35" stroke-width="4"/>'
        '<text class="label" x="110" y="100">Delay probability</text><text class="label" x="310" y="100">Escalation probability</text>'
    )
    _write_svg(figures_dir / "project_risk_timeline.svg", f"Project Risk Timeline: {selected}", timeline_svg)


def train_models(data_dir: Path, artifacts_dir: Path, figures_dir: Path) -> dict:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    features_path = data_dir / "model_features.csv"
    frame = engineer_features(data_dir, features_path)
    train, test = _split_by_project(frame)
    x_train, x_test = train[FEATURE_COLUMNS], test[FEATURE_COLUMNS]

    logistic = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1200, class_weight="balanced"))])
    logistic.fit(x_train, train["delay_next_milestone"])

    delay_model = RandomForestClassifier(
        n_estimators=180, max_depth=12, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=1
    )
    escalation_model = RandomForestClassifier(
        n_estimators=160, max_depth=12, min_samples_leaf=4, class_weight="balanced", random_state=52, n_jobs=1
    )
    delay_days_model = RandomForestRegressor(
        n_estimators=160, max_depth=12, min_samples_leaf=3, random_state=62, n_jobs=1
    )
    delay_model.fit(x_train, train["delay_next_milestone"])
    escalation_model.fit(x_train, train["escalation_next_4w"])
    delay_days_model.fit(x_train, train["final_delay_days"])

    test["delay_probability"] = delay_model.predict_proba(x_test)[:, 1]
    test["escalation_probability"] = escalation_model.predict_proba(x_test)[:, 1]
    test["predicted_delay_days"] = delay_days_model.predict(x_test).round(1)
    test[["top_risk_driver", "suggested_action"]] = test.apply(
        lambda row: pd.Series(recommend_actions(row)), axis=1
    )
    test["risk_level_predicted"] = pd.cut(
        test["delay_probability"],
        bins=[-0.01, 0.34, 0.55, 0.74, 1.0],
        labels=["On Track", "Watch", "At Risk", "Critical"],
    ).astype(str)

    lead_time = (
        test[test["delay_probability"] >= 0.45]
        .groupby("project_id")["week"]
        .min()
        .to_frame("warning_week")
        .join(test[test["delay_next_milestone"] == 1].groupby("project_id")["week"].min().rename("event_week"))
        .dropna()
    )
    lead_time["lead_weeks"] = (lead_time["event_week"] - lead_time["warning_week"]).clip(lower=0)
    detection_rate = float((lead_time["lead_weeks"] >= 2).mean()) if len(lead_time) else 0.0

    metrics = {
        "delay_random_forest": _classification_metrics(test["delay_next_milestone"], test["delay_probability"]),
        "delay_logistic_regression": _classification_metrics(test["delay_next_milestone"], logistic.predict_proba(x_test)[:, 1]),
        "escalation_random_forest": _classification_metrics(test["escalation_next_4w"], test["escalation_probability"]),
        "delay_days_regression": {
            "mae_days": round(mean_absolute_error(test["final_delay_days"], test["predicted_delay_days"]), 2),
            "rmse_days": round(float(np.sqrt(mean_squared_error(test["final_delay_days"], test["predicted_delay_days"]))), 2),
        },
        "business_value": {
            "average_early_warning_lead_weeks": round(float(lead_time["lead_weeks"].mean()), 2) if len(lead_time) else 0.0,
            "share_detected_at_least_two_weeks_early": round(detection_rate, 3),
            "evaluated_test_projects": int(test["project_id"].nunique()),
        },
    }

    joblib.dump(delay_model, artifacts_dir / "delay_model.joblib")
    joblib.dump(escalation_model, artifacts_dir / "escalation_model.joblib")
    joblib.dump(delay_days_model, artifacts_dir / "delay_days_model.joblib")
    test.to_csv(artifacts_dir / "portfolio_predictions.csv", index=False)
    with (artifacts_dir / "metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)

    _make_figures(test, figures_dir, delay_model)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    metrics = train_models(args.data_dir, args.artifacts_dir, args.figures_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

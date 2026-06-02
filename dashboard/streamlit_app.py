"""Executive-facing PMO early-warning dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
RISK_ORDER = ["Critical", "At Risk", "Watch", "On Track"]
RISK_COLORS = {
    "Critical": "#b34d42",
    "At Risk": "#d7893b",
    "Watch": "#c7a84b",
    "On Track": "#3f7d67",
}


st.set_page_config(
    page_title="Predictive Project Risk Analytics",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
      h1, h2, h3 {letter-spacing: 0 !important;}
      [data-testid="stMetric"] {border: 1px solid #dde2e5; padding: .9rem; border-radius: 6px;}
      .pmo-note {border-left: 4px solid #2f6f73; background: #f4f8f7; padding: .9rem 1rem; margin: .5rem 0 1.2rem;}
      .risk-action {border: 1px solid #dde2e5; border-radius: 6px; padding: .9rem 1rem; margin-bottom: .65rem;}
      .muted {color: #647078; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, dict]:
    predictions = pd.read_csv(ARTIFACTS / "portfolio_predictions.csv")
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
    return predictions, metrics


def latest_snapshot(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.sort_values("week").groupby("project_id").tail(1).copy()


def render_header() -> None:
    st.title("Predictive Project Risk Analytics")
    st.caption("A PMO early-warning system for delay, escalation, and executive decision support")
    st.markdown(
        '<div class="pmo-note"><strong>Decision objective:</strong> identify delivery risk before milestone slippage becomes visible, explain the risk drivers, and recommend a practical PMO intervention.</div>',
        unsafe_allow_html=True,
    )


def render_overview(predictions: pd.DataFrame, metrics: dict) -> None:
    latest = latest_snapshot(predictions)
    critical = int((latest["risk_level_predicted"] == "Critical").sum())
    at_risk = int((latest["risk_level_predicted"] == "At Risk").sum())
    mean_delay = float(latest["delay_probability"].mean())
    lead = metrics["business_value"]["average_early_warning_lead_weeks"]

    columns = st.columns(4)
    columns[0].metric("Portfolio projects", len(latest))
    columns[1].metric("Critical projects", critical)
    columns[2].metric("At-risk projects", at_risk)
    columns[3].metric("Avg warning lead time", f"{lead:.1f} weeks")

    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Portfolio risk queue")
        table = latest.sort_values(["delay_probability", "escalation_probability"], ascending=False)[
            [
                "project_id",
                "project_type",
                "risk_level_predicted",
                "delay_probability",
                "escalation_probability",
                "predicted_delay_days",
                "top_risk_driver",
                "suggested_action",
            ]
        ].head(30)
        st.dataframe(
            table.style.format(
                {
                    "delay_probability": "{:.0%}",
                    "escalation_probability": "{:.0%}",
                    "predicted_delay_days": "{:.1f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with right:
        st.subheader("Risk level distribution")
        counts = latest["risk_level_predicted"].value_counts().reindex(RISK_ORDER, fill_value=0).reset_index()
        counts.columns = ["risk_level", "projects"]
        chart = px.bar(
            counts,
            x="risk_level",
            y="projects",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            category_orders={"risk_level": RISK_ORDER},
        )
        chart.update_layout(showlegend=False, height=360, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(chart, width="stretch")

    st.subheader("Portfolio risk map")
    bubble = px.scatter(
        latest,
        x="delay_probability",
        y="escalation_probability",
        size="predicted_delay_days",
        color="risk_level_predicted",
        color_discrete_map=RISK_COLORS,
        category_orders={"risk_level_predicted": RISK_ORDER},
        hover_name="project_id",
        hover_data=["project_type", "top_risk_driver", "suggested_action"],
        labels={
            "delay_probability": "Delay probability",
            "escalation_probability": "Escalation probability",
            "risk_level_predicted": "Risk level",
        },
    )
    bubble.add_vline(x=0.6, line_dash="dash", line_color="#a65b4b")
    bubble.add_hline(y=0.6, line_dash="dash", line_color="#a65b4b")
    bubble.update_layout(height=480, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(bubble, width="stretch")


def render_timeline(predictions: pd.DataFrame) -> None:
    latest = latest_snapshot(predictions)
    project_options = latest.sort_values("delay_probability", ascending=False)["project_id"].tolist()
    selected = st.selectbox("Select project", project_options)
    frame = predictions[predictions["project_id"] == selected].sort_values("week")
    current = frame.iloc[-1]

    columns = st.columns(4)
    columns[0].metric("Current risk level", current["risk_level_predicted"])
    columns[1].metric("Delay probability", f"{current['delay_probability']:.0%}")
    columns[2].metric("Escalation probability", f"{current['escalation_probability']:.0%}")
    columns[3].metric("Predicted delay", f"{current['predicted_delay_days']:.1f} days")

    st.subheader(f"Risk trajectory: {selected}")
    risk = go.Figure()
    risk.add_trace(go.Scatter(x=frame["week"], y=frame["delay_probability"], mode="lines+markers", name="Delay probability"))
    risk.add_trace(go.Scatter(x=frame["week"], y=frame["escalation_probability"], mode="lines+markers", name="Escalation probability"))
    risk.add_hline(y=0.6, line_dash="dash", line_color="#a65b4b", annotation_text="high-risk threshold")
    risk.update_layout(height=420, yaxis_range=[0, 1], xaxis_title="Project week", yaxis_title="Probability")
    st.plotly_chart(risk, width="stretch")

    st.subheader("Operational signals")
    signals = px.line(
        frame,
        x="week",
        y=["blocked_items", "critical_defect_count", "requirement_change_count", "decision_pending_count"],
        markers=True,
        labels={"value": "Count", "variable": "Weekly signal", "week": "Project week"},
    )
    signals.update_layout(height=400)
    st.plotly_chart(signals, width="stretch")


def render_drivers(predictions: pd.DataFrame) -> None:
    latest = latest_snapshot(predictions)
    driver_counts = latest["top_risk_driver"].value_counts().reset_index()
    driver_counts.columns = ["risk_driver", "projects"]

    st.subheader("Portfolio-level risk drivers")
    chart = px.bar(
        driver_counts.sort_values("projects"),
        x="projects",
        y="risk_driver",
        orientation="h",
        color="projects",
        color_continuous_scale=["#b9d7d4", "#2f6f73"],
    )
    chart.update_layout(height=430, coloraxis_showscale=False)
    st.plotly_chart(chart, width="stretch")

    st.subheader("Model explainability")
    st.markdown(
        """
        The production demo uses a random-forest classifier with transparent portfolio summaries.
        `figures/feature_importance.png` provides global model importance, while each project is
        assigned a concise operational risk driver and a PMO action. This design keeps the executive
        surface actionable without presenting raw model internals as a substitute for judgement.
        """
    )
    st.image(str(ROOT / "figures" / "feature_importance.svg"), width="stretch")


def render_actions(predictions: pd.DataFrame) -> None:
    latest = latest_snapshot(predictions).sort_values("delay_probability", ascending=False)
    critical = latest[latest["risk_level_predicted"].isin(["Critical", "At Risk"])].head(15)
    st.subheader("Recommended PMO interventions")
    st.caption("Prioritized actions for the most exposed projects in the current portfolio snapshot.")
    for row in critical.itertuples():
        st.markdown(
            f"""
            <div class="risk-action">
              <strong>{row.project_id} · {row.risk_level_predicted}</strong>
              <span class="muted"> · delay risk {row.delay_probability:.0%} · escalation risk {row.escalation_probability:.0%}</span><br>
              <strong>Primary driver:</strong> {row.top_risk_driver}<br>
              <strong>PMO action:</strong> {row.suggested_action}
            </div>
            """,
            unsafe_allow_html=True,
        )


render_header()
predictions, metrics = load_data()
page = st.sidebar.radio(
    "Dashboard view",
    ["Portfolio Overview", "Project Risk Timeline", "Risk Driver Explanation", "Recommended Actions"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Synthetic PMO portfolio · no confidential company data")

if page == "Portfolio Overview":
    render_overview(predictions, metrics)
elif page == "Project Risk Timeline":
    render_timeline(predictions)
elif page == "Risk Driver Explanation":
    render_drivers(predictions)
else:
    render_actions(predictions)

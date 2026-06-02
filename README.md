# Predictive Project Risk Analytics

## A PMO Early-Warning System for Delay, Escalation, and Executive Decision Support

Many PMO teams review project risk only after schedule slippage has already occurred. This portfolio case study builds a predictive risk analytics pipeline that uses weekly project signals, issue ageing, workload imbalance, requirement volatility, defect trends, and decision latency to forecast whether a project is likely to become delayed or escalated in the next milestone cycle.

The goal is not to replace PM judgement. The system helps PMO teams prioritize executive escalation, scope control, resource rebalancing, and quality intervention while there is still time to act.

![Portfolio risk heatmap](figures/portfolio_risk_heatmap.svg)

## Business Questions

1. Which projects are most likely to miss the next milestone?
2. Which projects may require executive escalation in the next four weeks?
3. How many delay days should the PMO expect if no intervention occurs?
4. Which operational risk driver explains the current warning?
5. What practical management action should be reviewed first?

## Portfolio Design

The repository generates a realistic synthetic PMO portfolio with:

| Dataset | Description |
| --- | --- |
| `projects.csv` | Project type, complexity, budget, team size, duration, strategic importance, and dependency profile. |
| `weekly_status.csv` | Progress, schedule variance, blockers, issue ageing, changes, utilization, defects, and pending decisions. |
| `issues.csv` | Blocker-level issue records with severity, ageing, owner group, and issue type. |
| `change_requests.csv` | Scope-change records with impact level and change type. |
| `defects.csv` | Defect-level quality records with severity and status. |
| `risk_labels.csv` | Delay, escalation, delay-day, and risk-level outcomes. |

No confidential company data is used. The [TAWOS dataset](https://github.com/SOLAR-group/TAWOS) is referenced only as an external benchmark for issue-ageing and agile issue-feature design.

## PMO Feature Engineering

| Feature | PMO interpretation |
| --- | --- |
| `schedule_slip_rate` | Speed of delivery deterioration across recent weekly reviews. |
| `backlog_growth_rate` | Whether workload is accumulating faster than execution capacity. |
| `blocker_age_p90` | Long-tail blocker ageing, highlighting persistent unresolved issues. |
| `scope_volatility_index` | Requirement instability across the recent delivery window. |
| `resource_overload_flag` | Whether utilization exceeds a sustainable threshold. |
| `defect_burst_score` | Acceleration in critical quality problems near a milestone. |
| `decision_latency` | Delay created by pending management decisions. |
| `dependency_pressure` | Cross-team, vendor, and blocker coordination exposure. |
| `recovery_momentum` | Whether the project is resolving issues and defects over time. |

## Methodology

The pipeline includes:

1. Synthetic PMO data generation.
2. Rolling feature engineering for weekly early-warning signals.
3. Rule-based PMO risk score as a transparent operational baseline.
4. Logistic regression as an interpretable statistical baseline.
5. Random forest classifiers for delay and escalation risk.
6. Random forest regression for expected delay days.
7. Risk-driver translation and recommended PMO actions.
8. Streamlit dashboard for executive portfolio review.

## Key Results

The current seeded demo evaluates 36 held-out projects:

| Task | Metric | Result |
| --- | --- | ---: |
| Delay prediction | ROC-AUC | **0.968** |
| Delay prediction | PR-AUC | **0.723** |
| Delay prediction | Recall | **0.787** |
| Escalation prediction | ROC-AUC | **0.994** |
| Delay-days forecast | MAE | **2.74 days** |
| Business value | Average early-warning lead time | **4.17 weeks** |

These metrics describe the synthetic demonstration dataset. Production use would require organization-specific calibration, monitoring, and governance review.

![Feature importance](figures/feature_importance.svg)

## Dashboard

Run the interactive UI:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
streamlit run dashboard/streamlit_app.py
```

The Streamlit interface contains four views:

- **Portfolio Overview:** risk queue, executive metrics, risk distribution, and portfolio bubble map.
- **Project Risk Timeline:** project-level probability trend and operational signals.
- **Risk Driver Explanation:** portfolio driver distribution and feature importance.
- **Recommended Actions:** concise intervention queue for PMO review.

![Streamlit dashboard overview](figures/dashboard_overview.png)

## Repository Structure

```text
├── dashboard/               # Streamlit executive UI
├── data/
│   ├── synthetic/           # Generated public PMO portfolio
│   └── external_reference/  # TAWOS reference note
├── docs/                    # Portfolio case study
├── figures/                 # Generated executive charts
├── notebooks/               # Interview walkthrough guide
├── reports/                 # Executive summary, model card, risk playbook
├── src/                     # Data, features, models, recommendations
├── tests/                   # Smoke tests
└── run_pipeline.py          # Reproducible end-to-end entry point
```

## Responsible Use

This system provides structured risk signals for management review. It should not be used to automate personnel decisions, vendor penalties, or performance evaluation. A real deployment should include calibration checks, drift monitoring, governance approval, and PMO feedback loops.

## External Reference

TAWOS is described in:

> Vali Tawosi, Afnan Al-Subaihin, Rebecca Moussa, and Federica Sarro. "A Versatile Dataset of Agile Open Source Software Projects." MSR 2022. DOI: [10.1145/3524842.3528029](https://doi.org/10.1145/3524842.3528029)

# Model Card

## Intended Use

This repository demonstrates a PMO early-warning system for portfolio triage, milestone-risk review, and executive decision support. It is a public portfolio case study, not a production risk engine.

## Data

The model uses generated PMO records for 180 synthetic projects. Inputs include weekly schedule variance, backlog, blockers, issue ageing, requirement changes, utilization, defects, dependencies, and pending decisions.

## Models

- Rule-based PMO score for a transparent operational baseline.
- Logistic regression for an interpretable statistical baseline.
- Random forest classifiers for delay and escalation risk.
- Random forest regressor for expected delay days.

## Evaluation

Classification is evaluated with precision, recall, F1, PR-AUC, and ROC-AUC. Regression is evaluated with MAE and RMSE. The business layer also reports early-warning lead time.

## Limitations

- Synthetic data approximates realistic PMO patterns but does not replace organization-specific calibration.
- Risk probabilities should guide review prioritization, not automate personnel or vendor decisions.
- Before production use, teams should review label definitions, drift, bias, calibration, and governance controls.

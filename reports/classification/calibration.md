# Probability calibration check

Member 2's Streamlit tool compares each customer's predicted churn probability directly
against their personal break-even probability (`contact_cost / (success_rate * CLV)`).
That comparison is valid only when predicted probabilities reflect observed churn frequencies.

## Method

- **Decision split:** `validation` (n = 1,600, 331 churners, 20.69% observed churn).
- **Post-hoc calibrators** are fitted strictly on `train` (5-fold stratified CV, seed `202502`)
  so `validation` remains untouched for both calibration evaluation and threshold selection.
- **Pre-specified rule:** adopt a post-hoc calibrator only if its 95% paired bootstrap CI
  (2,000 resamples on validation) is strictly `< 0` on both Brier score and log-loss.
- **Held-out `test`** (n = 2,000, 383 churners, 19.15% observed churn) is evaluated once
  after the calibration decision is locked.

## Validation comparison

| variant | mean pred | Brier | BSS | log-loss | quantile ECE | uniform ECE | cal. slope | cal. intercept | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw XGBoost (final, none) | 0.1977 | 0.10564 | 0.356 | 0.34436 | 0.0147 | 0.0240 | 0.928 | +0.011 | 0.8603 | 0.6955 |
| Raw XGBoost + OOF Platt | 0.2004 | 0.10545 | 0.357 | 0.34358 | 0.0137 | 0.0188 | 0.993 | +0.054 | 0.8603 | 0.6955 |
| 5-fold CV Sigmoid | 0.1999 | 0.10569 | 0.356 | 0.34319 | 0.0209 | 0.0169 | 1.015 | +0.083 | 0.8621 | 0.6946 |
| 5-fold CV Isotonic | 0.1998 | 0.10591 | 0.355 | 0.34277 | 0.0178 | 0.0182 | 0.966 | +0.030 | 0.8631 | 0.6944 |
| XGBoost + SMOTENC | 0.2358 | 0.10683 | 0.349 | 0.34516 | 0.0296 | 0.0315 | 0.963 | -0.298 | 0.8642 | 0.6963 |
| XGBoost + class weights | 0.3535 | 0.13331 | 0.188 | 0.42025 | 0.1466 | 0.1466 | 1.125 | -1.088 | 0.8638 | 0.6890 |

Paired bootstrap differences vs Raw XGBoost on validation (2,000 resamples; negative = better, `*` = 95% CI excludes 0):

| variant | Δ Brier | Δ log-loss |
| --- | --- | --- |
| Raw XGBoost + OOF Platt | -0.00019 [-0.00052, +0.00012] | -0.00078 [-0.00232, +0.00066] |
| 5-fold CV Sigmoid | +0.00005 [-0.00087, +0.00099] | -0.00117 [-0.00433, +0.00198] |
| 5-fold CV Isotonic | +0.00026 [-0.00091, +0.00143] | -0.00159 [-0.00537, +0.00225] |
| XGBoost + SMOTENC | +0.00118 [-0.00199, +0.00413] | +0.00080 [-0.00823, +0.00892] |
| XGBoost + class weights | +0.02767 [+0.01972, +0.03471]* | +0.07589 [+0.05472, +0.09582]* |

## Decision

**raw_xgb (keep uncalibrated)** — Raw XGBoost (logloss objective, no class reweighting) is already well calibrated on validation (Brier 0.1056, quantile ECE 0.015, slope 0.93). None of the train-fitted post-hoc calibrators (OOF Platt, 5-fold CV sigmoid, 5-fold CV isotonic) produce a statistically significant improvement in Brier or log-loss (all 95% paired CIs include zero). By contrast, class-weighted XGBoost severely distorts probabilities (mean pred 35.3% vs 20.7% observed; ECE 0.147), reinforcing the choice of treatment='none' for break-even probability comparisons.

## Held-out test calibration (final Raw XGBoost model)

- Observed churn rate: **19.15%** vs mean predicted probability **20.20%** (bias `+1.05%`).
- Brier score: **0.0936** (Brier Skill Score **0.395**); log-loss: **0.3147**.
- Quantile ECE (10 bins): **0.0205** (uniform ECE: `0.0161`).
- Logistic calibration slope: **0.972**, intercept: **-0.138** (ideal: `1.000` / `0.000`).

Reliability table on held-out test (10 equal-frequency bins of 200 customers):

| bin | score range | n | mean pred | observed churn | 95% Wilson CI | diff (obs - pred) |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 1 | [0.000, 0.015] | 200 | 0.010 | 0.015 | [0.005, 0.043] | +0.005 |
| 2 | [0.015, 0.026] | 200 | 0.020 | 0.020 | [0.008, 0.050] | -0.000 |
| 3 | [0.026, 0.041] | 200 | 0.033 | 0.030 | [0.014, 0.064] | -0.003 |
| 4 | [0.041, 0.061] | 200 | 0.051 | 0.090 | [0.058, 0.138] | +0.039 |
| 5 | [0.061, 0.086] | 200 | 0.072 | 0.050 | [0.027, 0.090] | -0.022 |
| 6 | [0.086, 0.130] | 200 | 0.107 | 0.100 | [0.066, 0.149] | -0.007 |
| 7 | [0.130, 0.202] | 200 | 0.160 | 0.150 | [0.107, 0.206] | -0.010 |
| 8 | [0.202, 0.348] | 200 | 0.264 | 0.205 | [0.155, 0.266] | -0.059 |
| 9 | [0.348, 0.625] | 200 | 0.473 | 0.420 | [0.354, 0.489] | -0.053 |
| 10 | [0.625, 1.000] | 200 | 0.829 | 0.835 | [0.777, 0.880] | +0.006 |

Figure: `reports/classification/figures/calibration_reliability.png`.

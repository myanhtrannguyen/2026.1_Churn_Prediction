# Model & Data Drift Monitoring Report (Module 7)

## 1. Monitoring Setup & Triggers
- **Reference baseline:** `train` split (`n = 6,400`)
- **Evaluated batches:** `stable` (`n = 1,000`), `login_drift` (`n = 1,000`), and `synthetic_severe_drift_test` (independent stress-test batch).
- **Alert Trigger:** `PSI >= 0.1` or `KS p-value < 0.01`
- **Retraining Trigger:** `PSI >= 0.25` on any core predictor or score distribution.

## 2. Triggered Drift Alerts & Retraining Signals

| batch_id | feature | ref_mean | batch_mean | psi | ks_stat | ks_pvalue | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stable | logins_last_month | 11.8492 | 12.823 | 0.0212 | 0.0622 | 0.002391 | ALERT |
| login_drift | login_delta_3m | 1.0713 | -2.247 | 0.0938 | 0.1253 | 0.0 | ALERT |
| login_drift | logins_last_month | 11.8492 | 8.975 | 0.1506 | 0.1548 | 0.0 | ALERT |
| login_drift | logins_3m | 35.3847 | 33.105 | 0.0225 | 0.0558 | 0.008829 | ALERT |
| synthetic_severe_drift_test | age | 38.8989 | 49.438 | 1.4731 | 0.4633 | 0.0 | RETRAIN_TRIGGER |
| synthetic_severe_drift_test | logins_last_month | 11.8492 | 4.501 | 2.1647 | 0.5116 | 0.0 | RETRAIN_TRIGGER |
| synthetic_severe_drift_test | logins_3m | 35.3847 | 14.776 | 2.1489 | 0.5237 | 0.0 | RETRAIN_TRIGGER |
| synthetic_severe_drift_test | churn_probability | 0.2066 | 0.3255 | 0.2553 | 0.2065 | 0.0 | RETRAIN_TRIGGER |

## 3. Batch Performance Tracking (When Matching Outcomes Arrive)

| batch_id | n_labeled | churn_rate | flagged_rate | roc_auc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stable | 1000 | 0.181 | 0.283 | 0.8672 | 0.4664 | 0.7293 | 0.569 |
| login_drift | 1000 | 0.181 | 0.283 | 0.8672 | 0.4664 | 0.7293 | 0.569 |
| synthetic_severe_drift_test | 1000 | 0.181 | 0.503 | 0.8296 | 0.3022 | 0.8398 | 0.4444 |

## 4. Impact of Delayed Labels on Performance Monitoring
- **Immediate observability (Day 0):** Input drift (`logins_last_month`, `logins_3m`, `login_delta_3m`) and prediction score drift (`churn_probability`) are observable immediately when a new batch is scored.
- **Delayed outcome observability (30–90 days):** True churn labels arrive only after the observation window closes. During this blind spot, `precision`, `recall`, `F1`, and `ROC-AUC` cannot be computed for recent customers.
- **Operational implication:** If the bank waited for delayed labels before reacting, a sudden login drop (`login_drift` batch) or demographic shift (`synthetic_severe_drift_test`) would go undetected for months. Combining immediate input/score PSI alerts with periodic outcome evaluation closes this gap.
- **Note on current profile-only classifier:** Because `churn-xgb-profile-v1` uses profile features only, `login_drift` triggers input-feature alerts on login activity without shifting `churn_probability`; when behavioral features are included in future model versions, input drift will directly propagate to score drift.
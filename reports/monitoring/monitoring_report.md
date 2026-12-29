# Monitoring report

Produced by `src/monitoring/run_monitoring.py`. Charts: [monitoring_dashboard.ipynb](../../src/monitoring/monitoring_dashboard.ipynb).

## Result per batch

| Period | Batch | Data | Drift | Performance | Action |
|---|---|---|---|---|---|
| 2025-07-01 | july_baseline | Normal data, first period | OK | OK | None |
| 2025-08-01 | stable | Normal data, second period | OK | OK | None |
| 2025-08-01 | login_drift | Simulated scenario: 30% fewer July logins | ALERT | OK | Investigate the cause |
| 2025-08-01 | stress_test | Simulated scenario: much older customers, 60 to 65% fewer logins | RETRAIN | RETRAIN | Review the data, then retrain |

The two normal batches raise no alert. The login drop is found from the input data alone. The stress test is found by drift and by performance.

There are only two periods, and they contain different customers, so the difference between July and August is not a trend for the same people. The last two batches reuse the August customers with changed values, to test whether the triggers work.

## Triggers

| Trigger | Alert: investigate | Retrain |
|---|---|---|
| Input or score drift, compared with the training customers | PSI of 0.10 or more, and p-value below 0.01 | PSI of 0.25 or more, and p-value below 0.01 |
| ROC-AUC, once churn labels are known | below 0.835 | below 0.825 |
| F1 at the operating threshold, once churn labels are known | below 0.555 | below 0.538 |

- **Drift needs both conditions.** PSI (population stability index) shows how large a shift is; the p-value (Kolmogorov-Smirnov, or chi-square for categories) shows whether it could be chance. 20 columns are tested per batch, so a p-value rule alone would raise a false alert in roughly one normal batch out of five. An earlier version did this for the normal August batch.
- **Performance limits come from the validation customers.** 2,000 random batches of 1,000 customers were drawn. The alert limit is the lowest 5% of these batches and the retraining limit is the lowest 1%.

| metric | validation | alert_below | retrain_below |
|---|---|---|---|
| roc_auc | 0.860 | 0.835 | 0.825 |
| f1 | 0.599 | 0.555 | 0.538 |

## Drift found

| as_of_date | batch_id | feature | used_by | psi | p_value | status |
|---|---|---|---|---|---|---|
| 2025-08-01 | login_drift | logins_last_month | monitoring only | 0.151 | < 0.001 | ALERT |
| 2025-08-01 | stress_test | age | churn model | 1.473 | < 0.001 | RETRAIN |
| 2025-08-01 | stress_test | logins_last_month | monitoring only | 2.165 | < 0.001 | RETRAIN |
| 2025-08-01 | stress_test | logins_3m | segmentation | 2.149 | < 0.001 | RETRAIN |
| 2025-08-01 | stress_test | churn_probability | model output | 0.255 | < 0.001 | RETRAIN |

`logins_last_month` is not an input of the churn model or of the segmentation. The login drop is therefore a signal for the business, and churn scores do not change.

## Performance by batch

| as_of_date | batch_id | n_labeled | churn_rate | flagged_rate | roc_auc | precision | recall | f1 | status |
|---|---|---|---|---|---|---|---|---|---|
| 2025-07-01 | july_baseline | 1000 | 20.2% | 32.1% | 0.872 | 49.8% | 79.2% | 0.612 | OK |
| 2025-08-01 | stable | 1000 | 18.1% | 28.3% | 0.867 | 46.6% | 72.9% | 0.569 | OK |
| 2025-08-01 | login_drift | 1000 | 18.1% | 28.3% | 0.867 | 46.6% | 72.9% | 0.569 | OK |
| 2025-08-01 | stress_test | 1000 | 18.1% | 50.3% | 0.830 | 30.2% | 84.0% | 0.444 | RETRAIN |

`login_drift` has the same performance as `stable` because the customers are the same and the model uses only profile columns.

## Late labels

- **On the day of scoring** only input drift and score drift can be checked.
- **Churn labels arrive later**, after the period in which a customer may leave. Until then precision, recall, F1 and ROC-AUC are unknown. With a quarterly churn definition this delay is about three months.
- **This is why both kinds of trigger are needed.** Drift gives an early warning but does not prove that the model is worse. Performance proves it but comes late.

## Running it every month

Add the new batch to `data/generate/monitoring_batches.csv` with its own `batch_id` and `as_of_date`, then run the script. `batch_performance.csv` keeps the history: a new batch is added and a batch that was already there is replaced. When labels arrive, run it again to fill in the performance.

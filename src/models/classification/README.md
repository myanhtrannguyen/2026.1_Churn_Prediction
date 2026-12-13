# Churn classification (Member 3)

Run from the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r src/models/classification/requirements.txt
.venv/bin/python src/models/classification/make_splits.py      # -> data/splits/splits.csv
.venv/bin/python src/models/classification/baseline_logreg.py  # -> reports/classification/
```

## Split (`data/splits/splits.csv`)

| split | customers | churners | churn rate | source |
| --- | ---: | ---: | ---: | --- |
| train | 6,400 | 1,323 | 20.67% | 80% of non-holdout IDs, stratified, `split_seed=202502` |
| validation | 1,600 | 331 | 20.69% | 20% of non-holdout IDs, stratified |
| test | 2,000 | 383 | 19.15% | generator holdout (`run_metadata.json` → `holdout_customer_ids`) |

All 1,000 monitoring-batch customers are in `test` (`in_monitoring_batch = 1`), so they never
influence training or threshold selection. Same procedure as `verify_generated_data.ipynb`.

## Inputs

- Predictors: the frozen `model_input_columns` from `run_metadata.json` (23 columns).
  `customer_id`, `churn`, `as_of_date` and `batch_id` are excluded.
- `profile_only`: the 10 Kaggle profile fields. `profile_plus_behavior`: all 23.
- Labels: Kaggle `churn`, joined by `customer_id`.
- Preprocessing (fitted on train only): median imputation + standard scaling for numeric
  columns, one-hot encoding for `country` and `gender`.

## Baseline result (Logistic Regression, no imbalance treatment)

Threshold = max F1 on validation (placeholder until the retention cost model is agreed).

| feature set | test ROC-AUC | test PR-AUC | precision | recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| profile_only | 0.765 | 0.479 | 0.354 | 0.661 | 0.461 |
| profile_plus_behavior | 0.764 | 0.479 | 0.350 | 0.679 | 0.462 |

The simulated behavior adds no signal. This is expected: the generator never uses the churn label,
and only `active_member` influences simulated activity.

## Limitation

The Kaggle label's observation date and horizon are unconfirmed, so "churn in the next quarter"
is a project objective, not a property of the data.

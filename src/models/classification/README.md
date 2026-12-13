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
  columns, one-hot encoding for `country`, `gender` and `products_number`. `products_number` is
  one-hot because its churn pattern is non-monotonic (lowest at 2 products, highest at 3-4).

## Baseline results (Logistic Regression, held-out test set)

Threshold = max F1 on validation (placeholder until the retention cost model is agreed).
Full validation + test table: `reports/classification/baseline_logreg_metrics.md`.

| products_number | class weight | feature set | ROC-AUC | PR-AUC | precision | recall | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| numeric | none | profile_only | 0.765 | 0.479 | 0.354 | 0.661 | 0.461 |
| one-hot | none | profile_only | 0.842 | 0.614 | 0.485 | 0.689 | 0.570 |
| one-hot | balanced | profile_only | 0.844 | 0.608 | 0.476 | 0.700 | 0.567 |
| numeric | none | profile_plus_behavior | 0.764 | 0.479 | 0.350 | 0.679 | 0.462 |
| one-hot | none | profile_plus_behavior | 0.842 | 0.613 | 0.443 | 0.742 | 0.555 |
| one-hot | balanced | profile_plus_behavior | 0.842 | 0.608 | 0.436 | 0.778 | 0.559 |

- One-hot `products_number` raises test ROC-AUC from 0.765 to 0.842 and PR-AUC from 0.48 to 0.61.
- `class_weight="balanced"` leaves ranking almost unchanged; it mainly shifts probabilities upward
  (selected threshold ~0.50-0.57 instead of ~0.22-0.26). Because the threshold is tuned on
  validation, the operating points end up similar.
- The simulated behavior still adds no signal. This is expected: the generator never uses the
  churn label, and only `active_member` influences simulated activity.

## Limitation

The Kaggle label's observation date and horizon are unconfirmed, so "churn in the next quarter"
is a project objective, not a property of the data.

# Churn classification (Member 3)

Run from the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r src/models/classification/requirements.txt
.venv/bin/python src/models/classification/make_splits.py      # -> data/splits/splits.csv
.venv/bin/python src/models/classification/baseline_logreg.py  # -> reports/classification/baseline_logreg_*
.venv/bin/python src/models/classification/compare_models.py   # -> reports/classification/model_comparison.* (~4 min)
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

## Model comparison (`compare_models.py`)

3 models (Logistic Regression, Random Forest, XGBoost) x 3 imbalance treatments
(none, class weights, training-fold SMOTENC) x 2 feature sets = 18 configurations, all on the same split.

- Hyperparameters: `RandomizedSearchCV`, 25 candidates, 5-fold stratified CV on `train`,
  scoring = average precision (PR-AUC).
- Class weights: `class_weight="balanced"` (LR, RF); `scale_pos_weight = neg/pos` (XGBoost).
- SMOTE: `SMOTENC` inside an imblearn `Pipeline`, so it only resamples the training part of
  each CV fold and is skipped at predict time. Country, gender, product count and the 0/1 flags
  are treated as categorical, so synthetic customers never get values like "0.4 Germany".
  Pipeline: impute + ordinal-encode -> SMOTENC -> scale + one-hot -> model.
- Threshold: max F1 on `validation`. `test` is never used for any choice.

Held-out test results (full table with CV and validation scores: `reports/classification/model_comparison.md`):

| model | treatment | feature set | val PR-AUC | test ROC-AUC | test PR-AUC | precision | recall | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | none | profile_only | 0.598 | 0.842 | 0.617 | 0.485 | 0.689 | 0.570 |
| Logistic Regression | class weight | profile_only | 0.591 | 0.844 | 0.612 | 0.476 | 0.700 | 0.567 |
| Logistic Regression | SMOTE | profile_only | 0.591 | 0.840 | 0.602 | 0.489 | 0.684 | 0.570 |
| Random Forest | none | profile_only | 0.677 | 0.872 | 0.704 | 0.586 | 0.687 | 0.632 |
| Random Forest | class weight | profile_only | 0.674 | 0.867 | 0.689 | 0.569 | 0.697 | 0.627 |
| Random Forest | SMOTE | profile_only | 0.650 | 0.860 | 0.649 | 0.523 | 0.700 | 0.599 |
| XGBoost | none | profile_only | 0.696 | 0.870 | 0.717 | 0.653 | 0.645 | 0.649 |
| XGBoost | class weight | profile_only | 0.689 | 0.871 | 0.716 | 0.553 | 0.713 | 0.623 |
| XGBoost | SMOTE | profile_only | 0.696 | 0.872 | 0.715 | 0.556 | 0.700 | 0.620 |
| XGBoost | none | profile_plus_behavior | 0.696 | 0.872 | 0.718 | 0.593 | 0.697 | 0.641 |

Findings:

- Tree models beat Logistic Regression by about 0.03 ROC-AUC and 0.10 PR-AUC. They capture
  interactions (age x activity, products x country) that a linear model misses.
- XGBoost with no treatment, with SMOTE, and with behavior features tie on validation PR-AUC
  (0.6955-0.6963). With 331 validation churners, differences this small are noise.
- Imbalance treatment does not improve ranking for any model. SMOTE hurts Random Forest
  (PR-AUC 0.704 -> 0.649). Class weights and SMOTE mainly move the probabilities and therefore
  the threshold; once the threshold is tuned on validation, precision/recall end up similar.
- Simulated behavior again adds no signal (all 9 model/treatment pairs within noise).

## Limitation

The Kaggle label's observation date and horizon are unconfirmed, so "churn in the next quarter"
is a project objective, not a property of the data.

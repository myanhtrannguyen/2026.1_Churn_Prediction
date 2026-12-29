# Churn classification (Member 3)

Run from the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r src/models/classification/requirements.txt
.venv/bin/python src/models/classification/make_splits.py         # -> data/splits/splits.csv
.venv/bin/python src/models/classification/baseline_logreg.py     # -> reports/classification/baseline_logreg_*
.venv/bin/python src/models/classification/compare_models.py      # -> reports/classification/model_comparison.* (~4 min)
.venv/bin/python src/models/classification/train_final.py         # -> models/classification/churn_model.* (base business threshold)
.venv/bin/python src/models/classification/calibration.py         # -> reports/classification/calibration.* + reliability figure
.venv/bin/python src/models/classification/threshold_analysis.py  # -> reports/classification/threshold_analysis.* + economics figure
.venv/bin/python src/models/classification/explain_model.py       # -> reports/classification/model_explanation.* + 3 SHAP figures
.venv/bin/python src/models/classification/bootstrap_ci.py        # -> reports/classification/bootstrap_ci.* (~30 s)
.venv/bin/python src/models/classification/feature_selection.py   # -> reports/classification/feature_selection.* (~20 s)
```

`train_final.py` defaults to Member 2's base-case per-customer retention economics
(`src/analytics/config.py`, `src/analytics/kpi.py`). Optional overrides:

```bash
# Different Member 2 scenario or call-centre capacity cap:
.venv/bin/python src/models/classification/train_final.py --econ-case base --max-contact-share 0.20

# Statistical max-F1 placeholder (reproduces model_comparison.json threshold 0.3662):
.venv/bin/python src/models/classification/train_final.py --threshold-rule max-f1

# Custom flat CLV / contact cost / success rate:
.venv/bin/python src/models/classification/train_final.py --clv 1500 --contact-cost 50 --success-rate 0.3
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

## Feature selection (`feature_selection.py`)

Permutation importance on all 23 input columns, using **training data only**:

- 5-fold x 2-repeat stratified CV on `train` (10 fits). XGBoost uses the hyperparameters tuned for
  the full feature set.
- Importance = drop in held-out-fold PR-AUC when one original column is shuffled (10 shuffles).
  Shuffling the raw column keeps one-hot groups such as `country` together.
- Rule, fixed in advance: keep a feature if its importance is > 0 in at least 8 of 10 folds.
- Validation and test are not used for selection.

| feature | source | mean Δ PR-AUC | folds > 0 | selected |
| --- | --- | ---: | ---: | --- |
| age | profile | 0.246 | 10/10 | yes |
| products_number | profile | 0.235 | 10/10 | yes |
| active_member | profile | 0.087 | 10/10 | yes |
| country | profile | 0.043 | 10/10 | yes |
| balance | profile | 0.032 | 10/10 | yes |
| gender | profile | 0.008 | 10/10 | yes |
| credit_score | profile | 0.002 | 9/10 | yes |
| txn_delta_3m | simulated | 0.001 | 8/10 | yes |
| complaints_3m | simulated | 0.001 | 8/10 | yes |
| login_delta_3m | simulated | 0.001 | 8/10 | yes |
| tenure | profile | 0.001 | 9/10 | yes |
| estimated_salary, credit_card | profile | ~0 | 5-6/10 | no |
| other 10 behavior features | simulated | <= 0.001 | 0-7/10 | no |

Full table: `reports/classification/feature_selection.md`.

Result: 11 of 23 features selected. Retuned XGBoost on them, test set, paired against the final model:

| | ROC-AUC | PR-AUC | F1 |
| --- | --- | --- | --- |
| selected 11 features | 0.865 [0.842, 0.886] | 0.709 [0.667, 0.747] | 0.617 [0.577, 0.652] |
| Δ vs final (profile_only) | -0.005 [-0.012, +0.001] | -0.008 [-0.019, +0.002] | -0.033 [-0.056, -0.010] |

What this shows:

- Six profile features carry almost all the signal. Age and product count are each worth about
  0.24 PR-AUC; the next three (active member, country, balance) together add about 0.16.
- `estimated_salary` and `credit_card` carry no signal, which matches the raw EDA (|r| < 0.03).
- Three behavior features pass the 8/10 rule, but only barely. Their importance is about 1/200 of
  age's, and its standard deviation is larger than its mean, so they are most likely chance passes:
  with 13 uninformative behavior features, a few clearing an 80% rule is expected.
- The selected model is **not better** than the 10-feature profile model; ranking differences are
  within noise. The final model therefore stays `profile_only`. Feature selection confirms the
  choice: no simulated behavior feature adds measurable signal.

## Uncertainty: bootstrap 95% confidence intervals (`bootstrap_ci.py`)

2,000 resamples of the 2,000 test customers (383 churners), thresholds fixed at their validation
values. Differences are **paired**: each configuration is scored on the same resampled customers
as the final model. Full tables: `reports/classification/bootstrap_ci.md`.

Final model (XGBoost, none, profile_only) on test:

| ROC-AUC | PR-AUC | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| 0.870 [0.848, 0.890] | 0.717 [0.674, 0.756] | 0.653 [0.606, 0.699] | 0.645 [0.597, 0.691] | 0.649 [0.607, 0.686] |

Paired differences vs the final model (`*` = 95% CI excludes 0):

| comparison | Δ ROC-AUC | Δ PR-AUC | Δ F1 |
| --- | --- | --- | --- |
| Logistic Regression (none, profile) | -0.027 [-0.040, -0.015]* | -0.100 [-0.128, -0.071]* | -0.080 [-0.109, -0.051]* |
| Random Forest (none, profile) | +0.002 [-0.005, +0.010] | -0.013 [-0.028, +0.003] | -0.017 [-0.041, +0.006] |
| XGBoost + behavior features | +0.002 [-0.003, +0.008] | +0.001 [-0.009, +0.012] | -0.008 [-0.029, +0.013] |
| XGBoost + class weights | +0.001 [-0.003, +0.006] | -0.001 [-0.012, +0.009] | -0.027 [-0.050, -0.004]* |
| XGBoost + SMOTE | +0.003 [-0.003, +0.008] | -0.002 [-0.012, +0.007] | -0.029 [-0.052, -0.006]* |

What the intervals support:

- **Tree models beat Logistic Regression** on every metric; the intervals exclude 0.
- **XGBoost vs Random Forest is not resolved**: ROC-AUC and PR-AUC differences are within noise.
- **Simulated behavior features: no detectable effect** on ranking (Δ PR-AUC +0.001 [-0.009, +0.012]).
- **Class weights and SMOTE do not change ranking** (Δ ROC-AUC and Δ PR-AUC within noise). They
  move the operating point toward higher recall and lower precision, which costs about 0.03 F1.
  That is a threshold effect, not a better model.

## Probability calibration (`calibration.py`)

Member 2's Streamlit tool compares each customer's predicted churn probability directly against
their personal break-even probability (`contact_cost / (success_rate * CLV)`). We checked
calibration on `validation` (n = 1,600) against train-only 5-fold CV post-hoc calibrators
(OOF Platt scaling, 5-fold CV sigmoid, 5-fold CV isotonic) and imbalance-treated XGBoost variants.
Full tables: `reports/classification/calibration.md`; plot: `reports/classification/figures/calibration_reliability.png`.

| variant (validation, obs = 20.69%) | mean pred | Brier | log-loss | quantile ECE | cal. slope | Δ Brier vs raw (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Raw XGBoost (final, none) | 19.8% | 0.1056 | 0.3444 | 0.0147 | 0.928 | reference |
| Raw XGBoost + OOF Platt | 20.0% | 0.1055 | 0.3436 | 0.0137 | 0.993 | -0.00019 [-0.00052, +0.00012] |
| 5-fold CV Sigmoid | 20.0% | 0.1057 | 0.3432 | 0.0209 | 1.015 | +0.00005 [-0.00087, +0.00099] |
| 5-fold CV Isotonic | 20.0% | 0.1059 | 0.3428 | 0.0178 | 0.966 | +0.00026 [-0.00091, +0.00143] |
| XGBoost + SMOTENC | 23.6% | 0.1068 | 0.3452 | 0.0296 | 0.963 | +0.00118 [-0.00199, +0.00413] |
| XGBoost + class weights | 35.4% | 0.1333 | 0.4203 | 0.1466 | 1.125 | +0.02767 [+0.01972, +0.03471]* |

- **Decision (locked on validation):** keep **raw XGBoost probabilities uncalibrated**. None of
  the post-hoc calibrators significantly improve validation Brier or log-loss (all 95% paired CIs
  include zero). By contrast, class-weighted XGBoost inflates mean probability to 35.4% (ECE 0.147),
  confirming that `treatment="none"` is required for break-even comparisons.
- **Held-out test check (n = 2,000, obs = 19.15%):** mean pred 20.20%, Brier 0.0936 (BSS 0.395),
  log-loss 0.3147, quantile ECE 0.0205, calibration slope 0.972.

## Business threshold & sensitivity (`threshold_analysis.py`)

Uses Member 2's per-customer CLV and retention contact cost (`src/analytics/config.py`,
`src/analytics/kpi.py`) with the training churn rate (20.67%) in CLV so validation and test labels
never leak. Thresholds are selected on `validation` via `kpi.threshold_curve` (0.01 grid) and
`kpi.optimal_threshold`, then evaluated once on held-out `test`.
Full tables: `reports/classification/threshold_analysis.md`; plot: `reports/classification/figures/threshold_economics.png`.

| policy (held-out test, base assumptions) | threshold | flagged % | precision | recall | F1 | cost (EUR) | net value (EUR) | ROI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Contact nobody | 1.00 | 0.0% | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.00x |
| Contact everyone | 0.00 | 100.0% | 0.192 | 1.000 | 0.321 | 637,182 | -32,069 | -0.05x |
| Max-F1 placeholder (val) | 0.3662 | 18.9% | 0.653 | 0.645 | 0.649 | 141,686 | 249,221 | 1.76x |
| **Business global (val, base)** | **0.20** | **30.2%** | **0.483** | **0.762** | **0.592** | **227,047** | **226,984** | **1.00x** |
| Business global, 20% capacity cap (val) | 0.33 | 20.8% | 0.614 | 0.666 | 0.639 | 155,308 | 243,062 | 1.57x |
| Per-customer break-even (`p >= break_even_i`) | per-customer | 24.9% | 0.535 | 0.695 | 0.605 | 204,165 | 231,168 | 1.13x |

- **Flat validation plateau:** on validation, net value varies by <4% across `0.18–0.36`
  (EUR 219k–228k) while campaign spend drops 35% and ROI climbs from 1.29x to 1.91x. On held-out
  test—where observed churn is 1.54 pp lower (19.15% vs 20.69%) and customers in `[0.20, 0.35)`
  churn at 20.5% (just below the 23.3% median break-even)—the unconstrained `0.20` cut-off earns
  less net value than the 20% capacity-capped (`0.33`) or max-F1 (`0.366`) cut-offs.
- **Per-customer break-even filter:** skipping zero-balance low-CLV accounts in `[0.20, 0.42)`
  cuts spend by EUR 23k and lifts ROI to 1.13x, matching Member 2's Streamlit `worth_contacting` rule.
- **Sensitivity:** validation `t*` spans `0.15–0.36` across joint `high`/`low` scenarios and
  `0.08–0.41` across one-at-a-time shifts, driven mainly by `offer_success_rate` (`0.09–0.41`) and
  `offer_cost_share` (`0.08–0.36`). Both should be measured with a control-group A/B test before
  live deployment.

## Model explanation (`explain_model.py`)

Exact native XGBoost TreeSHAP (`pred_contribs=True` and `pred_interactions=True`) summed back to
the 10 original profile features (`max |sigmoid(sum(SHAP) + base) - predict_proba| = 5.96e-07`),
cross-checked with held-out test permutation importance (PR-AUC drop).
Full report: `reports/classification/model_explanation.md`; figures: `shap_summary.png`,
`shap_dependence.png`, and `shap_case_studies.png`.

- **Top global drivers (held-out test, n = 2,000):** `age` (`mean|SHAP| = 0.87`, Δ PR-AUC `+0.261`),
  `products_number` (`0.84`, `+0.283`), `active_member` (`0.42`, `+0.091`), `balance` (`0.28`, `+0.048`),
  `gender` (`0.27`, `+0.006`), and `country` (`0.26`, `+0.045`). `credit_score`, `estimated_salary`,
  `tenure`, and `credit_card` contribute negligible permutation PR-AUC.
- **Why XGBoost beats Logistic Regression by +0.10 PR-AUC:** strong non-monotonic effects
  (`age` peaks at 51–60 with 56% churn then drops to 25% at 61+; `products_number` is U-shaped with
  2 products safest at 7% and 3–4 at 84%–100%) plus three major pairwise interactions:
  `balance × products_number` (`0.369`), `balance × country` (`0.206`), and `age × active_member`
  (`0.202`, active membership sharply cushions churn among 50+ customers).
- **Local case studies:** `shap_case_studies.png` breaks down 3 real test customers—high risk
  (`15744873`, 78.7%), medium watchlist (`15695492`, 15.4%), and low risk (`15575748`, 2.8%)—so
  Member 2 can illustrate single-customer interpretability in the slides.

## Final model and scoring contract (for the API)

- Model: XGBoost, no imbalance treatment, `profile_only` features, hyperparameters from the
  comparison. Fitted on `train`; probabilities verified calibrated (kept raw); operating threshold
  `0.20` chosen on `validation` under Member 2's base retention economics.
- Files: `models/classification/churn_model.joblib` (sklearn Pipeline: preprocessing + XGBoost)
  and `churn_model_metadata.json` (threshold, risk bands, input schema, metrics, business metrics,
  calibration summary, library versions).
- Test: ROC-AUC 0.870, PR-AUC 0.717, Brier 0.0936; at business threshold `0.20`: precision 0.483,
  recall 0.762, F1 0.592, 30.2% flagged, net value EUR 226,984, ROI 1.00x.

```python
from scoring import ChurnScorer          # src/models/classification/scoring.py
scorer = ChurnScorer()
scorer.score({"customer_id": 15634602, "credit_score": 619, "country": "France", "gender": "Female",
              "age": 42, "tenure": 2, "balance": 0.0, "products_number": 1, "credit_card": 1,
              "active_member": 1, "estimated_salary": 101348.88})
# [{"customer_id": 15634602, "churn_probability": 0.341787, "predicted_churn": true,
#   "risk_band": "high", "threshold": 0.2, "model_version": "churn-xgb-profile-v1"}]
```

**Input:** a dict or list of dicts (or a DataFrame via `score_frame`) containing:

| column | type | valid values |
| --- | --- | --- |
| credit_score | int | 300-900 |
| country | str | France, Germany, Spain |
| gender | str | Female, Male |
| age | int | 18-120 |
| tenure | int | 0-60 |
| balance | float | >= 0 |
| products_number | int | 1-10 (1-4 seen in training; others map to "unseen") |
| credit_card, active_member | int | 0 or 1 |
| estimated_salary | float | >= 0 |

`customer_id` is optional and echoed back. Extra columns (behavior features, `as_of_date`,
`batch_id`, `churn`) are ignored. Missing columns or invalid values raise `ValueError` with
the offending fields; the API should return these as HTTP 422.

**Output, per customer:** `churn_probability` (0-1), `predicted_churn` (probability >= threshold),
`risk_band`, `threshold`, `model_version`.

| risk band | probability | test customers | test churn rate |
| --- | --- | ---: | ---: |
| low | < 0.10 (half threshold) | 1,071 | 4.4% |
| medium | 0.10 - 0.20 (watchlist) | 325 | 13.5% |
| high | >= 0.20 (business threshold, flagged for action) | 604 | 48.3% |

Runtime dependencies: `scikit-learn==1.10.0`, `xgboost==3.4.1`, `pandas`, `joblib`. Load the
joblib file with the same scikit-learn and xgboost versions (recorded in the metadata).

**Monitoring note:** the model uses profile fields only, so the login-drift batch gets exactly
the same scores as the stable batch (mean 0.195, 28.3% flagged at threshold 0.20 in both). Login
drift has to be detected on the input features; it will not show up in the score distribution.

## Limitation

The Kaggle label's observation date and horizon are unconfirmed, so "churn in the next quarter"
is a project objective, not a property of the data.

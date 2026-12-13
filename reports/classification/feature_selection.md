# Feature selection (permutation importance, train only)

Rule: keep if permutation importance (Δ PR-AUC) > 0 in >= 80% of 5x2 CV folds on train. Importance = mean drop in PR-AUC on the held-out fold when the column is shuffled (10 shuffles). Model: XGBoost with the hyperparameters tuned for the full feature set.

| feature | source | mean Δ PR-AUC | std | folds > 0 | selected |
|---|---|---:|---:|---:|---|
| age | profile | 0.2457 | 0.0173 | 100% | yes |
| products_number | profile | 0.2349 | 0.0208 | 100% | yes |
| active_member | profile | 0.0865 | 0.0064 | 100% | yes |
| country | profile | 0.0427 | 0.0071 | 100% | yes |
| balance | profile | 0.0318 | 0.0050 | 100% | yes |
| gender | profile | 0.0078 | 0.0019 | 100% | yes |
| credit_score | profile | 0.0020 | 0.0036 | 90% | yes |
| txn_delta_3m | simulated behavior | 0.0014 | 0.0020 | 80% | yes |
| complaints_3m | simulated behavior | 0.0011 | 0.0013 | 80% | yes |
| login_delta_3m | simulated behavior | 0.0010 | 0.0022 | 80% | yes |
| tenure | profile | 0.0009 | 0.0011 | 90% | yes |
| frequency_90d | simulated behavior | 0.0008 | 0.0033 | 70% | no |
| logins_3m | simulated behavior | 0.0000 | 0.0016 | 60% | no |
| has_txn_6m | simulated behavior | 0.0000 | 0.0000 | 0% | no |
| has_txn_90d | simulated behavior | 0.0000 | 0.0000 | 0% | no |
| estimated_salary | profile | -0.0000 | 0.0014 | 60% | no |
| logins_last_month | simulated behavior | -0.0000 | 0.0015 | 50% | no |
| credit_card | profile | -0.0001 | 0.0002 | 50% | no |
| atm_share_90d | simulated behavior | -0.0001 | 0.0011 | 40% | no |
| mobile_share_90d | simulated behavior | -0.0004 | 0.0013 | 50% | no |
| branch_share_90d | simulated behavior | -0.0004 | 0.0019 | 50% | no |
| recency_days | simulated behavior | -0.0006 | 0.0011 | 30% | no |
| monetary_90d_cents | simulated behavior | -0.0010 | 0.0015 | 30% | no |

Selected 11 of 23: `credit_score, country, gender, age, tenure, balance, products_number, active_member, txn_delta_3m, login_delta_3m, complaints_3m`

## Selected-feature XGBoost (retuned, threshold 0.2619 from validation)

| split | roc_auc | pr_auc | precision | recall | f1 |
|---|---|---|---|---|---|
| validation | 0.861 | 0.689 | 0.598 | 0.674 | 0.634 |
| test | 0.865 | 0.709 | 0.553 | 0.697 | 0.617 |
| test 95% CI | [0.842, 0.886] | [0.667, 0.747] | [0.506, 0.596] | [0.651, 0.742] | [0.577, 0.652] |

## Paired test difference (selected minus reference), 95% CI

| reference | Δ roc_auc | Δ pr_auc | Δ precision | Δ recall | Δ f1 |
|---|---|---|---|---|---|
| xgboost / none / profile_only | -0.005 [-0.012, +0.001] | -0.008 [-0.019, +0.002] | -0.101 [-0.130, -0.073] | +0.052 [+0.028, +0.079] | -0.033 [-0.056, -0.010] |
| xgboost / none / profile_plus_behavior | -0.008 [-0.013, -0.002] | -0.010 [-0.021, +0.002] | -0.041 [-0.065, -0.019] | +0.000 [-0.019, +0.021] | -0.024 [-0.043, -0.006] |

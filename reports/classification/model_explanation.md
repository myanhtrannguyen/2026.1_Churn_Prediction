# Model explanation — Final XGBoost churn classifier

Post-hoc global and local interpretation of the locked final model (`churn-xgb-profile-v1`)
on the held-out `test` split (n = 2,000, 383 churners).

## Method

- **Exact native TreeSHAP** (`xgboost` `pred_contribs=True` and `pred_interactions=True`),
  summed over one-hot indicator groups (`country`, `gender`, `products_number`) to obtain
  exact log-odds attributions for each of the 10 original profile features.
- **Additivity check:** `max |sigmoid(sum(SHAP) + base_logit) - predict_proba| = 5.96e-07`
  (base logit `-1.3500`, baseline probability `20.59%`).
- **Cross-check:** held-out test permutation importance (drop in PR-AUC across 20 shuffles per feature).

## Global feature importance

| feature | mean \|SHAP\| (log-odds) | SHAP std | test permutation Δ PR-AUC | business direction |
| --- | ---: | ---: | ---: | --- |
| Age (`age`) | 0.8691 | 0.9765 | +0.2606 ± 0.0136 | Non-monotonic hump: lowest at 18–30 (-1.20), peaks sharply at 51–60 (+1.76), eases at 61+ (+0.35) |
| Products count (`products_number`) | 0.8375 | 1.0369 | +0.2833 ± 0.0160 | U-shaped: 2 products safest (-1.17); 1 product moderate (+0.34); 3–4 products extreme risk (+3.22 to +4.49) |
| Active member (`active_member`) | 0.4155 | 0.4442 | +0.0913 ± 0.0090 | Inactive members +0.39 log-odds vs active -0.44; activity strongly cushions older customers |
| Balance (EUR) (`balance`) | 0.2812 | 0.3213 | +0.0483 ± 0.0066 | Strong interaction with product count and country (zero balance is lower risk overall, -0.21) |
| Gender (`gender`) | 0.2740 | 0.2809 | +0.0058 ± 0.0036 | Female +0.27 vs Male -0.27 log-odds (24.6% vs 14.4% test churn) |
| Country (`country`) | 0.2606 | 0.3273 | +0.0451 ± 0.0054 | Germany +0.47 (29.8% churn) vs France -0.22 (16.5%) and Spain -0.10 (14.3%) |
| Credit score (`credit_score`) | 0.1734 | 0.2460 | +0.0043 ± 0.0035 | Small effect; slightly higher risk at very low scores (< 450) |
| Estimated salary (`estimated_salary`) | 0.1336 | 0.1742 | +0.0002 ± 0.0037 | Minimal predictive signal (permutation Δ PR-AUC ≈ 0; mild residual splits) |
| Tenure (years) (`tenure`) | 0.0740 | 0.1028 | -0.0005 ± 0.0018 | Weak effect across 0–10 years |
| Has credit card (`credit_card`) | 0.0136 | 0.0188 | -0.0001 ± 0.0005 | Negligible effect (consistent with raw EDA and feature selection) |

Note on `estimated_salary`: it receives non-zero TreeSHAP (`0.13`) because boosted trees
occasionally split on continuous noise variables, yet its test permutation Δ PR-AUC is
essentially zero (`+0.0002`), matching our training-CV feature selection where it failed the
8/10-fold rule. Reporting both TreeSHAP and permutation importance prevents over-interpreting
noise features.

## Top pairwise interactions (why XGBoost outperforms Logistic Regression)

| feature pair | mean \|2 × TreeSHAP interaction\| (log-odds) | interpretation |
| --- | ---: | --- |
| Balance (EUR) × Products count | 0.3692 | Zero balance raises risk for 1-product holders but strongly lowers risk for 2-product holders |
| Balance (EUR) × Country | 0.2058 | German accounts almost all hold positive balances, unlike France/Spain (36% zero balance) |
| Age × Active member | 0.2020 | Active membership sharply reduces churn among customers aged 50+ |
| Country × Products count | 0.1351 | Product-count churn gap varies across Germany vs France/Spain |
| Age × Balance (EUR) | 0.0752 | High-balance middle-aged customers face elevated churn risk |
| Age × Estimated salary | 0.0724 | Secondary non-linear tree interaction |

## Key subgroup breakdown (held-out test, n = 2,000)

### By product count

| products_number | test n | observed churn | mean SHAP (log-odds) |
| --- | ---: | ---: | ---: |
| 1 | 987 | 25.6% | +0.337 |
| 2 | 944 | 7.4% | -1.172 |
| 3 | 58 | 84.5% | +3.217 |
| 4 | 11 | 100.0% | +4.488 |

### By age band

| age band | test n | observed churn | mean SHAP (log-odds) |
| --- | ---: | ---: | ---: |
| 18-30 | 406 | 6.2% | -1.198 |
| 31-40 | 879 | 10.7% | -0.648 |
| 41-50 | 467 | 32.8% | +0.636 |
| 51-60 | 159 | 56.0% | +1.760 |
| 61+ | 89 | 24.7% | +0.354 |

### By country & activity

| group | test n | observed churn | mean SHAP (log-odds) |
| --- | ---: | ---: | ---: |
| Country: France | 1,008 | 16.5% | -0.221 |
| Country: Germany | 483 | 29.8% | +0.474 |
| Country: Spain | 509 | 14.3% | -0.096 |
| Member: Inactive (0) | 971 | 25.2% | +0.387 |
| Member: Active (1) | 1,029 | 13.4% | -0.442 |

## Local customer case studies

Three real held-out test customers illustrating how staff can read an individual score:

| case | customer ID | predicted p | risk band | profile summary | top risk drivers (log-odds) |
| --- | ---: | ---: | --- | --- | --- |
| High-risk customer (flagged) | 15744873 | 78.7% | high | Age 48, Germany, Female, 1 prod, inactive, EUR 143,596 | Age +1.30, Country +0.68, Active member +0.44 |
| Medium-risk customer (watchlist) | 15695492 | 15.4% | medium | Age 29, France, Female, 1 prod, inactive, EUR 156,569 | Age -1.10, Estimated salary +0.41, Balance (EUR) -0.36 |
| Low-risk customer (loyal) | 15575748 | 2.8% | low | Age 36, France, Male, 2 prod, active, EUR 68,882 | Products count -1.03, Age -0.62, Gender -0.40 |

## Figures

- Global importance & top interactions: `reports/classification/figures/shap_summary.png`
- Dependence plots (age, products, balance, country × activity): `reports/classification/figures/shap_dependence.png`
- Local customer explanations: `reports/classification/figures/shap_case_studies.png`

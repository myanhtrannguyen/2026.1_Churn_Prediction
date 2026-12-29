# Data dictionary

5 tables, 73 documented columns. Exported from `data/raw/data_dictionary.json` and `data/generate/data_dictionary.json` by `src/data_preprocess/export_data_dictionary.py`; the same content is in `docs/data_dictionary.xlsx`.

All tables join on `customer_id`. Every simulated parameter and its reasoning is in [generate_plan.md](generate_data_plan/generate_plan.md).

| Table | File | Origin | One row is | Columns |
|---|---|---|---|---:|
| [bank_customer_churn](#bank_customer_churn) | `data/raw/Bank Customer Churn Prediction.csv` | Observed (Kaggle) | One bank customer | 12 |
| [transactions](#transactions) | `data/generate/transactions.csv` | Synthetic | One completed transaction, January to June 2025 | 6 |
| [customer_monthly_activity](#customer_monthly_activity) | `data/generate/customer_monthly_activity.csv` | Synthetic | One customer in one calendar month | 4 |
| [customer_features](#customer_features) | `data/generate/customer_features.csv` | Kaggle profile columns plus synthetic behaviour columns | One customer at the cutoff date 2025-07-01 | 25 |
| [monitoring_batches](#monitoring_batches) | `data/generate/monitoring_batches.csv` | Kaggle profile columns plus synthetic behaviour columns | One customer in one monitoring batch at 2025-08-01 | 26 |

## bank_customer_churn

| Column | Type | Unit | Valid values or range | Missing values | Generation logic, definition or assumption | Source |
|---|---|---|---|---|---|---|
| `customer_id` | integer | ID | Unique positive integer | Forbidden | Customer identifier used to join records. | Bank Customer Churn Prediction.csv |
| `credit_score` | integer | points | Integer credit score (observed: 350 to 850) | Forbidden | Recorded customer credit score. | Bank Customer Churn Prediction.csv |
| `country` | string | category | France, Germany, Spain | Forbidden | Country recorded in the customer profile. | Bank Customer Churn Prediction.csv |
| `gender` | string | category | Female, Male | Forbidden | Gender category recorded in the customer profile. | Bank Customer Churn Prediction.csv |
| `age` | integer | years | Nonnegative integer (observed: 18 to 92) | Forbidden | Age recorded in the customer profile. | Bank Customer Churn Prediction.csv |
| `tenure` | integer | years | Nonnegative integer (observed: 0 to 10) | Forbidden | Length of the customer's relationship with the bank in years. | Bank Customer Churn Prediction.csv |
| `balance` | decimal | Currency unspecified in the CSV | Decimal balance (observed: 0 to 250898.09) | Forbidden | Recorded account balance. Zero represents a zero balance. | Bank Customer Churn Prediction.csv |
| `products_number` | integer | products | Nonnegative integer (observed: 1 to 4) | Forbidden | Number of bank products held by the customer. | Bank Customer Churn Prediction.csv |
| `credit_card` | integer | flag | 0 = No credit card, 1 = Has a credit card | Forbidden | Indicates whether the customer holds a credit card. | Bank Customer Churn Prediction.csv |
| `active_member` | integer | flag | 0 = Inactive, 1 = Active | Forbidden | Membership activity status recorded in the customer profile. | Bank Customer Churn Prediction.csv |
| `estimated_salary` | decimal | Currency and pay period unspecified in the CSV | Decimal salary estimate (observed: 11.58 to 199992.48) | Forbidden | Estimated salary recorded in the customer profile. | Bank Customer Churn Prediction.csv |
| `churn` | integer | flag | 0 = Retained, 1 = Churned | Forbidden | Classification target. The observation date and prediction horizon are unspecified in the CSV. | Bank Customer Churn Prediction.csv |

## transactions

| Column | Type | Unit | Valid values or range | Missing values | Generation logic, definition or assumption | Source |
|---|---|---|---|---|---|---|
| `transaction_id` | integer | ID | Unique positive integer in transactions | Forbidden | Sequential transaction key. | docs/generate_data_plan/generate_plan.md |
| `customer_id` | integer | ID | Positive unique Kaggle ID | Forbidden | Customer key. | Bank Customer Churn Prediction.csv |
| `transaction_date` | date | day | [2025-01-01, 2025-07-01) | Forbidden | Uniformly sampled calendar day of the transaction month, serialized as ISO 8601. | docs/generate_data_plan/generate_plan.md |
| `amount_eur_cents` | integer | EUR cents | 100 to 500000 | Forbidden | Rounded log-normal draw by transaction type. Draws outside the bounds are resampled. | docs/generate_data_plan/generate_plan.md |
| `transaction_type` | string | category | bill_payment, transfer_out, cash_withdrawal | Forbidden | Categorical draw using the configured type probabilities. | docs/generate_data_plan/generate_plan.md |
| `channel` | string | category | mobile, branch, ATM | Forbidden | Draw from the channel rules for the transaction type and the customer's monthly login activity. | docs/generate_data_plan/generate_plan.md |

## customer_monthly_activity

| Column | Type | Unit | Valid values or range | Missing values | Generation logic, definition or assumption | Source |
|---|---|---|---|---|---|---|
| `customer_id` | integer | ID | Positive unique Kaggle ID | Forbidden | Customer key. | Bank Customer Churn Prediction.csv |
| `month_start` | date | month | First day of January through June 2025 | Forbidden | First calendar day of the activity month, serialized as ISO 8601. | docs/generate_data_plan/generate_plan.md |
| `app_login_count` | integer | logins | Nonnegative | Forbidden | Poisson draw using customer activity, app preference, and the number of days in the month. | docs/generate_data_plan/generate_plan.md |
| `complaint_count` | integer | complaints | Nonnegative | Forbidden | Poisson draw with a baseline rate and an increase during a simulated incident. | docs/generate_data_plan/generate_plan.md |

## customer_features

| Column | Type | Unit | Valid values or range | Missing values | Generation logic, definition or assumption | Source |
|---|---|---|---|---|---|---|
| `customer_id` | integer | ID | Positive unique Kaggle ID | Forbidden | Customer key. | Bank Customer Churn Prediction.csv |
| `as_of_date` | date | day | 2025-07-01, 2025-08-01 | Forbidden | Exclusive cutoff for the feature window. | docs/generate_data_plan/generate_plan.md |
| `credit_score` | integer | points | Kaggle source values | Forbidden | Customer credit score. | Bank Customer Churn Prediction.csv |
| `country` | string | category | Kaggle source values | Forbidden | Recorded country. | Bank Customer Churn Prediction.csv |
| `gender` | string | category | Kaggle source values | Forbidden | Recorded gender. | Bank Customer Churn Prediction.csv |
| `age` | integer | years | Kaggle source values | Forbidden | Customer age. | Bank Customer Churn Prediction.csv |
| `tenure` | integer | years | Kaggle source values | Forbidden | Customer tenure. | Bank Customer Churn Prediction.csv |
| `balance` | decimal | Kaggle source units | Kaggle source values | Forbidden | Balance snapshot. | Bank Customer Churn Prediction.csv |
| `products_number` | integer | products | Kaggle source values | Forbidden | Product count. | Bank Customer Churn Prediction.csv |
| `credit_card` | integer | flag | 0, 1 | Forbidden | Credit card ownership flag. | Bank Customer Churn Prediction.csv |
| `active_member` | integer | flag | 0, 1 | Forbidden | Active membership flag. | Bank Customer Churn Prediction.csv |
| `estimated_salary` | decimal | Kaggle source units | Kaggle source values | Forbidden | Estimated salary. | Bank Customer Churn Prediction.csv |
| `recency_days` | integer | days | 1 through the length of the six-month window | Blank when there are zero transactions within six months. | Cutoff date minus the latest transaction date within six months. | docs/generate_data_plan/generate_plan.md |
| `has_txn_6m` | integer | flag | 0, 1 | Forbidden | Whether the customer transacted in the six-month window. | docs/generate_data_plan/generate_plan.md |
| `frequency_90d` | integer | transactions | Nonnegative | Forbidden | Transaction count in the 90 days before the cutoff. | docs/generate_data_plan/generate_plan.md |
| `monetary_90d_cents` | integer | EUR cents | Nonnegative | Forbidden | Sum of transaction amounts in the 90 days before the cutoff. | docs/generate_data_plan/generate_plan.md |
| `has_txn_90d` | integer | flag | 0, 1 | Forbidden | Whether the customer transacted in the 90-day window. | docs/generate_data_plan/generate_plan.md |
| `mobile_share_90d` | float | proportion | 0 to 1 | Forbidden | Number of mobile transactions divided by frequency_90d. Zero when the denominator is zero. | docs/generate_data_plan/generate_plan.md |
| `branch_share_90d` | float | proportion | 0 to 1 | Forbidden | Number of branch transactions divided by frequency_90d. Zero when the denominator is zero. | docs/generate_data_plan/generate_plan.md |
| `atm_share_90d` | float | proportion | 0 to 1 | Forbidden | Number of ATM transactions divided by frequency_90d. Zero when the denominator is zero. | docs/generate_data_plan/generate_plan.md |
| `txn_delta_3m` | integer | transactions | Signed integer | Forbidden | Latest three calendar months' transaction count minus the preceding three months' count. | docs/generate_data_plan/generate_plan.md |
| `login_delta_3m` | integer | logins | Signed integer | Forbidden | Latest three calendar months' login count minus the preceding three months' count. | docs/generate_data_plan/generate_plan.md |
| `logins_last_month` | integer | logins | Nonnegative | Forbidden | Login count in the latest calendar month. | docs/generate_data_plan/generate_plan.md |
| `logins_3m` | integer | logins | Nonnegative | Forbidden | Total logins in the latest three calendar months. | docs/generate_data_plan/generate_plan.md |
| `complaints_3m` | integer | complaints | Nonnegative | Forbidden | Total complaints in the latest three calendar months. | docs/generate_data_plan/generate_plan.md |

## monitoring_batches

| Column | Type | Unit | Valid values or range | Missing values | Generation logic, definition or assumption | Source |
|---|---|---|---|---|---|---|
| `batch_id` | string | category | stable, login_drift | Forbidden | Monitoring scenario. Both batches contain the same holdout customers. | docs/generate_data_plan/generate_plan.md |
| `customer_id` | integer | ID | Positive unique Kaggle ID | Forbidden | Customer key. | Bank Customer Churn Prediction.csv |
| `as_of_date` | date | day | 2025-07-01, 2025-08-01 | Forbidden | Exclusive cutoff for the feature window. | docs/generate_data_plan/generate_plan.md |
| `credit_score` | integer | points | Kaggle source values | Forbidden | Customer credit score. | Bank Customer Churn Prediction.csv |
| `country` | string | category | Kaggle source values | Forbidden | Recorded country. | Bank Customer Churn Prediction.csv |
| `gender` | string | category | Kaggle source values | Forbidden | Recorded gender. | Bank Customer Churn Prediction.csv |
| `age` | integer | years | Kaggle source values | Forbidden | Customer age. | Bank Customer Churn Prediction.csv |
| `tenure` | integer | years | Kaggle source values | Forbidden | Customer tenure. | Bank Customer Churn Prediction.csv |
| `balance` | decimal | Kaggle source units | Kaggle source values | Forbidden | Balance snapshot. | Bank Customer Churn Prediction.csv |
| `products_number` | integer | products | Kaggle source values | Forbidden | Product count. | Bank Customer Churn Prediction.csv |
| `credit_card` | integer | flag | 0, 1 | Forbidden | Credit card ownership flag. | Bank Customer Churn Prediction.csv |
| `active_member` | integer | flag | 0, 1 | Forbidden | Active membership flag. | Bank Customer Churn Prediction.csv |
| `estimated_salary` | decimal | Kaggle source units | Kaggle source values | Forbidden | Estimated salary. | Bank Customer Churn Prediction.csv |
| `recency_days` | integer | days | 1 through the length of the six-month window | Blank when there are zero transactions within six months. | Cutoff date minus the latest transaction date within six months. | docs/generate_data_plan/generate_plan.md |
| `has_txn_6m` | integer | flag | 0, 1 | Forbidden | Whether the customer transacted in the six-month window. | docs/generate_data_plan/generate_plan.md |
| `frequency_90d` | integer | transactions | Nonnegative | Forbidden | Transaction count in the 90 days before the cutoff. | docs/generate_data_plan/generate_plan.md |
| `monetary_90d_cents` | integer | EUR cents | Nonnegative | Forbidden | Sum of transaction amounts in the 90 days before the cutoff. | docs/generate_data_plan/generate_plan.md |
| `has_txn_90d` | integer | flag | 0, 1 | Forbidden | Whether the customer transacted in the 90-day window. | docs/generate_data_plan/generate_plan.md |
| `mobile_share_90d` | float | proportion | 0 to 1 | Forbidden | Number of mobile transactions divided by frequency_90d. Zero when the denominator is zero. | docs/generate_data_plan/generate_plan.md |
| `branch_share_90d` | float | proportion | 0 to 1 | Forbidden | Number of branch transactions divided by frequency_90d. Zero when the denominator is zero. | docs/generate_data_plan/generate_plan.md |
| `atm_share_90d` | float | proportion | 0 to 1 | Forbidden | Number of ATM transactions divided by frequency_90d. Zero when the denominator is zero. | docs/generate_data_plan/generate_plan.md |
| `txn_delta_3m` | integer | transactions | Signed integer | Forbidden | Latest three calendar months' transaction count minus the preceding three months' count. | docs/generate_data_plan/generate_plan.md |
| `login_delta_3m` | integer | logins | Signed integer | Forbidden | Latest three calendar months' login count minus the preceding three months' count. | docs/generate_data_plan/generate_plan.md |
| `logins_last_month` | integer | logins | Nonnegative | Forbidden | Login count in the latest calendar month. | docs/generate_data_plan/generate_plan.md |
| `logins_3m` | integer | logins | Nonnegative | Forbidden | Total logins in the latest three calendar months. | docs/generate_data_plan/generate_plan.md |
| `complaints_3m` | integer | complaints | Nonnegative | Forbidden | Total complaints in the latest three calendar months. | docs/generate_data_plan/generate_plan.md |

## Simulation parameters

Values used for the delivered run (`data/generate/run_metadata.json`, generator version 1.0.0). They are scenario assumptions chosen by the team, not estimates from real customer data. No churn information is used by the generator. How they compare with the generated data and with published figures is in [synthetic_data_realism.md](synthetic_data_realism.md).

| Parameter | Value | What it controls | Used for |
|---|---|---|---|
| `gamma_shape` | 2.0 | Shape of the Gamma distribution of customers' base transaction rate | transactions |
| `gamma_scale` | 4.0 | Scale of that distribution; shape x scale = 8 transactions per 30 days | transactions |
| `active_multiplier` | 1.15 | Rate multiplier for active members | transactions, logins |
| `inactive_multiplier` | 0.85 | Rate multiplier for inactive members | transactions, logins |
| `trend_sd` | 0.08 | Standard deviation of each customer's monthly trend (log scale) | transactions, logins |
| `trend_limit` | 0.2 | Largest allowed monthly trend, up or down (log scale) | transactions, logins |
| `monthly_autocorrelation` | 0.5 | How much one month's deviation carries into the next (AR(1)) | transactions, logins |
| `innovation_sd` | 0.15 | Standard deviation of the new monthly noise | transactions, logins |
| `app_preference_alpha` | 2.0 | Alpha of the Beta distribution of app preference p | app_login_count, channel |
| `app_preference_beta` | 2.0 | Beta of that distribution | app_login_count, channel |
| `login_baseline` | 12.0 | Mean logins per 30 days for a customer at the reference rate, before the preference term | app_login_count |
| `login_reference_rate` | 8.0 | Transaction rate at which the login baseline applies | app_login_count |
| `login_rate_exponent` | 0.65 | How strongly logins follow the transaction rate | app_login_count |
| `login_preference_offset` | 0.5 | Constant added to the app preference p | app_login_count |
| `complaint_rate` | 0.025 | Mean complaints per customer-month (Poisson) | complaint_count |
| `incident_probability` | 0.02 | Chance of a service incident per customer-month | complaint_count |
| `incident_rate_increase` | 0.4 | Rise in the complaint rate during an incident | complaint_count |
| `transaction_types` | bill_payment, transfer_out, cash_withdrawal | Transaction types | transaction_type |
| `transaction_weights` | 0.45, 0.35, 0.2 | Probability of each type, in the order above | transaction_type |
| `median_amounts_eur` | 45.0, 100.0, 60.0 | Median amount in EUR for each type, in the order above | amount_eur_cents |
| `amount_log_sd` | 0.7 | Log-scale standard deviation of amounts (log-normal) | amount_eur_cents |
| `min_amount_cents` | 100 | Smallest allowed amount, in cents | amount_eur_cents |
| `max_amount_cents` | 500000 | Largest allowed amount, in cents | amount_eur_cents |
| `mobile_base_probability` | 0.45 | Mobile share of payments and transfers when p = 0 | channel |
| `mobile_preference_weight` | 0.45 | Extra mobile share as p goes from 0 to 1 | channel |
| `atm_probability` | 0.85 | ATM share of cash withdrawals | channel |
| `login_retention` | 0.7 | Share of July logins kept in the login-drift batch | monitoring_batches |
| `monitoring_size` | 1000 | Customers per monitoring batch | monitoring_batches |
| `holdout_fraction` | 0.2 | Share of customers held out for testing | data split |
| `seed` | 202501 | Random seed of the simulation | all generated tables |
| `split_seed` | 202502 | Random seed of the data split | data split |

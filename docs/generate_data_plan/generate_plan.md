# Data Generation Plan for the Bank Customer Churn Project

Extend 10,000 Kaggle customer records with six months of simulated transaction and activity history. The four outputs support EDA, churn prediction, customer segmentation, a customer lookup demo, and monitoring tests. The checks for each output are in [verify_plan.md](verify_plan.md).

## 1. Research Basis and Inputs

| Source | Application to the project | Implementation decision |
|---|---|---|
| López-Rojas & Axelsson (2014), *BankSim*, sections 4, 6, and 7, printed pages 146–150 | Describes entities, states, and simulation steps. Compares transaction counts, shares, and amount distributions by type between observed and generated data. The paper uses aggregate statistics from a Spanish bank. | Generate data at the customer level, sample by transaction type, and use the same statistical definitions for validation. Set parameters for the project's scope of services. [BankSim paper](https://www.msc-les.org/proceedings/emss/2014/EMSS2014_144.pdf) |
| Fader, Hardie & Lee (2005), *BG/NBD*, section 3, page 277, and section 7, pages 280–282 | Models transactions while customers remain active as a Poisson process. Transaction rates vary across customers according to a Gamma distribution. The empirical analysis evaluates predictions on a holdout period. | Use the Gamma–Poisson component and add a monthly trend. Model simulated activity independently of the BG/NBD dropout process. Use Kaggle classification labels. [BG/NBD paper](https://doi.org/10.1287/mksc.1040.0098) |
| Kaggle and the team's EDA | 10,000 customers with unique IDs, 2,037 positive churn labels, 5,151 active customers, and 3,617 customers with zero balances. The EDA examines profiles and labels at the customer level. | Preserve the original profiles. Use `active_member` to modestly adjust activity in the scenario. Retain churn rates by country, gender, and product count for EDA and subgroup evaluation. |

The values in Section 3 are **initial scenario parameters**. Record their definitions, units, sources, and the configuration used. When suitable observed statistics become available, calibrate the parameters on the portion of the reference data reserved for calibration. For example, ECB SPACE 2024 reports channel shares by **number of cash withdrawals**. Use these figures when the channel categories and denominator are comparable. These figures describe the reference market. The Kaggle dataset provides customer profiles only. [ECB SPACE 2024, Chart 35](https://www.ecb.europa.eu/stats/ecb_surveys/space/shared/pdf/ecb.space2024~19d46f0f17.en.pdf#page=57)

## 2. Conventions and Four Outputs

Set the simulation cutoff to `t0 = 2025-07-01`. The main window covers six calendar months, `[2025-01-01, 2025-07-01)`. Include the start date and exclude the end date so a transaction on a boundary belongs to exactly one window. The team selects the simulation date. The observation date for the Kaggle labels has yet to be confirmed.

| Output | Key and size | Fields and purpose |
|---|---|---|
| **1. `transactions`** | Unique `transaction_id`. Each row represents a completed transaction. The count model determines the number of rows. | `customer_id`, `transaction_date`, `amount_eur_cents`, `transaction_type`, `channel`. Used to calculate frequency, amounts, and channel shares. |
| **2. `customer_monthly_activity`** | `(customer_id, month_start)`. Exactly **60,000 rows**. | `app_login_count`, `complaint_count`. Include all six months for every customer, even when both counts are zero. |
| **3. `customer_features`** | `(customer_id, as_of_date)`. Exactly **10,000 rows** at `t0`. | Kaggle profiles, RFM, channel shares, transaction and login trends, and complaint counts. For classification, look up `churn` separately by ID during training and evaluation. |
| **4. `monitoring_batches`** | `(batch_id, customer_id, as_of_date)`. Two batches, with **1,000 customers per batch** proposed. | Two scenarios, `stable` and `login_drift`. Each row contains the agreed model input columns plus batch metadata for dashboard filtering. |

Generate histories for a single customer population. Use separate random seeds for behavioral profiles, transactions, app activity, and the drift intervention so each component can be varied independently. Record the seeds, generator version, dates, and parameters for each run. Use IDs only for joins, data splits, and lookups.

## 3. Generation by Data Domain

### Customer Activity Levels

- For each customer, draw a baseline rate from a Gamma distribution with **shape = 2, scale = 4**, yielding a mean of 8 transactions per 30 days before adjustment. Multiply the rate by **1.15** for active customers and **0.85** for inactive customers. The two distributions still overlap.
- Draw a customer-specific trend coefficient from a Normal distribution with mean 0 and a standard deviation of **0.08 on the log scale per month**. Limit it to **−0.20 to +0.20**. Add monthly AR(1) noise with coefficient **0.5** and innovation standard deviation **0.15**. Store the state to continue generation in the following month.
- Let `a_it` be the rate after applying these factors. Draw the transaction count for a month with `d` days from `Poisson(a_it × d / 30)`. This process allows for months with zero transactions and customers with above-average activity. Exclude the `churn` label, churn model risk scores, and subgroup churn rates from all generator inputs.

### App Activity and Complaints

- For each customer, draw an app preference `p_i` from `Beta(2, 2)`. Generate `app_login_count` from a Poisson distribution with mean `12 × (a_it / 8)^0.65 × (0.5 + p_i) × d / 30`. The shared activity rate links transactions and logins. Channel preference and Poisson noise add variation across customers.
- Generate `complaint_count` from a Poisson distribution with mean **0.025 per customer-month**. Add a simulated service incident with a **2% probability per customer-month**, increasing the rate by **0.40** when an incident occurs. Record the incident in the run configuration for traceability. All three values are scenario assumptions.
- Build the complete grid of 10,000 customers × 6 months before filling in the counts. Set `month_start` to the first day of the month. Both counts are nonnegative integers.

### Transactions and Amounts

| `transaction_type` | Initial probability | Valid channels | Initial median amount |
|---|---:|---|---:|
| `bill_payment` | 45% | `mobile`, `branch` | 45 EUR |
| `transfer_out` | 35% | `mobile`, `branch` | 100 EUR |
| `cash_withdrawal` | 20% | `ATM`, `branch` | 60 EUR |

- Draw each transaction date uniformly within its month. Allow multiple transactions on the same day and assign each transaction a unique ID.
- Generate the type first, then the channel. For bill payments and transfers, when the customer has at least one login that month, choose `mobile` with probability `0.45 + 0.45 × p_i` and `branch` with the remaining probability. Use `branch` for all such transactions in months with zero logins. For cash withdrawals, start with **85% ATM** and **15% branch**. These probabilities are choices for the three-channel scenario.
- Sample amounts from a log-normal distribution using the median for each type and an initial log-scale standard deviation of **0.7**. Round to the nearest cent. Use resampling to enforce positive amounts and the configurable scenario bounds of **1 to 5,000 EUR**. Report P90 and the resampling rate to detect distortion from the bounds.
- All three types represent simulated outflows. Store the positive transaction value in `amount_eur_cents`. The Kaggle `balance` field is a balance snapshot stored separately from the generated transaction amounts.

### Customer-Level Features

| Feature group | Formulas and conventions |
|---|---|
| **Recency** | `as_of_date − most recent transaction date` within the six-month window, measured in days. For customers with zero transactions, set `recency_days = null` and `has_txn_6m = 0`. Fit the model's imputation on the training set and apply it at inference. |
| **Frequency and Monetary Value** | `frequency_90d` counts transactions in `[as_of_date − 90 days, as_of_date)`. `monetary_90d_cents` sums amounts in cents over the same window. For customers with zero transactions in the window, both values are 0. |
| **Channel Shares** | Divide the transaction count for each channel by `frequency_90d`. When the denominator is 0, set all three shares to 0 and set `has_txn_90d = 0`. |
| **Trends** | `txn_delta_3m` and `login_delta_3m` are the totals for the latest three calendar months minus the totals for the preceding three calendar months. The difference remains defined when the earlier period has a count of 0. |
| **Engagement and Complaints** | `logins_last_month` counts logins in the latest calendar month. `logins_3m` and `complaints_3m` sum counts over the latest three months. Include months with zero activity. |

Use a left join starting from the 10,000 Kaggle profiles to retain customers with zero transactions. Split the data by customer before training. Use the same split and evaluation procedure when comparing the profile-only model with the model that also uses simulated behavior. Fit the clustering model on behavioral features, then examine churn rates by cluster.

### Monitoring Batches

1. Select a fixed group of 1,000 customers from the holdout set. Continue their behavioral states into July, set the cutoff to `t1 = 2025-08-01`, and use the February–July window to build the `stable` batch.
2. Use the same customers, cutoff, and February–June history for the `login_drift` batch. For each customer, draw July logins as `L_drift ~ Binomial(L_stable, 0.70)`. This produces a **30% expected reduction** in total logins.
3. When a customer's July login count falls from positive to zero, switch their `mobile` transactions that month to `branch` to comply with the channel rules. Keep transaction counts, dates, amounts, types, and complaint counts the same across the paired batches. Record how many transactions switched channels to explain related alerts.
4. Recompute features for both batches using the same aggregation function. Exclude metadata from model inputs and use the same fixed input columns and preprocessing. The dashboard uses the stable batch as the same-period control and the training set as the deployment reference. Use the two batches to test data drift alerts and changes in the model score distribution.

## 4. Implementation Sequence

1. Check the Kaggle profiles, finalize the configuration, and standardize the column mapping.
2. Run the generator on a fixed customer sample to check the logic, then run it for all 10,000 customers.
3. Create the transaction and monthly activity tables, calculate the feature table, and continue the simulation to create the two monitoring batches.
4. Complete the data dictionary for all generated and derived columns. Record each column's name, type, unit, valid range or values, missing-value handling, formula or parameters, and reference source.
5. Run the validation plan. Record the results of consistency, sensitivity, and agreement with observed data separately.

# Simulated Data Validation Plan for Bank Customer Churn

Validate the four outputs described in [generate_plan.md](generate_plan.md) by answering three questions. Does the generator follow its rules? Which behaviors can be compared with observed data? Are the segmentation and monitoring results stable when seeds or assumptions change?

## 1. Research Basis and Reference Data

| Source | Use in validation |
|---|---|
| **BankSim**, López-Rojas & Axelsson (2014), sections 7.1–7.2, printed pages 149–150 | Verify that the program implements the model correctly and assess how closely the model reproduces observed statistics. Compare transaction counts, shares by type, and amount distributions within each type. Include rare groups and distributions that differ substantially. [BankSim paper](https://www.msc-les.org/proceedings/emss/2014/EMSS2014_144.pdf) |
| **BG/NBD**, Fader, Hardie & Lee (2005), section 7, pages 280–282 | If sufficiently long observed logs are available, use one time window for calibration and a holdout window to evaluate transaction frequency. Review results overall and by baseline frequency group, including customers with zero transactions. [BG/NBD paper](https://doi.org/10.1287/mksc.1040.0098) |
| **TimeGAN**, Yoon et al. (2019) | Check distributions at each time point and relationships among variables over time. Apply these time-series evaluation criteria to the project's probabilistic generator. [TimeGAN paper](https://papers.neurips.cc/paper_files/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html) |

Record the level of evidence for each metric in the report.

| Level of evidence | What can be checked |
|---|---|
| **Kaggle profiles** | Verify that IDs, original fields, and churn labels match after joining. Confirm 10,000 profiles and 2,037 positive labels after looking up labels by ID across the full dataset. |
| **Observed behavioral statistics** | Compare statistics only when units, denominators, transaction types, channel coverage, and populations align. For example, use the ATM share of *cash withdrawals* when channel coverage is comparable. Record statistics used to tune parameters as **calibration**. Reserve independent data or a holdout time period for **validation**. [ECB SPACE 2024, Chart 35](https://www.ecb.europa.eu/stats/ecb_surveys/space/shared/pdf/ecb.space2024~19d46f0f17.en.pdf#page=57) |
| **Simulation assumptions** | Assessing absolute transaction frequency, month-to-month persistence, logins, and complaints against real behavior requires logs that use the same definitions. With the current inputs, mark metrics that lack a reference as **reference data unavailable**. Verify that the generator reproduces the properties specified in its design. |

## 2. Consistency Checks

The checks in this table must pass before using the data for modeling or a demo.

| Output | Checks and passing criteria |
|---|---|
| `transactions` | Transaction IDs are unique, all customers appear in Kaggle, and all dates in the main table fall within `[2025-01-01, 2025-07-01)`. Amounts are positive integer cents within the configured bounds. There are **0** invalid type–channel combinations. Each mobile transaction has at least one login in its corresponding customer-month. The July histories used for monitoring also follow the monthly rules and channel matrix. |
| `customer_monthly_activity` | Exactly **60,000 rows**, unique customer–month keys, and exactly six months per customer. Both counts are nonnegative integers. Customer-months with zero activity remain present after joining. |
| `customer_features` | Exactly **10,000 rows**, with one row per customer at `t0`. Original profile fields match by ID. Recompute RFM, channel features, and counts from the source tables using an independent query. Counts and amounts in cents must match exactly. The maximum floating-point difference for shares is `1e-6`. When transactions exist in the relevant window, the three channel shares sum to 1 within that tolerance. |
| `monitoring_batches` | Both batches have the same 1,000 IDs and the same `t1`, with one row per customer per batch. Input column names, order, and types match the agreed schema. After pairing the rows, each customer's July login count in the drift batch is less than or equal to their count in the stable batch. Transaction frequency, amounts, and complaint counts match by design. Channel changes occur only for mobile transactions eligible to switch to branch. |

Run three additional edge cases on a small sample.

- A customer with **0 transactions across all six months** still appears in the feature table. Check missing recency, flags, frequency, monetary value, and channel shares against the data contract.
- Place transactions exactly at `t0 − 90 days`, immediately before that boundary, and exactly at `t0`. Only the first transaction contributes to frequency and monetary value at `t0`.
- Rerun the generator with the same profiles, configuration, and seed, then compare the results after sorting by key. Shuffle the `churn` column and run again with the same seed. The behavioral tables and input features must be identical. Check that the model input columns exclude the label, IDs, and metadata.

## 3. Distribution and Temporal Checks

Compute statistics overall and by `active_member`. Also break down metrics by country when a suitable reference is available. Report sample sizes for each group and include customer-months with zero counts.

| Metric | Measurement | Interpretation |
|---|---|---|
| **Transactions per customer-month** | Use the full 60,000-row grid. Report the zero-count share, median, P90, and variance by month and activity status. | Compare the simulated zero-count share with the average of `exp(−lambda_it)` over the Poisson rates used. If comparable logs exist, compare both the distribution and P90 with the logs. |
| **Time between transactions** | Sort by customer and date and calculate the gap between consecutive transactions. Keep zero-day gaps and report the number of customers with at least two transactions. | Report the median, P90, and share of gaps that occur on the same day. The distribution reflects how dates are sampled within a month. Assess realism only when the reference logs have the same daily resolution. |
| **Amounts and channels by type** | Compare transaction counts, median and P90 amounts, and channel shares **within each type**. Report the share of amount draws that require resampling because of the bounds. | Check the distribution and magnitude against the configuration. Use an ATM share benchmark for cash withdrawals with the same channel coverage. |
| **Relationships between months** | Measure correlations for each adjacent pair of months across matched customers. Report the share of customers moving from zero to positive transaction counts and the share moving in the opposite direction. | Check that the series reflects baseline activity and temporal trends. Compare it with observed time series if enough history is available. |
| **Logins, transactions, and complaints** | Measure the Spearman correlation between login and transaction counts at the customer-month level, overall and within each activity group. Report the share of customer-months with complaints. | Check the relationship generated by the shared activity state. If the correlation approaches 1 or the clusters split almost entirely by activity status, review the coefficient and noise magnitudes. Assess complaint frequency against suitable operational data. |

If an independent reference is available, report the **reference value, simulated value, difference, sample size, and uncertainty interval**. Resample at the customer level when estimating uncertainty from customer-level logs to preserve relationships across months. Set acceptable tolerances before reviewing the holdout data, based on source accuracy and intended use. Report metrics without a threshold or reference data separately.

## 4. Sensitivity and Task-Specific Testing

### Generator Sensitivity

Run the standard configuration with **5 seeds**. Keep the customers, cutoff dates, and data splits fixed. Then vary one parameter at a time while keeping the other random streams fixed.

| Parameter | Values to test |
|---|---|
| Active / inactive multiplier | `1.00 / 1.00`, `1.15 / 0.85`, `1.30 / 0.70` |
| Monthly noise autocorrelation | `0`, `0.5`, `0.8` |
| Login retention rate in the drift scenario | `1.00`, `0.85`, `0.70`, `0.55`, corresponding to expected reductions of 0%, 15%, 30%, and 45% |

Tabulate results by seed and parameter, and report the median and minimum–maximum range. If a finding appears under only one configuration, flag it as scenario-dependent.

### Churn Prediction and Segmentation

- **Churn prediction.** Compare the model trained on Kaggle profiles with the model that also uses simulated behavior. Use the same customer-level split, evaluation pipeline, and Kaggle labels. Report PR-AUC and ROC-AUC, plus F1 or recall at a threshold selected on the validation set. Interpret the difference as the effect of feature representation in this experiment. It remains unconfirmed whether Kaggle labels represent churn within 90 days after the simulation cutoff.
- **Segmentation.** Report cluster sizes, silhouette scores, and cluster profiles based on RFM, channels, and logins. Calculate the Adjusted Rand Index (ARI) between runs on the same set of customer IDs to measure clustering stability. Compare distinguishing features and cluster sizes across seeds. Calculate churn rates by cluster after fitting.

### Monitoring

1. Calculate the July login retention rate by dividing total logins in the drift batch by total logins in the stable batch. The expected rate for the standard scenario is **0.70**. Compare the drift total with the 95% prediction interval of `Binomial(total stable logins, 0.70)`. If the stable total is zero, record that the test has insufficient login activity to measure drift.
2. Use `logins_last_month` as the target feature for alert testing. Compare the change in `logins_3m` as a secondary effect because the intervention affects only one month. Also track shares for the affected channels and the churn score distribution.
3. Set dashboard thresholds using independently simulated stable batches in the validation set. Keep the thresholds fixed for the evaluation batches. Use the same-period stable batch as a control to identify changes caused by the intervention, and also compare against the training reference used in deployment.
4. The proposed test target is to **detect at least 18 of 20 batches with 30% drift and flag at most 2 of 20 stable batches** across 20 independent paired runs. Report alert rates by drift level and identify them as dashboard test results from simulated scenarios. The two delivered batches form an illustrative pair. Use repeated runs to measure stability.
5. Use these batches to monitor data drift and model scores. Evaluating post-deployment declines in precision, recall, or AUC requires outcome labels from the same period.

## 5. Acceptance Criteria

- **Passes technical checks** when all four outputs are present and pass every required check for schema, time ranges, key joins, and derived calculations.
- **Meets simulation testing objectives** when the diagnostic statistics align with the configuration, segmentation results are reported across seeds, and the dashboard meets its target on independent evaluation batches. For unstable results, report the degree of instability and the parameters that drive it.
- **Validated against observed data** applies to individual metrics that meet the predefined acceptance threshold when compared with an independent reference using the same definition. With the current Kaggle data and EDA, the overall conclusion after the checks pass is that **the simulated data follows defined rules and has passed consistency checks**. Evaluating how closely the simulation reflects the target bank's transaction history requires observed data.

# Data cleaning decisions

The Kaggle file needs no corrections. Every check below finds zero problems, so all 10,000 rows are used exactly as downloaded. The rules are still written as code, because the bank would run them on new data.

Code: `src/data_preprocess/clean_profiles.py`. Results: `reports/cleaning/`.

## Kaggle customer profiles: before and after

| Check | What we do when it happens | Before | After |
|---|---|---:|---:|
| Missing customer ID or churn label | Remove the row: it cannot be joined or used for training | 0 | 0 |
| Missing feature value | Keep it blank. The model fills it with the median or most common value of the **training** data, so nothing leaks from the test data | 0 | 0 |
| Exact duplicate rows | Keep one copy | 0 | 0 |
| Same customer ID with different values | Remove all of these rows for review, because the file has no date to show which one is newer | 0 | 0 |
| Inconsistent category spelling (`france `, `DE`, `FEMALE`) | Change to the standard name | 0 | 0 |
| Invalid value | Replace with blank | 0 | 0 |
| **Rows in the table** | | **10,000** | **10,000** |

A value is invalid when it falls outside these limits:

| Column | Accepted values |
|---|---|
| `credit_score` | whole number, 300 to 850 |
| `age` | whole number, 18 to 100 |
| `tenure` | whole number, 0 to 80 years |
| `balance`, `estimated_salary` | 0 or more |
| `products_number` | whole number, 1 or more |
| `credit_card`, `active_member`, `churn` | 0 or 1 |
| `country` | France, Germany, Spain |
| `gender` | Female, Male |

## Outliers: counted and kept

Unusual values are not errors. A value is counted as an outlier when it lies more than 1.5 interquartile ranges outside the middle half of the data.

| Column | Outliers | Share | Decision |
|---|---:|---:|---|
| `age` | 359 | 3.6% | Keep. These are customers older than 62, up to 92, which is plausible, and age is one of the strongest signals of churn |
| `credit_score` | 15 | 0.2% | Keep. Scores from 350 to 382 are low but valid |
| `balance` | 0 | 0% | Nothing to do |
| `estimated_salary` | 0 | 0% | Nothing to do |

More than a third of customers (3,617) have a balance of exactly 0. This is a real group and not missing data, so the analysis reports it separately.

Some estimated salaries are very low (the smallest is 11.58). The source does not say whether this is per year or per month, so they are kept, and no business figure is calculated from salary.

## Generated tables

| Table | Rows | Repeated keys | Negative counts or amounts | Blank cells |
|---|---:|---:|---:|---|
| `transactions` | 506,854 | 0 | 0 | 0 |
| `customer_monthly_activity` | 60,000 | 0 | 0 | 0 |
| `customer_features` | 10,000 | 0 | 0 | 14 in `recency_days` |
| `monitoring_batches` | 2,000 | 0 | 0 | 12 in `recency_days` |

The blanks in `recency_days` are intended. These customers made no transaction in six months, so "days since the last transaction" does not exist. The column `has_txn_6m` marks them, and the models that use this column fill the blank with the training median.

## Do the rules work?

A clean file cannot show that. The script therefore makes a copy of the data, adds a known number of errors, and cleans the copy. **This copy is only a test and is not used anywhere else.**

| Check | Errors added | Found before cleaning | Left after cleaning |
|---|---:|---:|---:|
| Missing customer ID or churn label | 25 | 25 | 0 |
| Missing feature value | 75 | 75 | 110 (75, plus 35 invalid values now blank) |
| Exact duplicate rows | 30 | 30 | 0 |
| Same customer ID with different values | 40 | 40 | 0 |
| Inconsistent category spelling | 40 | 40 | 0 |
| Invalid value | 35 | 35 | 0 |
| **Rows in the table** | +50 | **10,050** | **9,955** |

The 95 removed rows are 25 with a missing ID or label, 30 duplicates and 40 with conflicting values.

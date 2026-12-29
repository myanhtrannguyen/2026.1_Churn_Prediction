# How realistic is the synthetic data?

The Kaggle file has one row per customer and no history, so the team simulated six months of transactions, logins and complaints for the same 10,000 customers. This page shows how that data was checked and what it can and cannot be used for.

**In short**

- The simulated data matches the settings of the generator, and repeats closely with other random seeds.
- The settings themselves are team assumptions. Only one of them, the ATM share of cash withdrawals, could be compared with a published figure. It is in the right area but somewhat low.
- Churn was not used to generate behaviour. The simulated columns therefore cannot show what makes real customers leave.

## Where the design comes from

| Part of the generator | Method | Basis |
|---|---|---|
| Transactions per customer and month | Poisson counts, with a Gamma distribution of rates across customers | Fader, Hardie & Lee (2005), [BG/NBD paper](https://doi.org/10.1287/mksc.1040.0098). Only the Gamma-Poisson part is used, not the dropout part |
| Sampling by transaction type, and checking counts, shares and amounts by type | Agent and type-level simulation of bank payments | López-Rojas & Axelsson (2014), [BankSim paper](https://www.msc-les.org/proceedings/emss/2014/EMSS2014_144.pdf) |
| Rates, amounts, channel shares, logins, complaints | Scenario values | Team assumptions, listed in the [data dictionary](data_dictionary.md#simulation-parameters) and explained in [generate_plan.md](generate_data_plan/generate_plan.md) |

## Check 1: does the data match the settings?

Each simulated value is compared with the range expected from sampling alone (95%). All eight are inside it.

| Measure | Setting | Simulated | Expected range |
|---|---:|---:|---:|
| Bill payments, share of transactions | 45% | 45.08% | 44.86% to 45.14% |
| Transfers, share of transactions | 35% | 34.95% | 34.87% to 35.13% |
| Cash withdrawals, share of transactions | 20% | 19.97% | 19.89% to 20.11% |
| Bill payment, median amount | EUR 45 | EUR 44.84 | EUR 44.84 to 45.16 |
| Transfer, median amount | EUR 100 | EUR 99.87 | EUR 99.59 to 100.41 |
| Cash withdrawal, median amount | EUR 60 | EUR 60.01 | EUR 59.68 to 60.33 |
| Cash withdrawals made at an ATM | 85% | 84.96% | 84.78% to 85.22% |
| July logins kept in the login-drift batch | 70% | 69.99% | 69.21% to 70.79% |

File: `reports/realism/configured_vs_simulated.csv`, produced by `src/data_preprocess/check_realism.py`.

Two more patterns were checked in [verify_generated_data.ipynb](../src/data_preprocess/generate/verify_generated_data.ipynb):

- **Months without any transaction.** Between 3.7% and 4.6% of customers have none in a given month. The Poisson model expects 4.0% to 4.8%. The largest gap in a month is 0.5 percentage points.
- **Transactions and logins move together.** The rank correlation is 0.71, because both depend on the same activity rate.

## Check 2: do the results depend on the random seed?

The generator was run with five seeds on the same customers.

| Measure | Median | Lowest | Highest |
|---|---:|---:|---:|
| Transactions per customer in 90 days | 25.74 | 25.68 | 26.04 |
| Logins per customer in 3 months | 35.56 | 35.41 | 35.63 |
| Customers with no transaction in 90 days | 0.74% | 0.65% | 0.88% |
| July logins kept in the login-drift batch | 69.9% | 69.7% | 70.2% |

The averages barely change. Clustering quality is also similar for every seed (silhouette 0.23 to 0.25 in this experiment, which uses four groups; the delivered model uses three and reaches 0.363).

The members of each cluster do change: the adjusted Rand index against the first seed is about 0. This is expected, because every seed draws new behaviour for every customer, so the same customer can be a heavy user in one run and a light user in the next. It means that the type of segments is repeatable, while a given customer's segment describes the simulated history and not the real person.

## Check 3: does the drift scenario work?

A login alert was calibrated on 20 stable batches and then tested on 20 new pairs for each drop size.

- False alerts on stable batches: 1 in 20.
- Drops of 15%, 30% and 45% in logins: detected in 20 of 20 pairs each.

## Check 4: comparison with published figures

The European Central Bank reports where people withdraw cash ([SPACE 2024, Chart 35](https://www.ecb.europa.eu/stats/ecb_surveys/space/html/ecb.space2024~19d46f0f17.en.html), [data](https://www.ecb.europa.eu/stats/ecb_surveys/space/shared/pdf/ecb.space2024_charts.en.xlsx)).

| | ATM | Bank counter | ATM share when only these two are counted |
|---|---:|---:|---:|
| Euro area | 79.2% | 7.9% | 90.9% |
| France | 78.8% | 10.0% | 88.7% |
| Germany | 83.5% | 3.8% | 95.6% |
| Spain | 82.4% | 7.0% | 92.2% |
| **Our simulation** | **85.0%** | **15.0%** | **85.0%** |

The simulation has only two places to withdraw cash, while the survey also counts shops, cashback and other sources. The last column removes them so that the comparison is like for like. On that basis the simulated ATM share is 4 to 11 percentage points too low, and branch withdrawals are too common. The survey covers all consumers and not the customers of one bank, and its bank counter group includes post offices in some countries.

No model or business figure in this project depends on this share: the served churn model uses profile columns only.

The team found no published figure with the same definition for amounts, login counts or complaint rates. These stay as assumptions.

## What this means for the project

| Use | Suitable? |
|---|---|
| Showing the full workflow: tables, features, segments, API, monitoring | Yes |
| Testing whether monitoring catches a known change | Yes |
| Learning which behaviour leads to churn | No. Adding the simulated columns does not improve the model (PR-AUC 0.4781 with them, 0.4780 without, logistic regression) |
| Estimating how often real customers log in, pay or complain | No |

**Next step with real data:** replace the simulated tables with the bank's own logs in the same format, set the parameters from one period and check them on a later one. The steps are in [verify_plan.md](generate_data_plan/verify_plan.md).

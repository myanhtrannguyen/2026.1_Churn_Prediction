# Customer Churn Prediction and Segmentation for a Digital Bank

This Business Analytics group project explores which bank customers are at risk of churn and how behavioral segments can guide retention actions. It extends 10,000 Kaggle customer profiles with six months of simulated transactions, app logins, and complaints.

The repository currently contains data generation, data dictionaries, exploratory analysis, and validation notebooks. The standalone churn and segmentation models, customer lookup app, and cloud deployment are planned. The verification notebook includes offline modeling and monitoring experiments.

## Data

The [Kaggle Bank Customer Churn Prediction dataset](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset) provides the original customer profiles and churn labels. The [raw data dictionary](data/raw/data_dictionary.json) describes all 12 source columns. The observed churn rate is 20.37% (2,037 of 10,000 customers).

The reference simulation uses seed `202501` and covers January through June 2025. The monitoring extension continues through July for a matched group of holdout customers.

| Generated table | Rows in the reference run | Contents |
| --- | ---: | --- |
| `transactions.csv` | 506,854 | Transaction dates, types, channels, and amounts in EUR cents |
| `customer_monthly_activity.csv` | 60,000 | Monthly login and complaint counts for every customer |
| `customer_features.csv` | 10,000 | Original profiles, recency, frequency, monetary value, channel shares, and activity trends |
| `monitoring_batches.csv` | 2,000 | Stable and login-drift batches with 1,000 matching customers each |

Each run includes a data dictionary and a metadata file with the generator version, seeds, parameters, and holdout IDs. Join the Kaggle `churn` label by `customer_id` for model training and evaluation. The label's observation date and prediction horizon are unconfirmed. The simulated behaviors reflect the documented scenario assumptions.

## Run locally

Run the following commands from the repository root. The generator uses the Python standard library.

```bash
python3 src/data_preprocess/generate/generate_data.py \
  --input "data/raw/Bank Customer Churn Prediction.csv" \
  --output-dir data/generate
```

The generator prints the path to a new `data/generate/run-*` directory. To open the notebooks in JupyterLab, install the analysis dependencies in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas matplotlib seaborn
python -m jupyter lab
```

1. Open the [raw EDA notebook](src/data_preprocess/raw/EDA.ipynb) to explore the Kaggle profiles and churn labels.
2. Open the [generated-data EDA notebook](src/data_preprocess/generate/generated_data_eda.ipynb) to explore the simulated tables and compare the monitoring batches.
3. Run the [verification notebook](src/data_preprocess/generate/verify_generated_data.ipynb) for schema and key checks, independent feature recomputation, and distribution diagnostics. Install `scikit-learn` and `scipy` in the same environment and set `RUN_EXPERIMENTS = True` to enable the sensitivity, modeling, and independent monitoring trials.

The generated-data notebooks automatically select the most recently modified complete run under `data/generate/`. Set `RUN_DIR` in either notebook to analyze a specific run.

## Project documentation

| Document | What it covers |
| --- | --- |
| [Course assignment](docs/assiginment/Business_Analytics_Project_Announcement.pdf) | Required modules, deliverables, and evaluation criteria |
| [Team responsibilities](assign.txt) | Role assignments, handoffs, and checkpoints |
| [Generation plan](docs/generate_data_plan/generate_plan.md) | Simulation assumptions, feature formulas, and monitoring scenarios |
| [Verification plan](docs/generate_data_plan/verify_plan.md) | Technical checks, reference evidence, and sensitivity tests |
| [KPI definitions and retention decision](docs/business/kpi_definitions.md) | Decision rule, KPIs, estimated CLV and retention-cost assumptions (observed vs estimated), sensitivity |
| [EDA findings](reports/eda/eda_findings.md), [figures](reports/eda/figures) and [tables](reports/eda/tables) | Reproducible EDA: `python src/analytics/make_eda_report.py` ([analytics README](src/analytics/README.md)) |
| [Staff lookup tool](src/app/README.md) | Streamlit app, prediction API contract and mock API |
| [Raw data insights](docs/eda/eda_raw_insights.txt) and [generated data insights](docs/eda/eda_generated_insights.txt) | Main EDA findings for the original profiles and simulated behavior |

## Analytics and staff lookup (Member 2)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-analytics.txt
python src/analytics/make_eda_report.py        # figures, tables and eda_findings.md under reports/eda/
python -m pytest tests                         # unit tests for KPIs, EDA statistics and the app
python src/app/mock_api.py --port 8000 &       # stand-in API until the real service is deployed
API_BASE_URL=http://127.0.0.1:8000 streamlit run src/app/streamlit_app.py
```

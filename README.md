# Customer Churn Prediction and Segmentation for a Digital Bank

Which bank customers are likely to leave, and how should the bank contact them? This group project for the course Introduction to Business Analytics answers this with a churn model, three customer personas, a prediction API, a lookup app for bank staff and monthly monitoring.

| Live service | Link |
|---|---|
| Staff lookup app | [Open the app](https://20261churnprediction-knza9tk5fqdazlmtip32bd.streamlit.app/) |
| Prediction API | [Open the API documentation](https://two026-1-churn-prediction.onrender.com/docs) |

Both use free plans. After a quiet period the first request can take about a minute. How they were deployed: [deployment guide](docs/deployment.md).

![How data moves through the system](reports/summary_figures/01_architecture.png)

**Results on 2,000 test customers**

- The model selects 30% of the customers and finds 76% of those who leave (ROC-AUC 0.870).
- Age, number of products and activity matter most. Customers aged 50 to 59 leave most often (56%).
- The churn score decides who is contacted; the persona decides how.

The profiles and churn labels are real data from [Kaggle](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset). Transactions, logins and complaints are **simulated** and do not explain why customers leave. All money values are estimates based on team assumptions.

## Start here

| You want to see | Open |
|---|---|
| The final report | [PDF](reports/final_report/report.pdf) |
| All results, limits and the demo plan | [Project summary](docs/project_summary.md) |
| What to do for each customer group | [Retention strategy](docs/business/retention_strategy.md) |
| Every table and column | [Data dictionary](docs/data_dictionary.md) ([Excel](docs/data_dictionary.xlsx)) |
| Cleaning decisions with counts | [Data cleaning](docs/data_cleaning.md) |
| How realistic the simulated data is | [Synthetic data realism](docs/synthetic_data_realism.md) |
| Exploration of the data | [EDA findings](reports/eda/eda_findings.md) |
| Model comparison and threshold | [Model comparison](reports/classification/model_comparison.md), [threshold analysis](reports/classification/threshold_analysis.md) |
| Personas | [Segmentation report](reports/segmentation/segmentation_report.md) |
| Monitoring | [Report](reports/monitoring/monitoring_report.md), [dashboard notebook](src/monitoring/monitoring_dashboard.ipynb) |
| Business assumptions | [KPI definitions](docs/business/kpi_definitions.md) |

## Install

Python 3.12, from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
```

On macOS, XGBoost also needs `brew install libomp`.

## Run the app

Use two terminals, both in the repository root with the environment active:

```bash
uvicorn src.api.main:app --port 8000               # terminal 1: API, documentation at /docs
streamlit run src/app/streamlit_app.py             # terminal 2: app, uses http://127.0.0.1:8000
```

Try customer `15744873` (high risk), `15695492` (medium) or `15575748` (low).

## Run the tests

```bash
python -m pytest
```

## Rebuild the results

The results are already in the repository. Each command overwrites its own files.

| Step | Command | Output |
|---|---|---|
| Data dictionary | `python src/data_preprocess/export_data_dictionary.py` | `docs/data_dictionary.*` |
| Cleaning counts | `python src/data_preprocess/clean_profiles.py` | `reports/cleaning/` |
| Check of the simulated data | `python src/data_preprocess/check_realism.py` | `reports/realism/` |
| Exploration | `python src/analytics/make_eda_report.py` | `reports/eda/` |
| Churn model | see [its README](src/models/classification/README.md) | `models/classification/`, `reports/classification/` |
| Personas | `python src/models/segmentation/train_segmentation.py` | `models/segmentation/`, `reports/segmentation/` |
| Strategy tables | `python src/analytics/strategy.py` | `reports/strategy/` |
| Summary figures 01 to 03 | `python src/analytics/summary_figures.py` | `reports/summary_figures/` |
| Monitoring | `python src/monitoring/run_monitoring.py` | `reports/monitoring/` |
| Report figures (run last) | `python src/analytics/report_figures.py` | `reports/final_report/figures/` |

New simulated data can be generated with the standard library only. It is written to a new folder `data/generate/run-*`, and the delivered data is not changed:

```bash
python src/data_preprocess/generate/generate_data.py \
  --input "data/raw/Bank Customer Churn Prediction.csv" --output-dir data/generate
```

## Folders

| Folder | Content |
|---|---|
| `data/` | Kaggle file, simulated tables, train/validation/test split |
| `docs/` | Documents, assignment and generation plan |
| `models/` | Trained models, personas and retention actions |
| `reports/` | Results: tables, figures and reports |
| `src/` | Code: data, analytics, models, API, app, monitoring |
| `tests/` | Automated tests |

Team roles are in [assign.txt](assign.txt), and the course brief is in [docs/assiginment](docs/assiginment/Business_Analytics_Project_Announcement.pdf).

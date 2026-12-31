# Customer Churn Prediction and Segmentation for a Digital Bank

Which bank customers are likely to leave, and how should the bank contact them? This group project for the course Introduction to Business Analytics predicts churn for 10,000 customers, groups them into three personas and gives bank staff a recommended action for each customer. By contacting 30% of the test customers, the bank reaches 76% of those who leave.

**[Read the report (PDF)](reports/final_report/report.pdf)** | **[Download the slides (PPTX)](reports/final_report/presentation.pptx)** | **[Open the staff app](https://20261churnprediction-knza9tk5fqdazlmtip32bd.streamlit.app/)** | **[Open the API documentation](https://two026-1-churn-prediction.onrender.com/docs)**

The app and the API run on free plans, so the first request can take about a minute. In the app, try customer `15744873` (high risk), `15695492` (medium) or `15575748` (low).

## System architecture

![System architecture](reports/summary_figures/01_architecture.png)

The churn model gives each customer a risk score, which decides whether the bank acts. The persona decides how the bank contacts the customer. Staff see both in the app, and a monthly job checks whether the models need to be trained again.

## Data

| Data | Source | Size |
|---|---|---|
| Customer profiles and churn labels | Real, from [Kaggle](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset) | 10,000 customers |
| Transactions | Simulated, January to June 2025 | 506,854 transactions |
| App logins and complaints | Simulated, January to June 2025 | 60,000 monthly records |

The simulation does not use the churn label, so the simulated behaviour shapes the personas but does not explain why customers leave. The [data dictionary](docs/data_dictionary.md) describes every column ([Excel version](docs/data_dictionary.xlsx)). Two more documents cover the [cleaning rules](docs/data_cleaning.md) and the [checks of the simulated data](docs/synthetic_data_realism.md).

## Results

**Exploration.** Customers aged 50 to 59 leave most often (56%, against 20% overall). Churn is also high in Germany (32%) and among inactive members (27%). See the [EDA findings](reports/eda/eda_findings.md).

**Churn model.** We compared three models on 2,000 test customers and selected XGBoost, which had the highest PR-AUC on the validation customers. See the [model comparison](reports/classification/model_comparison.md) and the [choice of threshold](reports/classification/threshold_analysis.md).

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Logistic regression | 0.842 | 0.617 |
| Random forest | 0.872 | 0.704 |
| **XGBoost (selected)** | 0.870 | 0.717 |

**Personas.** K-means finds three groups that differ in activity and complaints. Their churn rates are similar, so the persona guides the message and not the choice of customers. See the [segmentation report](reports/segmentation/segmentation_report.md).

| Persona | Customers | Churn rate | Behaviour | Action at high risk |
|---|---:|---:|---|---|
| Core Steady Banking Users | 75% | 20.7% | Least active, no recent complaints | Call within 48 hours with a personal offer |
| High-Activity Digital Loyalists | 16% | 20.4% | About three times as many transactions as the other groups | Offer in the app, then a call within 48 hours |
| High-Friction Service Risk | 9% | 17.8% | About one complaint in three months | Solve the complaint first, then make an offer |

**Retention strategy.** We recommend a personal offer only where it is expected to pay off. On the test customers this means 497 contacts, a cost of EUR 204,165 and a net value of EUR 231,168. These amounts rest on our own [business assumptions](docs/business/kpi_definitions.md). See the [retention strategy](docs/business/retention_strategy.md) for all persona and risk groups.

**Monitoring.** The monthly job raised no alert on two normal batches, an alert on a simulated drop in logins, and a retraining signal on a stress test. See the [monitoring report](reports/monitoring/monitoring_report.md) and the [dashboard notebook](src/monitoring/monitoring_dashboard.ipynb).

## Run the project

Python 3.12, from the repository root. On macOS, XGBoost also needs `brew install libomp`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pytest                             # run all tests
uvicorn src.api.main:app --port 8000         # start the API, documentation at /docs
streamlit run src/app/streamlit_app.py       # start the app in a second terminal
```

The trained models and all results are already in the repository. To build them again, follow [Rebuild the results](docs/rebuild_results.md). To put the app and the API online, follow the [deployment guide](docs/deployment.md).

## Repository structure

```text
2026.1_Churn_Prediction/
├── data/
│   ├── raw/                 Kaggle file
│   ├── generate/            simulated tables and monitoring batches
│   └── splits/              training, validation and test customers
├── docs/                    data dictionary, cleaning, KPIs, strategy, deployment
├── models/
│   ├── classification/      churn model
│   └── segmentation/        persona model and retention actions
├── reports/
│   ├── final_report/        report, figures and PowerPoint slides
│   └── ...                  tables and figures of each step
├── src/
│   ├── data_preprocess/     data generation, checks and cleaning
│   ├── analytics/           KPIs, exploration, strategy and report figures
│   ├── models/              training of the churn model and the personas
│   ├── api/                 prediction API (FastAPI)
│   ├── app/                 staff app (Streamlit)
│   └── monitoring/          drift and performance checks, dashboard
└── tests/                   automated tests
```

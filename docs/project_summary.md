# Project summary: material for the report and slides

This page collects the main results of all modules, the file each number comes from, the best figure for each point, and a plan for the demo.

## The project in five sentences

1. The bank wants to know which customers are likely to leave and which group they belong to, so that it can spend its retention budget well.
2. We combined 10,000 real customer profiles from Kaggle with six months of simulated transactions, logins and complaints.
3. An XGBoost model finds 76% of the customers who leave by selecting 30% of all customers, and 48% of the selected customers really leave.
4. Three personas decide how a customer is contacted; the churn score decides who is contacted.
5. Staff use both results in a web app, and monthly monitoring shows when the model needs attention.

## Main results and where they come from

| Module | Result | File |
|---|---|---|
| 1. Business and data | Churn rate 20.37% (2,037 of 10,000). Median estimated customer value EUR 5,761. An offer pays off above a churn probability of about 23% for a typical customer | [kpi_definitions.md](business/kpi_definitions.md) |
| 1. Simulated data | 506,854 transactions and 60,000 customer-months. All 8 checked values match the settings of the generator | [data_dictionary.md](data_dictionary.md), [synthetic_data_realism.md](synthetic_data_realism.md) |
| 2. Exploration | Churn is 56% at age 50 to 59, 32% in Germany, 27% for inactive members, 28% with one product and 8% with two. Age, products and country are the strongest of 9 tested factors | [eda_findings.md](../reports/eda/eda_findings.md) |
| 3. Cleaning | 0 missing values, duplicates, inconsistent categories or invalid values, so no row changed. 374 outliers kept with a reason | [data_cleaning.md](data_cleaning.md) |
| 4. Features | Recency, frequency, monetary value, channel shares and 3-month trends. Encoding, scaling and SMOTE are fitted on training data only | [feature_selection.md](../reports/classification/feature_selection.md) |
| 5. Churn model | XGBoost: ROC-AUC 0.870, PR-AUC 0.717. At threshold 0.20: precision 48%, recall 76%, F1 0.592. Logistic regression: ROC-AUC 0.842, PR-AUC 0.617 | [model_comparison.md](../reports/classification/model_comparison.md), [threshold_analysis.md](../reports/classification/threshold_analysis.md) |
| 5. Segmentation | K-means with 3 groups: silhouette 0.363, stability 0.985. Groups of 75%, 16% and 9% of customers | [segmentation_report.md](../reports/segmentation/segmentation_report.md) |
| 6. Deployment | [Staff app](https://20261churnprediction-knza9tk5fqdazlmtip32bd.streamlit.app/) and [API](https://two026-1-churn-prediction.onrender.com/docs) are live. Live API scores equal the offline scores for all 2,000 test customers | [deployment.md](deployment.md) |
| 7. Monitoring | 20 columns checked per batch, plus ROC-AUC and F1. Two normal batches: no alert. Login drop: alert. Stress test: retrain | [monitoring_report.md](../reports/monitoring/monitoring_report.md) |
| 8. Strategy | Contacting high-risk customers where the offer pays off: 497 customers, cost EUR 204,165, net value EUR 231,168 under our assumptions | [retention_strategy.md](business/retention_strategy.md) |

Model results are for the 2,000 test customers. Money values are estimates based on team assumptions.

## Figures to use

All figures of the [final report](../reports/final_report/report.pdf) are in `reports/final_report/figures/`, as PDF and as PNG for the slides.

| Point | Figure |
|---|---|
| Steps of the project | `01_pipeline` |
| KPIs and what the team can control | `22_kpi_tree` |
| Which customers leave | `04_churn_by_age`, `05_churn_by_products`, `06_churn_by_country`, `07_churn_by_balance` |
| Risk factors combine | `08_age_products_heatmap` |
| Strength of each factor | `12_factor_effects` |
| Customer activity (RFM) | `09_rfm_segments` |
| Comparison of the models | `13_precision_recall` |
| Choice of threshold | `14_net_value` |
| What drives the model | `15_shap_importance` |
| The three personas | `16_persona_profiles` |
| Risk matters more than persona | `17_persona_risk` |
| How the system works | `18_architecture` |
| The staff app | `19_app_screenshot`, more screenshots in `reports/summary_figures/` |
| Monitoring | `20_drift_psi`, `21_performance_by_batch` |

## What we must say openly

1. **"Next quarter" is not confirmed.** Kaggle does not state when churn was measured. Predicting the next quarter is the goal of the project, not something the data proves.
2. **Behaviour does not improve the churn model.** XGBoost reaches a PR-AUC of 0.717 with profiles only and 0.718 with behaviour added. The simulation does not use churn, so no improvement can be expected. We use the simpler model.
3. **Personas do not separate churn.** Their rates are 20.7%, 20.4% and 17.8%, and the persona called "High-Friction Service Risk" has the lowest. Personas help to choose the message only.
4. **The chosen threshold was not the best one on the test data.** 0.20 earned EUR 226,984 and 0.366 earned EUR 249,221. We kept 0.20, because choosing on test data would make the result too optimistic.
5. **Money values depend on assumptions.** The success rate of an offer (30%) and its cost (20% of a year's margin) matter most. A test with a control group is needed.
6. **Monitoring has only two periods**, with different customers. It shows that the triggers work, not how the model ages.
7. **The model uses gender and country.** A real bank must check whether this is allowed and fair.

## Next steps for a real bank

1. Replace the simulated tables with real logs, and define churn with a clear date and period.
2. Run a controlled test of the offer, then set the threshold again.
3. Train the churn model and the personas again on real behaviour.
4. Run the monitoring every month and add the churn labels when they are known.

## Demo plan (about 4 minutes)

Before the demo, open the app and look up one customer, because the free API needs about a minute to wake up.

| Step | Customer ID | What to show |
|---|---|---|
| 1 | 15744873 | 79%, high risk: call with a personal offer. Explain the gauge, the persona and the estimated value |
| 2 | 15695492 | 15%, medium risk, same persona: a message without an offer |
| 3 | 15575748 | 3%, low risk, same persona: no action. The action follows the risk |
| 4 | 15684181 | 42%, high risk, but a customer value of only EUR 87: the app replaces the call with an automated message and explains why |
| 5 | 99999999 | Unknown ID: a clear message instead of an error |
| 6 | | Open the [API documentation](https://two026-1-churn-prediction.onrender.com/docs) and show the endpoints |
| 7 | | Monitoring notebook: normal batches, login drop and stress test |

If the internet or the API fails, run both parts locally (see the [README](../README.md)) or show the screenshots in `reports/summary_figures/`.

## Questions the audience may ask

| Question | Short answer |
|---|---|
| Why XGBoost? | It is clearly better than logistic regression (PR-AUC 0.717 against 0.617; the 95% interval of the difference excludes 0). Random forest is close |
| Why not SMOTE in the final model? | It was tested for all three models and did not clearly help (test PR-AUC 0.715 against 0.717). Without it the scores stay close to real probabilities, which the threshold needs |
| Why simulate data without using churn? | If we had built churn into the behaviour, the model would only find our own rule again |
| How do you know the live model is the right one? | A script compares 2,000 live answers with the offline scores, and the API refuses to start with another model |
| When would you retrain? | When PSI reaches 0.25 in a column or in the scores, or when ROC-AUC falls below 0.825 or F1 below 0.538 |

## Requirement checklist

| Requirement in the brief | Status | Where |
|---|---|---|
| Source code on GitHub | Done | this repository |
| Data dictionary, Excel or Markdown | Done, both | `docs/data_dictionary.xlsx`, `docs/data_dictionary.md` |
| Cleaning with before/after comparison | Done | `docs/data_cleaning.md`, `reports/cleaning/` |
| Exploration with figures | Done | `reports/eda/` |
| Feature engineering, class imbalance, feature selection | Done | `reports/classification/` |
| Three classifiers, metrics on held-out data | Done | `reports/classification/model_comparison.md` |
| Clustering with named personas, churn by segment | Done | `reports/segmentation/`, `reports/strategy/` |
| API and staff interface | Done | `src/api/`, `src/app/` |
| Live links | Done | [app](https://20261churnprediction-knza9tk5fqdazlmtip32bd.streamlit.app/), [API](https://two026-1-churn-prediction.onrender.com/docs) |
| Monitoring notebook with drift and performance triggers | Done | `src/monitoring/monitoring_dashboard.ipynb` |
| Recommendations by segment, limits, next steps | Done | `docs/business/retention_strategy.md`, sections 9 and 10 of the report |
| Final report (PDF) | Done | `reports/final_report/report.pdf` |
| Slides (PPTX) | Done | [Presentation with speaker notes and demo links](../reports/final_report/presentation.pptx) |

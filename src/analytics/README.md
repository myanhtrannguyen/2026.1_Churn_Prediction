# Analytics package (Member 2)

Business KPIs and the reproducible EDA. Definitions and assumptions: [`docs/business/kpi_definitions.md`](../../docs/business/kpi_definitions.md).

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-analytics.txt
```

## Regenerate the EDA

```bash
python src/analytics/make_eda_report.py            # latest complete run under data/generate/
python src/analytics/make_eda_report.py --run-dir data/generate/run-XXXX
```

Writes `reports/eda/figures/*.png`, `reports/eda/tables/*.csv` and `reports/eda/eda_findings.md`.
Every figure carries a provenance subtitle (**Observed (Kaggle)**, **Simulated**, or **Estimated**) and its row count;
churn-rate bars show group sizes and 95% Wilson intervals.

## Modules

| Module | Role |
|---|---|
| `config.py` | Paths, estimated business assumptions (low/base/high), chart palette |
| `data_loading.py` | Load Kaggle profiles and generated tables, join by `customer_id` |
| `kpi.py` | Churn rate, CLV, retention cost, break-even probability, campaign net value and threshold curve |
| `m1_reconciliation.py` | Recomputes the figures Member 1 published and flags any mismatch (`reports/eda/tables/m1_reconciliation.csv`) |
| `eda_stats.py` | Group churn tables, Wilson intervals, outliers, RFM scores |
| `eda_plots.py` | One function per figure |
| `make_eda_report.py` | CLI that rebuilds all outputs and the findings document |
| `strategy.py` | Persona by risk band tables and contact value on the test customers (`reports/strategy/`) |
| `summary_figures.py` | Architecture, persona and risk figures for the README and slides (`reports/summary_figures/`) |
| `report_figures.py` | All figures of the final report (`reports/final_report/figures/`) |
| `fonts/` | Lato, the font of the report figures and the architecture figure (SIL Open Font License) |

Notebook: [`eda_member2.ipynb`](eda_member2.ipynb) walks through the outputs and has no logic of its own.
Tests: `python -m pytest tests/analytics`.

## For Member 3: cost-based threshold

```python
from analytics import kpi

p = kpi.EconomicsParams.from_case("base")
margin = kpi.annual_margin(val["balance"], val["products_number"], p)
clv = kpi.clv(margin, churn=train_churn_rate, p=p)
curve = kpi.threshold_curve(val["churn"], val_scores, clv, kpi.contact_cost_eur(margin, p), p)
threshold = kpi.optimal_threshold(curve)  # choose on validation only, report on test
```

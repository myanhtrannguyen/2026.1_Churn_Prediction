# Staff lookup tool (Streamlit)

Bank staff enter a customer ID and see churn risk, risk band, segment/persona and a suggested retention action.
All model results come from the prediction API; this app computes none of them. The estimated customer value
and break-even probability come from [`src/analytics/kpi.py`](../analytics/kpi.py) and are labelled as estimates.

## Run locally (with the mock API)

From the repository root, with the dependencies from `requirements-analytics.txt` installed:

```bash
python src/app/mock_api.py --port 8000                      # stand-in API, not a real model
API_BASE_URL=http://127.0.0.1:8000 streamlit run src/app/streamlit_app.py
```

`API_BASE_URL` is read from the environment, then from Streamlit secrets (`.streamlit/secrets.toml` or the cloud
secrets panel), then defaults to `http://127.0.0.1:8000`. To use the real service, set it to the deployed API URL.

## API contract (agreed with Members 3 and 4)

`GET /health` returns `{"status": "ok", "model_version": "...", "mock": true}` (`mock` only for the mock).

`POST /predict` takes one record per customer:

```json
{"records": [{"customer_id": 15565701, "credit_score": 698, "country": "Spain", "gender": "Female",
              "age": 39, "tenure": 9, "balance": 161993.89, "products_number": 1, "credit_card": 0,
              "active_member": 0, "estimated_salary": 90212.38, "recency_days": 1, "frequency_90d": 18,
              "...": "all columns of customer_features.csv except as_of_date"}]}
```

The churn label is never sent. Extra columns are ignored by the classifier (`scoring.py`). Blank recency is sent as `null`.

Response (a bare list is also accepted):

```json
{"results": [{"customer_id": 15565701, "churn_probability": 0.281, "predicted_churn": false,
              "risk_band": "medium", "threshold": 0.3662, "model_version": "churn-xgb-profile-v1",
              "segment": 1, "persona": "Steady everyday user", "suggested_action": null}]}
```

| Field | Source | Notes |
|---|---|---|
| `churn_probability`, `predicted_churn`, `risk_band`, `threshold`, `model_version` | Member 3 `ChurnScorer.score` | `risk_band` is `low`, `medium` or `high` |
| `segment`, `persona` | Member 4 | `null` shows "Pending segmentation" |
| `suggested_action` | Member 4 (optional) | `null` makes the app use its generic rule (`lookup.choose_action`) |

Open questions for Members 3 and 4: final persona names, whether the API will also accept only a `customer_id`, and the
action text per persona.

## Files

| File | Purpose |
|---|---|
| `streamlit_app.py` | The page (layout and flow) |
| `components.py` | HTML fragments for the cards, escaped and unit tested |
| `style.css` | Visual design: navy/slate palette, cards, risk meter; theme in `.streamlit/config.toml` |
| `api_client.py` | Typed client, validation of the response, clear errors for an unreachable or broken API |
| `lookup.py` | ID parsing, record building, estimated value, action rules, behaviour summary (pure functions) |
| `mock_api.py` | Heuristic stand-in server for development and tests |

Tests: `python -m pytest tests/app`.

# Churn & Segmentation Prediction API (Member 4)

Unified FastAPI service combining Member 3's `ChurnScorer` and Member 4's `SegmentationScorer`.

## Run Locally

```bash
uvicorn src.api.main:app --port 8000
```

Then run Member 2's Streamlit staff lookup app in a second terminal:

```bash
streamlit run src/app/streamlit_app.py
```

The app uses `http://127.0.0.1:8000` unless `API_BASE_URL` is set.

## Endpoints
- `GET /` -> redirects to the interactive documentation at `/docs`
- `GET /health` -> returns `status`, `model_version`, `segmentation_version`, `mock: false`
- `POST /predict` -> accepts `{"records": [{...}]}` and returns `{"results": [{...}]}` with churn risk, risk band, segment, persona, and suggested action.

The suggested action is chosen by persona and risk band from `models/segmentation/action_policy.json`.

## Which model answers

The API loads the models when it starts. If the churn model cannot be loaded, the API stops with an error and does not
use another model. For an emergency only, `ALLOW_COMPAT_MODEL=1` allows the older compatibility model; the version name
then ends in `-compat`.

To compare a running API with the offline scores of the 2,000 test customers:

```bash
python src/api/check_deployment.py http://127.0.0.1:8000
```

## Deployment

See [docs/deployment.md](../../docs/deployment.md).

# Churn & Segmentation Prediction API (Member 4)

Unified FastAPI service combining Member 3's `ChurnScorer` and Member 4's `SegmentationScorer`.

## Run Locally

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Then run Member 2's Streamlit staff lookup app in a second terminal:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
streamlit run src/app/streamlit_app.py
```

## Endpoints
- `GET /health` -> returns `status`, `model_version`, `segmentation_version`, `mock: false`
- `POST /predict` -> accepts `{"records": [{...}]}` and returns `{"results": [{...}]}` with churn risk, risk band, segment, persona, and suggested action.

## Cloud Free-Tier Deployment
- **API (Render / Railway / HF Spaces):**
  - Build command: `pip install -r src/api/requirements.txt`
  - Start command: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`
- **Streamlit UI (Streamlit Community Cloud):**
  - Main file path: `src/app/streamlit_app.py`
  - Secrets / Env: set `API_BASE_URL` to the deployed API URL.

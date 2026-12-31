# Deployment guide

Live since 30 December 2026: [staff app](https://20261churnprediction-knza9tk5fqdazlmtip32bd.streamlit.app/) and [API](https://two026-1-churn-prediction.onrender.com/docs). On that day the live API gave the same scores as the offline model for all 2,000 test customers.

Two free services are needed. Deploy the API first, because the app needs its address.

| Part | Host | Start file |
|---|---|---|
| Prediction API | Render, free plan | `src/api/main.py` |
| Staff lookup app | Streamlit Community Cloud | `src/app/streamlit_app.py` |

Both steps use the `main` branch, so merge the final branch first.

## 1. API on Render

1. Sign in at [render.com](https://render.com) and choose **New > Web Service**.
2. Connect the GitHub repository. If you cannot connect it, open **Public Git Repository** and paste its URL. Render then does not redeploy by itself after a push; use **Manual Deploy**.
3. Fill in these values (they are also in `render.yaml`):

| Field | Value |
|---|---|
| Language | Python 3 |
| Branch | `main` |
| Build command | `pip install -r src/api/requirements.txt` |
| Start command | `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT` |
| Instance type | Free |
| Environment variable | `PYTHON_VERSION` = `3.12.8` (all three numbers are required) |
| Health check path (Advanced) | `/health` |

4. Choose **Deploy** and wait until the status is **Live**.
5. Open `https://<name>.onrender.com/health`. It must show `"model_version": "churn-xgb-profile-v1"` and `"mock": false`.

## 2. Check the scores

From the repository root on your computer:

```bash
python src/api/check_deployment.py https://<name>.onrender.com
```

The script sends the 2,000 test customers to the live API and compares the answers with the offline model. The last line must be `PASS`.

## 3. App on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose **Create app**.
2. Select the repository, branch `main`, and main file `src/app/streamlit_app.py`.
3. Open **Advanced settings**. Select Python **3.12** and paste this into **Secrets**, with your API address:

```toml
API_BASE_URL = "https://<name>.onrender.com"
```

4. Choose **Deploy**. The Python version cannot be changed later without deleting the app.
5. Look up customer `15744873`. The app must show 79% and high risk.

Streamlit needs admin rights on the repository. If it says that you do not have them, ask the owner to deploy, or fork the repository and deploy the fork. A fork does not follow the original by itself: press **Sync fork** on GitHub after each change.

## 4. After deployment

- Put both links at the top of `README.md`.
- Open both links in a private browser window to make sure that they work without signing in.

## Before a live demo

Open the app a few minutes before the demo. If Streamlit shows a sleeping page, click **Yes, get this app back up!** and wait for the lookup screen. Then look up one customer to warm up the API. The free API stops after 15 minutes without visitors and can take about a minute to start again.

## Problems

| What you see | Cause and solution |
|---|---|
| Render build fails while installing packages | `PYTHON_VERSION` is missing or is not 3.12.x |
| API log shows "The churn model could not be loaded" | Package versions differ from `src/api/requirements.txt`. The API stops on purpose, so that it never answers with another model |
| `/health` shows a version ending in `-compat` | `ALLOW_COMPAT_MODEL=1` is set and the main model failed. Remove the variable and check the log |
| App shows "Prediction service unreachable" | `API_BASE_URL` is wrong or missing in the Streamlit secrets |

Documentation of the hosts: [Render free plan](https://render.com/docs/free), [Render Python version](https://render.com/docs/python-version), [Streamlit deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

"""Client for the prediction API (Members 3 and 4). See src/app/README.md for the contract.

The Streamlit tool never computes model results itself: every risk score, band and persona
shown to staff comes from this API.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import requests

DEFAULT_URL = "http://127.0.0.1:8000"
TIMEOUT_SECONDS = 10
# A free cloud service sleeps when idle and needs about a minute to start again.
WAKE_UP_SECONDS = 120
RETRY_PAUSE_SECONDS = 3
STARTING_STATUS = (502, 503, 504)


class ApiError(Exception):
    """The API answered, but the answer is unusable (HTTP error, bad payload, unknown customer)."""


class ApiUnavailable(ApiError):
    """The API could not be reached in time."""


class ApiStarting(ApiUnavailable):
    """The host answers slowly or with a gateway error, as it does while the API is starting."""


@dataclass(frozen=True)
class Prediction:
    """One scored customer. Fields follow models/classification scoring.py plus the M4 additions."""

    customer_id: int
    churn_probability: float
    predicted_churn: bool
    risk_band: str
    threshold: float
    model_version: str
    segment: int | None = None
    persona: str | None = None
    suggested_action: str | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Prediction:
        required = (
            "customer_id",
            "churn_probability",
            "predicted_churn",
            "risk_band",
            "threshold",
            "model_version",
        )
        missing = [k for k in required if k not in payload]
        if missing:
            raise ApiError(f"API response is missing fields: {missing}")
        if payload["risk_band"] not in ("low", "medium", "high"):
            raise ApiError(f"Unknown risk_band {payload['risk_band']!r}")
        probability = float(payload["churn_probability"])
        if not 0.0 <= probability <= 1.0:
            raise ApiError(f"churn_probability {probability} is outside [0, 1]")
        return cls(
            customer_id=int(payload["customer_id"]),
            churn_probability=probability,
            predicted_churn=bool(payload["predicted_churn"]),
            risk_band=payload["risk_band"],
            threshold=float(payload["threshold"]),
            model_version=str(payload["model_version"]),
            segment=payload.get("segment"),
            persona=payload.get("persona"),
            suggested_action=payload.get("suggested_action"),
        )


def resolve_base_url(secrets: Any = None) -> str:
    """API_BASE_URL from the environment, then Streamlit secrets, then the local default."""
    url = os.environ.get("API_BASE_URL")
    if not url and secrets is not None:
        try:
            url = secrets.get("API_BASE_URL")
        except Exception:  # no secrets file configured
            url = None
    return (url or DEFAULT_URL).rstrip("/")


class PredictionClient:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = TIMEOUT_SECONDS):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, wait: float = 0, **kwargs) -> Any:
        """Send one request. While the API is starting, keep trying for up to `wait` seconds."""
        deadline = time.monotonic() + wait
        while True:
            remaining = deadline - time.monotonic()
            try:
                response = requests.request(
                    method,
                    f"{self.base_url}{path}",
                    timeout=max(self.timeout, remaining),
                    **kwargs,
                )
            except requests.exceptions.Timeout as exc:
                raise ApiStarting(f"No answer in time from {self.base_url}") from exc
            except requests.exceptions.RequestException as exc:
                raise ApiUnavailable(f"Cannot reach the prediction API at {self.base_url}") from exc
            if response.status_code not in STARTING_STATUS:
                break
            if deadline - time.monotonic() <= RETRY_PAUSE_SECONDS:
                raise ApiStarting(f"API returned HTTP {response.status_code}")
            time.sleep(RETRY_PAUSE_SECONDS)
        if response.status_code >= 400:
            raise ApiError(f"API returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            return response.json()
        except ValueError as exc:
            raise ApiError("API returned a response that is not JSON") from exc

    def health(self) -> dict[str, Any]:
        """{"status": "ok", "model_version": ..., "mock": bool (optional)}."""
        return self._request("GET", "/health")

    def predict(self, record: dict[str, Any]) -> Prediction:
        """Score one customer record (profile and behaviour columns, no churn label)."""
        payload = self._request(
            "POST", "/predict", wait=WAKE_UP_SECONDS, json={"records": [record]}
        )
        results = payload.get("results") if isinstance(payload, dict) else payload
        if not isinstance(results, list) or len(results) != 1:
            raise ApiError("API must return exactly one result for one record")
        return Prediction.from_payload(results[0])

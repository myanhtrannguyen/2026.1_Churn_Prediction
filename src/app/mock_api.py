"""Local stand-in for the prediction API, used until Members 3 and 4 deploy the real one.

    python src/app/mock_api.py --port 8000

Returns contract-shaped responses with a transparent heuristic score. It is NOT a trained
model; `model_version` and `/health` both say "mock" so nothing can be mistaken for real results.
"""

from __future__ import annotations

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_VERSION = "mock-heuristic-v0"
BAND_CUTS = (0.2067, 0.3662)  # same band edges as models/classification metadata
THRESHOLD = BAND_CUTS[1]
PROFILE_FIELDS = ("age", "products_number", "active_member", "country", "balance")


def mock_score(record: dict) -> float:
    """Heuristic churn probability from the EDA patterns (age, products, activity, Germany)."""
    z = -2.2
    z += 0.06 * (float(record["age"]) - 38)
    z += {1: 0.6, 2: -1.1, 3: 2.0, 4: 3.0}.get(int(record["products_number"]), 0.0)
    z += 0.0 if int(record["active_member"]) else 0.6
    z += 0.7 if record["country"] == "Germany" else 0.0
    return 1 / (1 + math.exp(-z))


def mock_persona(record: dict) -> tuple[int, str]:
    """Placeholder segments from simulated activity; real personas come from Member 4."""
    logins = float(record.get("logins_3m", 0) or 0)
    if logins >= 45:
        return 0, "Mock: Digital enthusiast"
    if logins >= 20:
        return 1, "Mock: Steady everyday user"
    return 2, "Mock: Low-touch customer"


def risk_band(p: float) -> str:
    return "high" if p >= BAND_CUTS[1] else "medium" if p >= BAND_CUTS[0] else "low"


def score_record(record: dict) -> dict:
    missing = [f for f in PROFILE_FIELDS if f not in record]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    p = round(mock_score(record), 6)
    segment, persona = mock_persona(record)
    return {
        "customer_id": record.get("customer_id"),
        "churn_probability": p,
        "predicted_churn": p >= THRESHOLD,
        "risk_band": risk_band(p),
        "threshold": THRESHOLD,
        "model_version": MODEL_VERSION,
        "segment": segment,
        "persona": persona,
        "suggested_action": None,
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "model_version": MODEL_VERSION, "mock": True})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, {"detail": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            records = json.loads(self.rfile.read(length))["records"]
            self._send(200, {"results": [score_record(r) for r in records]})
        except (ValueError, KeyError, TypeError) as exc:
            self._send(422, {"detail": str(exc)})

    def log_message(self, *args):  # keep the console quiet
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    port = parser.parse_args().port
    print(f"Mock prediction API on http://127.0.0.1:{port} (not a real model)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()

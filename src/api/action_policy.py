"""Retention action for a customer, chosen by persona and risk band.

The nine actions are in models/segmentation/action_policy.json, so the business text can change
without a code change or a new model.
"""

from __future__ import annotations

import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[2] / "models" / "segmentation" / "action_policy.json"


def load_policy(path: Path = POLICY_PATH) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))["actions"]


def action_for(policy: dict[str, dict[str, str]], segment: int, risk_band: str) -> str:
    return policy[str(segment)][risk_band]

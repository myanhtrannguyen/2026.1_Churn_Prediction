import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from analytics.data_loading import load_raw
from app import api_client, lookup, mock_api
from app.api_client import (
    ApiError,
    ApiStarting,
    ApiUnavailable,
    Prediction,
    PredictionClient,
    resolve_base_url,
)

APP = Path(__file__).resolve().parents[2] / "src" / "app" / "streamlit_app.py"
GOOD = {
    "customer_id": 1,
    "churn_probability": 0.5,
    "predicted_churn": True,
    "risk_band": "high",
    "threshold": 0.37,
    "model_version": "v",
    "segment": 2,
    "persona": "P",
    "suggested_action": None,
}


@pytest.fixture(scope="module")
def customers():
    return lookup.load_customers()


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), mock_api.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


# ---------------------------------------------------------------- Prediction contract
def test_prediction_parses_contract_payload():
    p = Prediction.from_payload(GOOD)
    assert p.risk_band == "high" and p.persona == "P" and p.suggested_action is None


@pytest.mark.parametrize(
    "change",
    [{"risk_band": "extreme"}, {"churn_probability": 1.5}, {"churn_probability": -0.1}],
)
def test_prediction_rejects_invalid_values(change):
    with pytest.raises(ApiError):
        Prediction.from_payload({**GOOD, **change})


def test_prediction_requires_contract_fields():
    bad = {k: v for k, v in GOOD.items() if k != "threshold"}
    with pytest.raises(ApiError, match="threshold"):
        Prediction.from_payload(bad)


def test_resolve_base_url_precedence(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    assert resolve_base_url({"API_BASE_URL": "https://x.test/"}) == "https://x.test"
    monkeypatch.setenv("API_BASE_URL", "https://env.test")
    assert resolve_base_url({"API_BASE_URL": "https://x.test"}) == "https://env.test"
    monkeypatch.delenv("API_BASE_URL")
    assert resolve_base_url(None).startswith("http://127.0.0.1")


# ---------------------------------------------------------------- client error handling
def test_client_unreachable_raises_unavailable():
    with pytest.raises(ApiUnavailable):
        PredictionClient("http://127.0.0.1:9", timeout=1).predict({})


def test_client_timeout_raises_unavailable(monkeypatch):
    def boom(*a, **k):
        raise requests.exceptions.Timeout

    monkeypatch.setattr(requests, "request", boom)
    with pytest.raises(ApiUnavailable):
        PredictionClient().health()


def test_client_http_error_and_bad_json(monkeypatch):
    class R:
        def __init__(self, status, json_ok=True):
            self.status_code, self.text, self._ok = status, "oops", json_ok

        def json(self):
            if not self._ok:
                raise ValueError
            return {}

    monkeypatch.setattr(requests, "request", lambda *a, **k: R(500))
    with pytest.raises(ApiError, match="500"):
        PredictionClient().health()
    monkeypatch.setattr(requests, "request", lambda *a, **k: R(200, json_ok=False))
    with pytest.raises(ApiError, match="not JSON"):
        PredictionClient().health()


class _Reply:
    def __init__(self, status, body=None):
        self.status_code, self.text, self._body = status, "", body

    def json(self):
        return self._body


def test_lookup_waits_while_the_service_starts(monkeypatch):
    replies = [_Reply(503), _Reply(502), _Reply(200, {"results": [GOOD]})]
    pauses = []
    monkeypatch.setattr(requests, "request", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(api_client.time, "sleep", pauses.append)
    assert PredictionClient().predict({}).customer_id == 1
    assert len(pauses) == 2


def test_status_check_does_not_wait(monkeypatch):
    calls = []

    def reply(*args, timeout, **kwargs):
        calls.append(timeout)
        return _Reply(503)

    monkeypatch.setattr(requests, "request", reply)
    with pytest.raises(ApiStarting):
        PredictionClient(timeout=3).health()
    assert calls == [3]


def test_lookup_gives_up_after_the_waiting_time(monkeypatch):
    clock = iter(range(0, 10_000, 20))
    monkeypatch.setattr(requests, "request", lambda *a, **k: _Reply(503))
    monkeypatch.setattr(api_client.time, "sleep", lambda s: None)
    monkeypatch.setattr(api_client.time, "monotonic", lambda: next(clock))
    with pytest.raises(ApiStarting):
        PredictionClient().predict({})


def test_client_accepts_bare_list_response(monkeypatch):
    class R:
        status_code, text = 200, ""

        def json(self):
            return [GOOD]

    monkeypatch.setattr(requests, "request", lambda *a, **k: R())
    assert PredictionClient().predict({}).customer_id == 1


# ---------------------------------------------------------------- mock API over HTTP
def test_mock_api_round_trip(server, customers):
    client = PredictionClient(server)
    assert client.health()["mock"] is True
    row = lookup.find_customer(customers, int(customers.index[0]))
    p = client.predict(lookup.build_record(row))
    assert p.customer_id == row["customer_id"] and 0 <= p.churn_probability <= 1
    assert p.model_version.startswith("mock") and p.persona.startswith("Mock")


def test_mock_api_rejects_incomplete_record(server):
    with pytest.raises(ApiError, match="422"):
        PredictionClient(server).predict({"age": 40})


def test_mock_score_follows_eda_direction():
    base = {"age": 35, "products_number": 2, "active_member": 1, "country": "France"}
    risky = {"age": 55, "products_number": 1, "active_member": 0, "country": "Germany"}
    assert mock_api.mock_score(risky) > mock_api.mock_score(base)
    assert mock_api.risk_band(0.05) == "low" and mock_api.risk_band(0.15) == "medium"
    assert mock_api.risk_band(0.5) == "high"


# ---------------------------------------------------------------- lookup logic
def test_parse_customer_id():
    assert lookup.parse_customer_id(" 15,634,602 ") == 15634602
    for bad in ("", "abc", "-5", "0", "12.5"):
        with pytest.raises(ValueError):
            lookup.parse_customer_id(bad)


def test_find_customer_unknown(customers):
    with pytest.raises(lookup.CustomerNotFound):
        lookup.find_customer(customers, 1)


def test_build_record_is_json_safe_and_has_no_label(customers):
    import json

    blank = customers[customers["recency_days"].isna()].iloc[0]
    record = lookup.build_record(blank)
    json.dumps(record)  # must not raise (no numpy types, no NaN)
    assert record["recency_days"] is None and "churn" not in record
    assert set(record) == set(lookup.RECORD_COLUMNS)


def test_value_context_matches_kpi_doc_example():
    row = pd.Series({"balance": 100_000.0, "products_number": 2})
    v = lookup.value_context(row, probability=0.30, churn=0.2037)
    assert round(v.clv_eur) == 5978 and round(v.break_even_probability, 3) == 0.233
    assert v.worth_contacting
    assert not lookup.value_context(row, probability=0.10, churn=0.2037).worth_contacting


def _pred(band, action=None):
    return Prediction.from_payload({**GOOD, "risk_band": band, "suggested_action": action})


def test_choose_action_rules():
    worth = lookup.ValueContext(5000, 400, 0.2, True)
    not_worth = lookup.ValueContext(80, 11, 0.42, False)
    assert lookup.choose_action(_pred("high"), worth)[0] == lookup.GENERIC_ACTIONS["high"]
    assert lookup.choose_action(_pred("high"), not_worth)[0] == lookup.LOW_VALUE_HIGH_RISK
    assert lookup.choose_action(_pred("low"), worth)[0] == lookup.GENERIC_ACTIONS["low"]
    text, source = lookup.choose_action(_pred("medium", "Offer X"), not_worth)
    assert text == "Offer X" and source.startswith("Retention policy")
    # A personal offer is replaced only when the risk is high and the offer does not pay off.
    assert lookup.choose_action(_pred("high", "Offer X"), worth)[0] == "Offer X"
    assert (
        lookup.choose_action(_pred("high", "Offer X"), not_worth)[0] == lookup.LOW_VALUE_HIGH_RISK
    )


def test_cost_check_agrees_with_the_strategy_tables(customers):
    """The app and reports/strategy must count the same high-risk customers as not worth an offer."""
    from analytics import strategy

    high = strategy.scored_test_customers().query("risk_band == 'high'").set_index("customer_id")
    churn = lookup.overall_churn_rate()
    skipped = sum(
        not lookup.value_context(customers.loc[i], score, churn).worth_contacting
        for i, score in high["score"].items()
    )
    assert skipped == (high["score"] < high["break_even"]).sum() == 107


def test_behaviour_summary_handles_missing_recency(customers):
    blank = customers[customers["recency_days"].isna()].iloc[0]
    assert lookup.behaviour_summary(blank)["Last transaction"] == "none in 6 months"


# ---------------------------------------------------------------- the Streamlit page itself
def _run(base_url: str, text: str) -> AppTest:
    import os

    os.environ["API_BASE_URL"] = base_url
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.text_input[0].set_value(text)
    at.button[0].click().run()
    return at


def _html(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_page_valid_customer_shows_risk_and_action(server, customers):
    at = _run(server, str(customers.index[0]))
    page = _html(at)
    assert not at.exception
    assert "Customer lookup" in page and "Recommended action" in page
    assert "How this customer compares" in page and "Similar customers" in page
    assert any(label in page for label in ("Low risk", "Medium risk", "High risk"))
    assert "MOCK API" in page and "Kaggle" in page and "Simulated" in page


def test_page_unknown_and_invalid_ids_show_friendly_message(server):
    for text, expect in (("1", "No customer"), ("abc", "made of digits")):
        at = _run(server, text)
        assert not at.exception and expect in _html(at)
        assert "Recommended action" not in _html(at)


def test_page_api_down_shows_error_but_keeps_profile(customers):
    at = _run("http://127.0.0.1:9", str(customers.index[0]))
    page = _html(at)
    assert not at.exception
    assert "not reachable" in page and "Profile" in page
    assert "Recommended action" not in page


# ---------------------------------------------------------------- HTML components
def _row(customers):
    return customers.iloc[0]


def test_components_escape_api_text(customers):
    from app import components as ui

    evil = Prediction.from_payload({**GOOD, "persona": "<script>alert(1)</script>"})
    v = lookup.ValueContext(5000, 400, 0.2, True)
    peers = {"rate": 0.2, "n": 500, "description": "<i>x</i>", "age_band": "30-39"}
    page = ui.hero(1, _row(customers), evil, "<img src=x>", "<b>api</b>") + ui.facts(evil, v, peers)
    assert "<script>" not in page and "<img" not in page and "<b>" not in page and "<i>" not in page
    assert "&lt;script&gt;" in page


def test_components_have_no_multiline_html(customers):
    from app import components as ui

    p = Prediction.from_payload(GOOD)
    v = lookup.ValueContext(5000, 400, 0.2, True)
    peers = {"rate": 0.2, "n": 500, "description": "same age band", "age_band": "30-39"}
    rows = lookup.comparisons(_row(customers), customers)
    parts = (
        ui.hero(1, _row(customers), p, "act", "src"),
        ui.facts(p, v, peers),
        ui.comparison(rows),
        ui.details([("a", "b")], [("c", "d")]),
        ui.topbar({"ok": True}),
    )
    for fragment in parts:
        assert "\n" not in fragment  # multi-line HTML can render as a code block in markdown


def test_gauge_encodes_probability_and_threshold():
    from app import components as ui

    svg = ui.gauge(Prediction.from_payload({**GOOD, "churn_probability": 0.25, "threshold": 0.5}))
    assert "stroke-dasharray='25.00 100'" in svg and "25%" in svg
    # threshold 0.5 is the top of the arc: tick x equals the arc centre (110)
    assert "x1='110.0'" in svg and "x2='110.0'" in svg


def test_gauge_clamps_out_of_range_values():
    from app import components as ui

    svg = ui.gauge(Prediction.from_payload({**GOOD, "churn_probability": 1.0, "threshold": 0.0}))
    assert "stroke-dasharray='100.00 100'" in svg


def test_facts_pending_when_no_persona():
    from app import components as ui

    v = lookup.ValueContext(5000, 400, 0.2, True)
    peers = {"rate": 0.2, "n": 500, "description": "same age band", "age_band": "30-39"}
    out = ui.facts(Prediction.from_payload({**GOOD, "persona": None}), v, peers)
    assert "Pending" in out and "Worth contacting" in out


def test_topbar_states():
    from app import components as ui

    assert "unreachable" in ui.topbar({"ok": False}) and "rd-dot bad" in ui.topbar({"ok": False})
    assert "is starting" in ui.topbar({"ok": False, "starting": True})
    mock = ui.topbar({"ok": True, "mock": True})
    assert "MOCK" in mock and "rd-dot warn" in mock
    assert "rd-dot ok" in ui.topbar({"ok": True, "model_version": "v1"})


def test_percentile_and_comparisons(customers):
    s = pd.Series([1, 2, 3, 4])
    assert lookup.percentile(s, 2) == 50 and lookup.percentile(s, 4) == 100
    rows = lookup.comparisons(_row(customers), customers)
    assert [r["label"] for r in rows][0] == "Age"
    assert all(0 < r["percentile"] <= 100 for r in rows)


def test_peer_churn_widens_small_groups():
    raw = load_raw()
    big = pd.Series({"age": 35, "products_number": 1, "country": "France"})
    peers = lookup.peer_churn(big, raw)
    assert peers["n"] >= 150 and 0 <= peers["rate"] <= 1
    assert peers["description"] == "same age band, product count and country"
    rare = pd.Series({"age": 35, "products_number": 4, "country": "France"})
    wide = lookup.peer_churn(rare, raw)
    assert wide["n"] >= 150 and wide["description"] == "same age band"


def test_days_ago_grammar(customers):
    one = customers[customers["recency_days"] == 1].iloc[0]
    assert lookup.behaviour_summary(one)["Last transaction"] == "1 day ago"

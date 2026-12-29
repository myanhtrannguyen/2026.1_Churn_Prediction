"""Bank staff lookup tool: customer ID -> churn risk, risk band, persona, suggested action.

    streamlit run src/app/streamlit_app.py

Model results come from the prediction API (API_BASE_URL). The churn label is never used here.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from analytics.data_loading import load_raw  # noqa: E402
from app import components as ui  # noqa: E402
from app import lookup  # noqa: E402
from app.api_client import (  # noqa: E402
    ApiError,
    ApiStarting,
    ApiUnavailable,
    PredictionClient,
    resolve_base_url,
)

st.set_page_config(page_title="Retention Desk", layout="wide", initial_sidebar_state="collapsed")


@st.cache_data(show_spinner=False)
def customers():
    return lookup.load_customers()


@st.cache_data(show_spinner=False)
def raw_data():
    return load_raw()


@st.cache_data(show_spinner=False)
def churn_rate() -> float:
    return lookup.overall_churn_rate()


@st.cache_data(ttl=30, show_spinner=False)
def api_status(base_url: str) -> dict:
    try:
        return {"ok": True, **PredictionClient(base_url, timeout=3).health()}
    except ApiStarting:
        return {"ok": False, "starting": True}
    except ApiError as exc:
        return {"ok": False, "error": str(exc)}


def html(fragment: str) -> None:
    st.markdown(fragment, unsafe_allow_html=True)


# Test customers with high, medium and low risk, and one whose offer would cost more than it saves.
EXAMPLE_IDS = (15744873, 15695492, 15575748, 15684181)

PROFILE_ITEMS = (
    ("Age", lambda r: f"{int(r['age'])}"),
    ("Country", lambda r: r["country"]),
    ("Gender", lambda r: r["gender"]),
    ("Tenure", lambda r: f"{int(r['tenure'])} years"),
    ("Products", lambda r: f"{int(r['products_number'])}"),
    ("Balance", lambda r: f"EUR {r['balance']:,.0f}"),
    ("Active member", lambda r: "Yes" if r["active_member"] else "No"),
    ("Credit card", lambda r: "Yes" if r["credit_card"] else "No"),
)


def details(row) -> str:
    profile = [(label, fn(row)) for label, fn in PROFILE_ITEMS]
    return ui.details(profile, lookup.behaviour_summary(row).items())


def show_result(customer_id, row, prediction) -> None:
    value = lookup.value_context(row, prediction.churn_probability, churn_rate())
    action, source = lookup.choose_action(prediction, value)
    html(
        ui.sheet(
            ui.hero(customer_id, row, prediction, action, source),
            ui.facts(prediction, value, lookup.peer_churn(row, raw_data())),
            ui.comparison(lookup.comparisons(row, customers())),
            details(row),
        )
    )


def main() -> None:
    html(ui.css())
    base_url = resolve_base_url(st.secrets)
    topbar = st.empty()
    status = api_status(base_url)
    topbar.markdown(ui.topbar(status), unsafe_allow_html=True)
    html(
        "<div class='rd-h1'>Customer lookup</div>"
        "<div class='rd-sub'>Check a customer's churn risk and the recommended retention action.</div>"
    )

    data = customers()
    with st.form("lookup", border=False):
        field, button = st.columns([4, 1], vertical_alignment="bottom")
        text = field.text_input("Customer ID", placeholder=f"For example {EXAMPLE_IDS[0]}")
        submitted = button.form_submit_button("Look up")
    html(f"<div class='rd-hint'>Sample IDs: {', '.join(str(i) for i in EXAMPLE_IDS)}</div>")

    if submitted:
        try:
            customer_id = lookup.parse_customer_id(text)
            row = lookup.find_customer(data, customer_id)
        except lookup.CustomerNotFound as exc:
            html(ui.alert(f"{exc} Check the ID and try again.", "warn"))
        except ValueError as exc:
            html(ui.alert(str(exc), "warn"))
        else:
            try:
                message = (
                    "Scoring customer"
                    if status["ok"]
                    else "The prediction service is waking up. This can take about a minute."
                )
                with st.spinner(message):
                    prediction = PredictionClient(base_url).predict(lookup.build_record(row))
            except ApiUnavailable:
                html(
                    ui.alert(
                        "The prediction service is not reachable. Profile details are shown below; "
                        "try again shortly or contact the analytics team."
                    )
                    + ui.sheet(details(row))
                )
            except ApiError as exc:
                html(
                    ui.alert(f"The prediction service returned an unusable answer: {exc}")
                    + ui.sheet(details(row))
                )
            else:
                if not status["ok"]:  # it has answered now, so refresh the status line
                    api_status.clear()
                    topbar.markdown(ui.topbar(api_status(base_url)), unsafe_allow_html=True)
                show_result(customer_id, row, prediction)

    html(
        "<div class='rd-foot'>Profile data: Kaggle Bank Customer Churn dataset. Behaviour data: simulated. "
        "Value figures are estimates based on business assumptions (docs/business/kpi_definitions.md).</div>"
    )


main()

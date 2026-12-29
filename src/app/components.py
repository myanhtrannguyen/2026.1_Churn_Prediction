"""HTML fragments for the staff lookup page. Pure functions so they can be unit tested.

Fragments are single-line (no indentation or blank lines) because Streamlit's markdown renderer
would otherwise treat indented HTML as a code block. Every dynamic string is escaped.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

from analytics.config import BAND_ICONS
from app.api_client import Prediction
from app.lookup import ValueContext

CSS_PATH = Path(__file__).with_name("style.css")
BAND_LABEL = {"low": "Low risk", "medium": "Medium risk", "high": "High risk"}
GAUGE_COLOR = {"low": "#12A150", "medium": "#F59E0B", "high": "#E5484D"}


def css() -> str:
    return f"<style>{CSS_PATH.read_text()}</style>"


def topbar(status: dict) -> str:
    if status.get("starting"):
        state, text = "warn", "Prediction service is starting"
    elif not status.get("ok"):
        state, text = "bad", "Prediction service unreachable"
    elif status.get("mock"):
        version = status.get("model_version", "")
        state, text = "warn", f"MOCK API, heuristic scores · {version}"
    else:
        state, text = "ok", f"Model {status.get('model_version', 'unknown')}"
    return (
        "<div class='rd-topbar'><div class='rd-brand'>Retention Desk</div>"
        f"<div class='rd-status'><span class='rd-dot {state}'></span>{escape(text)}</div></div>"
    )


def pill(text: str, kind: str, icon: str = "") -> str:
    prefix = f"{escape(icon)} " if icon else ""
    return f"<span class='rd-pill {kind}'>{prefix}{escape(text)}</span>"


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def gauge(p: Prediction) -> str:
    """Semicircle gauge: filled arc = churn probability, dark tick = model threshold."""
    cx, cy, r = 110, 105, 86
    prob, thr = _clamp01(p.churn_probability), _clamp01(p.threshold)
    angle = math.pi * (1 - thr)
    x1, y1 = cx + (r - 12) * math.cos(angle), cy - (r - 12) * math.sin(angle)
    x2, y2 = cx + (r + 12) * math.cos(angle), cy - (r + 12) * math.sin(angle)
    arc = f"M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}"
    return (
        "<svg viewBox='0 0 220 124' class='rd-gauge' role='img' "
        f"aria-label='Churn probability {prob:.1%}, threshold {thr:.1%}'>"
        f"<path d='{arc}' fill='none' stroke='#C9DEF8' stroke-width='14' stroke-linecap='round'/>"
        f"<path d='{arc}' fill='none' stroke='{GAUGE_COLOR[p.risk_band]}' stroke-width='14' "
        f"stroke-linecap='round' pathLength='100' stroke-dasharray='{prob * 100:.2f} 100'/>"
        f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='#0A2A5E' stroke-width='3'/>"
        f"<text x='{cx}' y='{cy - 18}' text-anchor='middle' class='g-num'>{prob:.0%}</text>"
        f"<text x='{cx}' y='{cy + 2}' text-anchor='middle' class='g-cap'>chance of churn</text></svg>"
    )


def hero(customer_id: int, row, p: Prediction, action: str, source: str) -> str:
    facts_line = "".join(
        f"<span>{escape(str(t))}</span>"
        for t in (
            f"{int(row['age'])} years old",
            row["country"],
            row["gender"],
            f"{int(row['products_number'])} product{'s' if int(row['products_number']) != 1 else ''}",
            f"{int(row['tenure'])} yr tenure",
        )
    )
    flagged = "Above" if p.predicted_churn else "Below"
    return (
        "<div class='rd-hero'><div class='rd-hero-l'>"
        f"<div class='rd-eyebrow'>Customer</div><div class='rd-id'>{customer_id}</div>"
        f"<div class='rd-meta'>{facts_line}</div>"
        f"<div class='rd-eyebrow' style='margin-top:26px'>Recommended action</div>"
        f"<div class='rd-rec {p.risk_band}'>{escape(action)}</div>"
        f"<div class='rd-src'>Source: {escape(source)}</div></div>"
        f"<div class='rd-hero-r'>{gauge(p)}"
        f"{pill(BAND_LABEL[p.risk_band], p.risk_band, BAND_ICONS[p.risk_band])}"
        f"<div class='rd-src' style='margin-top:8px'>{flagged} the model threshold of {p.threshold:.1%}"
        "<br>(dark tick on the gauge)</div></div></div>"
    )


def facts(p: Prediction, v: ValueContext, peers: dict) -> str:
    seg = (
        f"<div class='rd-fact-v'>{escape(p.persona)}</div><div class='rd-src'>Behavioural segment</div>"
        if p.persona
        else "<div class='rd-fact-v muted'>Pending</div><div class='rd-src'>Segmentation model not connected yet</div>"
    )
    verdict = "Worth contacting" if v.worth_contacting else "Not worth the cost"
    return (
        "<div class='rd-facts'>"
        "<div><div class='rd-eyebrow'>Segment</div>" + seg + "</div>"
        f"<div><div class='rd-eyebrow'>Estimated value</div><div class='rd-fact-v'>EUR {v.clv_eur:,.0f}</div>"
        f"<div class='rd-src'>{verdict}: break-even risk {v.break_even_probability:.0%}, "
        f"contact cost EUR {v.contact_cost_eur:,.0f}. Based on assumptions.</div></div>"
        f"<div><div class='rd-eyebrow'>Similar customers</div><div class='rd-fact-v'>{peers['rate']:.0%} churned</div>"
        f"<div class='rd-src'>{peers['n']:,} customers with the {escape(peers['description'])} "
        f"({escape(peers['age_band'])}). Observed.</div></div></div>"
    )


def comparison(rows: list[dict]) -> str:
    items = ""
    for r in rows:
        pct = _clamp01(r["percentile"] / 100) * 100
        items += (
            f"<div class='rd-cmp-row'><span class='l'>{escape(r['label'])}</span>"
            f"<span class='t'><i class='mid'></i><i class='dot' style='left:{pct:.1f}%'></i></span>"
            f"<span class='v'>{escape(r['value'])}<small>{r['percentile']:.0f}th pct.</small></span></div>"
        )
    return (
        "<div class='rd-section'><div class='rd-eyebrow'>How this customer compares</div>"
        "<div class='rd-src' style='margin:2px 0 8px'>Position among all customers; the grey tick is the median.</div>"
        f"{items}</div>"
    )


def details(profile_items, behaviour_items) -> str:
    def block(title: str, tag: str, kind: str, items) -> str:
        rows = "".join(f"<dt>{escape(str(k))}</dt><dd>{escape(str(v))}</dd>" for k, v in items)
        return (
            f"<div><div class='rd-eyebrow'>{escape(title)}<span class='rd-tag {kind}'>{escape(tag)}</span></div>"
            f"<dl class='rd-rows'>{rows}</dl></div>"
        )

    return (
        "<div class='rd-section rd-two'>"
        + block("Profile", "Kaggle", "obs", profile_items)
        + block("Behaviour", "Simulated", "sim", behaviour_items)
        + "</div>"
    )


def alert(text: str, kind: str = "bad") -> str:
    cls = "rd-alert warn" if kind == "warn" else "rd-alert"
    return f"<div class='{cls}'>{escape(text)}</div>"


def sheet(*parts: str) -> str:
    return f"<div class='rd-sheet'>{''.join(parts)}</div>"

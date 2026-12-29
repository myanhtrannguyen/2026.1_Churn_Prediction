# Business threshold selection & sensitivity analysis

Replaces the statistical max-F1 placeholder (`0.3662`) with the retention-economics
operating threshold defined by Member 2 (`src/analytics/config.py`, `src/analytics/kpi.py`,
`docs/business/kpi_definitions.md`).

## Setup (zero leakage)

- **Model:** `churn-xgb-profile-v1` (raw XGBoost, verified calibrated in `calibration.md`).
- **CLV retention churn rate:** training-set churn rate (`20.6719%`),
  so validation and test labels never enter CLV. (Using overall Kaggle churn 20.37% gives the
  exact same validation-optimal threshold `0.20` on the 0.01 grid.)
- **Threshold selection:** `validation` split only (n = 1,600, 331 churners), maximizing
  expected net retention value over Member 2's 0.01 probability grid (`kpi.threshold_curve`
  and `kpi.optimal_threshold`).
- **Held-out evaluation:** locked thresholds evaluated once on `test` (n = 2,000, 383 churners).

## Base-case threshold & risk bands

- **Selected business threshold (base case):** **`0.20`** (vs max-F1 placeholder `0.3662`).
- **Updated risk bands:** `low` `< 0.10` | `medium` `0.10–0.20` | `high` `>= 0.20` (flagged for retention action).
  Because the business threshold (`0.20`) sits just below the training base rate (`0.207`),
  the low/medium cut-off moves to half the threshold (`0.10`) so `medium` remains a meaningful
  watchlist tier instead of collapsing.

Test-set customer distribution across the updated risk bands (n = 2,000):

| risk band | score range | test customers | share | observed churn | mean pred | mean CLV (EUR) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| low | [0.00, 0.10] | 1,071 | 53.5% | 4.4% | 4.1% | 3,717 |
| medium | [0.10, 0.20] | 325 | 16.2% | 13.5% | 14.2% | 5,656 |
| high | [0.20, 1.00] | 604 | 30.2% | 48.3% | 52.0% | 5,354 |

## Policy comparison on held-out test (base assumptions, n = 2,000)

| policy | threshold | flagged | flagged % | precision | recall | F1 | cost (EUR) | saved CLV (EUR) | net value (EUR) | ROI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Contact nobody | 1.00 | 0 | 0.0% | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0.00x |
| Contact everyone | 0.00 | 2,000 | 100.0% | 0.192 | 1.000 | 0.321 | 637,182 | 605,113 | -32,069 | -0.05x |
| Max-F1 placeholder (val) | 0.3662 | 378 | 18.9% | 0.653 | 0.645 | 0.649 | 141,686 | 390,906 | 249,221 | 1.76x |
| Business global (val, base) | 0.20 | 604 | 30.2% | 0.483 | 0.762 | 0.592 | 227,047 | 454,032 | 226,984 | 1.00x |
| Business global, 20% capacity cap (val) | 0.33 | 415 | 20.8% | 0.614 | 0.666 | 0.639 | 155,308 | 398,369 | 243,062 | 1.57x |
| Per-customer break-even (p >= break_even_i) | per-customer | 497 | 24.9% | 0.535 | 0.695 | 0.605 | 204,165 | 435,333 | 231,168 | 1.13x |

Paired bootstrap 95% CIs on held-out test net value (2,000 resamples, base assumptions):

- **Business global (`0.20`) vs Max-F1 (`0.3662`):** `-22,236 EUR` `[-42,692, -1,809]` (excludes 0).
- **Per-customer break-even (`p >= break_even_i`) vs Business global (`0.20`):** `+4,184 EUR` `[-7,080, +14,667]` (includes 0).

Key operational takeaway: on validation, the net-value curve is **very flat** across `0.18–0.36`
(EUR 219k–228k, <4% variation), while campaign spend drops 35% and ROI climbs from `1.29x` to
`1.91x`. On held-out test—where observed churn is 1.54 pp lower (`19.15%` vs `20.69%`) and
customers in `[0.20, 0.35)` churn at `20.5%`, just below the `23.3%` break-even—the aggressive
unconstrained `0.20` cut-off earns less net value (`EUR 227k`, ROI `1.00x`) than the 20%
capacity-capped cut-off (`0.33`, `EUR 243k`, ROI `1.57x`) or max-F1 (`0.366`, `EUR 249k`,
ROI `1.76x`). Meanwhile, applying Member 2's per-customer break-even filter (`p >= break_even_i`)
skips zero-balance low-CLV accounts in the 20%–42% band, cutting spend by EUR 23k and lifting
ROI to `1.13x`. This reinforces two operational recommendations: (1) use `0.20` as the base
alert threshold from Member 2's economics while letting the Streamlit tool apply each customer's
individual `worth_contacting` check, and (2) if call-centre capacity is limited (~20%), operate
near the upper edge of the flat plateau (`0.33`) for higher ROI and downside protection.

## Sensitivity analysis (thresholds selected on validation, evaluated on test)

### Joint assumption scenarios (`low` / `base` / `high`)

| case | val t* | val net (EUR) | test flagged % | test cost (EUR) | test net (EUR) | test ROI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 0.36 | 36,854 | 19.1% | 36,149 | 40,834 | 1.13x |
| base | 0.20 | 228,015 | 30.2% | 227,047 | 226,984 | 1.00x |
| high | 0.15 | 596,091 | 36.4% | 624,119 | 568,794 | 0.91x |

### One-at-a-time sensitivity (base = `0.20`)

| assumption | low value -> val t* | high value -> val t* | test net at low t* (EUR) | test net at high t* (EUR) |
| --- | --- | --- | ---: | ---: |
| Net interest margin (1%-3%) | 0.01 → **0.20** | 0.03 → **0.20** | 115,400 | 338,569 |
| Fee per product (EUR 15-50) | 15.0 → **0.20** | 50.0 → **0.20** | 223,567 | 231,541 |
| CLV horizon (3-7 yrs) | 3.0 → **0.36** | 7.0 → **0.15** | 160,042 | 268,655 |
| Discount rate (8%-12%) | 0.08 → **0.15** | 0.12 → **0.20** | 224,431 | 216,001 |
| Fixed contact cost (EUR 2-10) | 2.0 → **0.19** | 10.0 → **0.20** | 233,004 | 223,964 |
| Offer cost share (10%-30%) | 0.1 → **0.08** | 0.3 → **0.36** | 337,231 | 176,687 |
| Offer success rate (15%-45%) | 0.15 → **0.41** | 0.45 → **0.09** | 59,592 | 424,308 |

Consistent with Member 2's `kpi_definitions.md`, the optimal threshold is driven almost
entirely by **offer success rate** (`0.09–0.41`) and **offer cost share** (`0.08–0.36`),
and moderately by **CLV horizon** (`0.15–0.36`). Net interest margin, product fees, and
fixed contact cost barely move `t*`. Before a live campaign, the bank should run a
randomized control-group A/B test to measure true offer success rate and incentive cost.

Figure: `reports/classification/figures/threshold_economics.png`.

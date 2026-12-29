# Retention decision and KPI definitions

Owner: Member 2 (Data Analyst and Business Reporting). Code: [`src/analytics/kpi.py`](../../src/analytics/kpi.py).
All assumption values live in [`src/analytics/config.py`](../../src/analytics/config.py); this document and the code share them.

Status tags used throughout:

- **Observed**: measured in the Kaggle data.
- **Derived**: computed from observed values with a stated formula.
- **Estimated**: a business assumption that is not in the data. These values change with the bank's economics.

## 1. The retention decision

| Item | Definition |
|---|---|
| Decision maker | Retention staff at the digital bank (call centre and in-app retention team) |
| Question | Which customers do we contact this period with a retention offer? |
| Cadence | Monthly scoring run; staff can also look up one customer at a time in the Streamlit tool |
| Inputs | Churn probability from the prediction API, estimated customer value, persona from segmentation |
| Actions | Contact with an offer (fee waiver, rate bonus, product bundle), or do nothing. The offer type depends on the persona (Member 4) |
| Constraint | Every contact costs money and attention, so only contact customers where it pays off |

**Decision rule.** Contact a customer when

```
P(churn) x offer_success_rate x CLV  >  contact_cost + offer_cost_share x annual_margin
```

Equivalently, contact when `P(churn)` is above the customer's **break-even probability**:

```
break_even = (contact_cost + offer_cost_share x annual_margin) / (offer_success_rate x CLV)
```

For valuable customers this tends to a constant of `offer_cost_share / (offer_success_rate x lifetime_factor)`. Under base assumptions that is about 23%, and it is higher for low-value customers (see section 5). The model uses one threshold for everybody, **0.20**, which gave the highest net value on the validation customers ([threshold analysis](../../reports/classification/threshold_analysis.md)). The app then checks each customer's own break-even probability before it recommends a personal offer.

## 2. KPI table

| KPI | Formula | Unit | Source | Status |
|---|---|---|---|---|
| Churn rate | `customers with churn = 1 / all customers` | share | Kaggle `churn` | Observed: **20.37%** (2,037 / 10,000) |
| Segment churn rate | Churn rate within a group, with a 95% Wilson interval and group size n | share | Kaggle `churn` and profile columns | Derived |
| Annual margin | `balance x net_interest_margin + products_number x fee_per_product` | EUR per year | Kaggle `balance`, `products_number`; assumptions | Estimated (the Kaggle data has no revenue) |
| Customer lifetime value (CLV) | `annual_margin x sum over t = 0..H-1 of ((1 - churn) / (1 + discount))^t` | EUR | Annual margin, churn rate, assumptions | Estimated |
| Retention cost per contact | `contact_cost + offer_cost_share x annual_margin` | EUR per contacted customer | Assumptions | Estimated |
| Break-even churn probability | `cost / (offer_success_rate x CLV)` | probability | CLV and cost | Derived from estimates |
| Flagged share | Share of customers at or above the operating threshold | share | Model score | Derived |
| Precision, recall | On held-out labels at the operating threshold | share | Model score, Kaggle `churn` | Derived |
| Saved CLV | `offer_success_rate x sum of CLV over contacted true churners` | EUR | Labels, CLV | Estimated (expected value, not a simulation) |
| Campaign cost | `sum of retention cost over contacted customers` | EUR | Assumptions | Estimated |
| Net value | `saved CLV - campaign cost` | EUR | | Estimated |
| ROI | `net value / campaign cost` | ratio | | Estimated |

The CLV retention term uses the overall churn rate (20.37%) in the exploration. The model's threshold, the strategy tables and the app use the churn rate of the training customers (20.67%), so that no test labels are used. The Kaggle label's observation window is unconfirmed, so this treats the label as a 12-month outcome. If the window is different, the lifetime factor changes.

## 3. Assumptions (all Estimated)

| Input | Low | Base | High | Unit | Evidence status |
|---|---:|---:|---:|---|---|
| Net interest margin | 1.0% | 2.0% | 3.0% | share of balance per year | ECB range [S1]; our 2% base is above the euro-area average of 1.53% |
| Fee per product | 15 | 30 | 50 | EUR per product per year | Team estimate |
| Horizon | 3 | 5 | 7 | years | Horizon is a modelling choice [S5]; 3/5/7 is our choice |
| Discount rate | 8% | 10% | 12% | per year | Consistent with bank return on equity of 9.5% [S2] |
| Contact cost | 2 | 5 | 10 | EUR per contact | Vendor benchmark of 15-30 USD per banking contact [S3]; ours is lower (SMS/app-first contact) |
| Offer cost share | 10% | 20% | 30% | share of one year of margin | Team estimate |
| Offer success rate | 15% | 30% | 45% | share of would-be churners saved | Team estimate; a related case study is in [S4] |

**Why these values.**

- **Fee per product, 15 / 30 / 50 EUR.** A digital bank earns small fees on current accounts and cards. 30 EUR is a round mid-point for a basic account or card, with half and about 1.7 times that as the low and high cases. It matters little: it moves the median break-even probability by less than 0.1 percentage points (section 5).
- **Offer cost share, 10 / 20 / 30% of one year's margin.** A retention incentive (fee waiver, rate bonus) should cost a minority of what the customer earns in a year, otherwise saving the customer is not worth it. 20% is the mid-point of 10-30%, so a customer saved for five years returns several times the incentive.
- **Offer success rate, 15 / 30 / 45%.** A contact only saves some of the customers who would have left; many have already decided and others would have stayed anyway. 30% is a middle case between a cautious 15% and an optimistic 45%. This is the least certain input and should be replaced by the result of an A/B test.
- **Contact cost, 2 / 5 / 10 EUR.** An SMS or in-app message costs cents, a short agent call a few euros; 5 EUR is a blend of the two, and 10 EUR covers a mostly phone-based campaign (see [S3]).
- **Horizon, 3 / 5 / 7 years.** Long enough for a current-account relationship to pay back an incentive, short enough not to count margin the bank cannot plan for. The literature gives no standard value [S5].
- **Net interest margin and discount rate.** Anchored to ECB figures, see below.

"Low" and "high" refer to the number, not to a favourable outcome. Each sensitivity case moves all inputs together, so the range is a stress test, not a confidence interval. These values are not calibrated to any real bank. Quote them as assumptions.

### Sources and cross-check

Checked 2026-12-13 by opening each page. Only figures read on the page itself are quoted.

**Sources**
- **Net interest margin.** [S1] ECB press release of 6 August 2025: "While the aggregated net interest margin remained stable during 2024, in the first quarter of 2025 it decreased to 1.53%." Country range: "from 0.90% in France to 3.37% in Slovenia in the first quarter of 2025". Our 1-3% range covers this spread. The 2% base is above the euro-area average, so the base case is mildly optimistic. These are whole-balance-sheet margins of banks supervised by the ECB, so they are a proxy for the margin on a retail balance.
- **Discount rate.** [S2] ECB 2025 SREP results: aggregated return on equity "9.5% at the end of 2024, as compared with 9.3% in 2023". A discount rate of 8-12% brackets this. This is a plausibility check, not a published cost of equity.
- **Contact cost.** [S3] Kustomer (a vendor glossary, 2025) lists financial services and banking at 15-30 USD per contact, complex cases 50+ USD, and attributes 1.84 USD (self-service) and 13.50 USD (assisted) to Gartner. These are secondary figures, the page does not say whether contacts are inbound or outbound, and the original Gartner and APQC pages could not be opened. Our 2-10 EUR range is lower because a retention contact can be an SMS or in-app message. If agents call every flagged customer, use the high case or above.
- **Offer success rate.** [S4] Deloitte states "we decreased the churn rate of one of the largest Czech banks by 41%". This is a vendor case study of a churn reduction, a different quantity from the share of would-be churners saved, so it does not set the 15-45% range, which is our own scenario input.
- **Horizon.** [S5] Cowan, Mercuri and Khraishi: the framework is "novel in facilitating CLV predictions over arbitrary time horizons" and is "currently in production at a large UK lender". Teradata describes CLV as "a discounted cashflow analysis of customer profitability cast over the customers' expected future life discounted at the bank's target return on equity". Both treat the horizon as a modelling choice; no source gives a standard such as 5 years. 3/5/7 is our choice, covered by the sensitivity table.

**Team estimates.** Fee per product, offer cost share and offer success rate are our own scenario inputs. They are tested in the sensitivity table, and the success rate should be calibrated with an A/B test on a control group.

References (opened)

- [S1] ECB Banking Supervision, 6 Aug 2025: https://www.bankingsupervision.europa.eu/press/pr/date/2025/html/ssm.pr250806~67678707e2.en.html
- [S2] ECB Banking Supervision, aggregated results of the 2025 SREP: https://www.bankingsupervision.europa.eu/activities/srep/2025/html/ssm.srep202511_aggregatedresults2025.en.html
- [S3] Kustomer, cost per contact (vendor, secondary): https://www.kustomer.com/glossary/cost-per-contact/
- [S4] Deloitte, customer marketing: https://www.deloitte.com/cz-sk/en/services/consulting/services/customer-marketing.html
- [S5] Cowan et al., Modelling customer lifetime-value in the retail banking industry: https://arxiv.org/abs/2304.03038 ; Teradata: https://www.teradata.com/insights/ai-and-machine-learning/application-of-customer-lifetime-value-models

## 4. Worked example (base assumptions)

Customer with balance EUR 100,000 and 2 products, overall churn 20.37%:

| Step | Calculation | Result |
|---|---|---:|
| Annual margin | 100,000 x 2% + 2 x 30 | EUR 2,060 |
| Lifetime factor | sum of q^t, t = 0..4, with q = (1 - 0.2037) / 1.10 = 0.7239 | 2.902 |
| CLV | 2,060 x 2.902 | EUR 5,978 |
| Retention cost | 5 + 0.20 x 2,060 | EUR 417 |
| Break-even probability | 417 / (0.30 x 5,978) | 23.3% |

A zero-balance customer with 1 product has margin EUR 30, CLV EUR 87, retention cost EUR 11 and a break-even probability of 42%. Low-value customers need a much higher churn probability to be worth contacting. These figures are checked by the unit tests in `tests/analytics/test_kpi.py` and can be reproduced with `kpi.py`.

## 5. Sensitivity of customer value (computed over all 10,000 customers)

| Case | Mean CLV (EUR) | Median CLV (EUR) | Median break-even probability |
|---|---:|---:|---:|
| Low | 1,797 | 2,264 | 29.8% |
| Base | 4,572 | 5,761 | 23.3% |
| High | 7,451 | 9,379 | 21.5% |

Source: `reports/eda/tables/clv_sensitivity.csv`. The CLV distribution is bimodal because 36% of customers hold a zero balance and earn only product fees (`reports/eda/figures/13_clv_distribution.png`).

### What changes the decision

Each row sets one input to its low or high value and keeps the others at base. The result is the median break-even probability, which is the model score above which contacting a customer pays off (base: 23.3%).

| Input moved | At low | At high |
|---|---:|---:|
| Offer success rate | 46.5% | 15.5% |
| Offer cost share | 11.8% | 34.7% |
| Horizon | 30.0% | 20.8% |
| Discount rate | 22.7% | 23.8% |
| Contact cost | 23.1% | 23.6% |
| Net interest margin | 23.5% | 23.2% |
| Fee per product | 23.3% | 23.3% |

- **Who is worth more does not change.** The ranking of customers by estimated CLV under the low and the high case has a Spearman correlation of 0.99999, so the choice of values does not change which customers are most valuable. Which customers are most at risk comes from the model score, not from these inputs.
- **The threshold does change.** It is driven mainly by the offer success rate and the offer cost share, the two inputs with the weakest evidence, and to a lesser extent by the horizon. Net interest margin, fees, discount rate and contact cost barely move it.
- **Consequence.** Before the threshold is used for a real campaign, the offer success rate and the offer cost should be measured (an A/B test with a control group). Until then the report should present the threshold as a range, 12% to 47% across the single-input cases, with 23% as the base scenario.

## 6. How this connects to the model team

- The operating threshold (0.20) was chosen on the **validation** set by maximising net value with `kpi.threshold_curve` and `kpi.optimal_threshold`, instead of maximising F1.
- The test set was used only for the final evaluation. The results per persona and risk band are in [retention_strategy.md](retention_strategy.md).
- The Streamlit tool shows the model's risk band from the prediction API; the break-even probability is shown alongside as business context.

## 7. Limits

- CLV and cost inputs are assumptions. Net value and ROI show how the decision behaves, not a forecast of real savings.
- Offer success rate is assumed to be the same for every customer and persona. Real campaigns should measure it with a control group.
- The churn label's date and horizon are unconfirmed, which affects the lifetime factor.

# Retention decision and KPI definitions

Owner: Member 2 (Data Analyst and Business Reporting). Code: [`src/analytics/kpi.py`](../../src/analytics/kpi.py).
All assumption values live in [`src/analytics/config.py`](../../src/analytics/config.py); this document and the code share them.

Status tags used throughout:

- **Observed**: measured in the Kaggle data.
- **Derived**: computed from observed values with a stated formula.
- **Estimated**: a business assumption that is not in the data. The team must agree these values; they change with the bank's economics.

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

For valuable customers this tends to a constant of `offer_cost_share / (offer_success_rate x lifetime_factor)`. Under base assumptions that is about 23%, so a single model threshold near 0.23 is a sensible starting point, and it is higher for low-value customers (see section 5). This replaces the placeholder "maximum F1" threshold in the classification model.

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

The CLV retention term uses the overall churn rate (20.37%). The Kaggle label's observation window is unconfirmed, so this treats the label as a 12-month outcome. If the window is different, the lifetime factor changes.

## 3. Assumptions (all Estimated)

| Input | Low | Base | High | Unit | Evidence status |
|---|---:|---:|---:|---|---|
| Net interest margin | 1.0% | 2.0% | 3.0% | share of balance per year | Range supported by [S1], [S2]; base is at the upper end of the euro-area average |
| Fee per product | 15 | 30 | 50 | EUR per product per year | Order of magnitude cross-checked with [S5]; our base is conservative |
| Horizon | 3 | 5 | 7 | years | Choice of horizon is a modelling decision, no standard value exists [S8]; 3/5/7 is our choice |
| Discount rate | 8% | 10% | 12% | per year | Supported by [S3], [S4] |
| Contact cost | 2 | 5 | 10 | EUR per contact | Below published call-centre figures [S6]; reflects SMS/app-first contact |
| Offer cost share | 10% | 20% | 30% | share of one year of margin | **No direct benchmark found**; only indirect context [S9] |
| Offer success rate | 15% | 30% | 45% | share of would-be churners saved | **No public benchmark found**; only qualitative evidence [S7] |

"Low" and "high" refer to the number, not to a favourable outcome. Each sensitivity case moves all inputs together, so the range is a stress test, not a confidence interval. These values are not calibrated to any real bank and need team agreement before they are quoted in the final report.

### Sources and cross-check

Searched 2026-12-13. Only what the sources say is stated here; any figure we derived ourselves is marked as derived.

- **Net interest margin.** [S1] ECB supervisory statistics: aggregate NIM of significant institutions was 1.53% in Q1 2025 and 1.51% in Q2 2025, with a country range from 0.90% (France) to 3.37% (Slovenia). [S2] ECB: less significant banks had NIM above 2% through 2024 and 1.86% in H1 2025. Our 1-3% range covers this spread. Our 2% base is above the euro-area significant-bank average (about 1.5%), so the base case is mildly optimistic. These are whole-balance-sheet margins, not the margin earned on a retail deposit, so they are only a proxy.
- **Discount rate.** [S3] ECB 2025 SREP aggregated results: return on equity of 9.5% at end-2024. [S4] EBA Risk Assessment Questionnaire, autumn 2023: most banks put their cost of equity above 10% (an older EBA report used 8% as the benchmark). The 8-12% range with a 10% base is consistent with these.
- **Fee income.** [S5] PwC Strategy& Retail Banking Monitor 2025: income per customer about 658 in 2024 (currency not stated in the snippet we read), with net fee share 27%. Our calculation (27% of 658) gives about 178 per customer per year, which is above our 30 per product x about 1.5 products. The report averages all customers, including those with mortgages and cards, so the digital-bank case is likely lower, but our base is conservative. Treat as an order-of-magnitude check only.
- **Contact cost.** [S6] Published contact-centre figures are mostly inbound and cross-industry: Gartner median 13.50 USD per assisted contact, MetricNet 8.22 USD (2023), a vendor table (Kustomer) 15-30 USD for banking. None is outbound-specific. Our 2-10 EUR range is lower than these because a retention contact can be an SMS or in-app message. If agents call every flagged customer, use the high case or above.
- **Offer success rate.** [S7] We found no public benchmark. Only vendor case studies exist (for example Deloitte reports a 41% churn reduction at a Czech bank, PwC a 30% retention improvement per campaign), and these measure a different quantity from the share of would-be churners saved. Academic work on win-back in German retail banking [S7b] reports only a "moderate" success rate and that the reason for leaving matters more than the offer, with no number we could read. The 15-45% range is therefore a **team assumption**. The right fix is an A/B test with a control group.
- **Horizon.** [S8] Academic and practitioner CLV work treats the horizon as a modelling choice: one paper defines CLV as a discounted sum over a chosen horizon T and applies it over arbitrary horizons at a UK lender; Teradata's banking guide lists the planning horizon as a separate decision next to the discount rate. No source gives a standard such as 5 years, so 3/5/7 is our choice and is covered by the sensitivity table.
- **Offer cost share.** [S9] We found no benchmark for retention-offer cost as a share of customer revenue. Context only: secondhand claims put the cost of acquiring a retail-bank customer at 175-400+ USD (Vericast, citing Forbes) and typical annual revenue per customer near 150 USD (CustomerThink). This suggests that offers must stay a modest fraction of customer value, but it does not fix 10/20/30%.

References

- [S1] ECB Banking Supervision press release, 6 Aug 2025, supervisory banking statistics Q1 2025: https://www.bankingsupervision.europa.eu/press/pr/date/2025/html/ssm.pr250806~67678707e2.en.html
- [S2] ECB Banking Supervision, SREP 2025 aggregated results: https://www.bankingsupervision.europa.eu/activities/srep/2025/html/ssm.srep202511_aggregatedresults2025.en.html
- [S3] Same as [S2] (return on equity 9.5% at end-2024).
- [S4] EBA Risk Assessment Questionnaire booklet, autumn 2023: https://www.eba.europa.eu/sites/default/files/2024-01/c2256ff3-11dd-41ec-a6ed-74410fed0ce8/RAQ%20Booklet%20Autumn%202023.pdf
- [S5] PwC Strategy& Retail Banking Monitor 2025: https://www.strategyand.pwc.com/de/en/retail-banking-monitor.html
- [S6] Gartner insights abstract: https://www.gartner.com/en/documents/5164231 ; APQC contact-centre benchmarks for banking: https://www.apqc.org/resource-library/resource-listing/contact-center-key-benchmarks-financial-servicesbanking-industry ; Kustomer cost per contact: https://www.kustomer.com/glossary/cost-per-contact/
- [S7] Deloitte customer marketing: https://www.deloitte.com/cz-sk/en/services/consulting/services/customer-marketing.html ; PwC Switzerland customer retention banking: https://pwc.ch/en/insights/transformation/customer-retention-banking.html
- [S7b] Determinants of customer recovery in retail banking, a German case study: https://www.researchgate.net/publication/369724858_Determinants_of_customer_recovery_in_retail_banking-lessons_from_a_German_banking_case_study
- [S8] Cowan et al., Modelling customer lifetime-value in the retail banking industry: https://arxiv.org/abs/2304.03038 ; Teradata, application of customer lifetime value models: https://www.teradata.com/insights/ai-and-machine-learning/application-of-customer-lifetime-value-models
- [S9] Vericast, cash bonuses and loyalty: https://www.vericast.com/wp-content/uploads/2026/05/CS4432-BLOG-7-Cash-Bonuses-Bring-Customers-Personalization-Builds-Their-Loyalty.pdf ; CustomerThink: https://customerthink.com/?p=399805

The figures above were read from search-result summaries, not from the full documents. Before quoting them in the final report, open each link and confirm the number and the table it comes from.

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

## 6. How this connects to the model team

- Member 3 can choose the operating threshold on the **validation** set by maximising net value with `kpi.threshold_curve` and `kpi.optimal_threshold`, instead of maximising F1. Inputs: validation labels, validation scores, and `kpi.clv` / `kpi.contact_cost_eur` computed from each customer's balance and products.
- The test set stays untouched for the final evaluation.
- The Streamlit tool shows the model's risk band from the prediction API; the break-even probability is shown alongside as business context.

## 7. Limits

- CLV and cost inputs are assumptions. Net value and ROI show how the decision behaves, not a forecast of real savings.
- Offer success rate is assumed to be the same for every customer and persona. Real campaigns should measure it with a control group.
- The churn label's date and horizon are unconfirmed, which affects the lifetime factor.

# Retention strategy by segment

**Recommendation:** let the churn score decide *who* to contact, let the persona decide *how*, and skip the personal offer where it costs more than it is expected to save.

All results below are for the 2,000 test customers, who were not used to train the model. Money values use the team's base assumptions ([kpi_definitions.md](kpi_definitions.md)) and are not forecasts. Tables: `reports/strategy/`, produced by `src/analytics/strategy.py`.

## Who to contact: the risk band

Observed churn rises clearly with the risk band, and within a band the personas are similar.

| Persona | Low risk | Medium risk | High risk |
|---|---:|---:|---:|
| Core Steady Banking Users | 4% (n = 794) | 14% (n = 238) | 47% (n = 460) |
| High-Activity Digital Loyalists | 5% (n = 176) | 12% (n = 56) | 54% (n = 98) |
| High-Friction Service Risk | 5% (n = 101) | 13% (n = 31) | 50% (n = 46) |

Seven of the nine groups have fewer than 300 customers. The 95% intervals of the three personas overlap in every band, so the data does not show that one persona is riskier than another at the same score. Figure: `reports/summary_figures/03_persona_risk_matrix.png`.

Across all 10,000 customers the personas also have similar churn: 20.7%, 20.4% and 17.8%. "High-Friction Service Risk" has the **lowest** rate. Its name describes its complaints, not a higher risk of leaving. This is expected, because the behaviour is simulated without using churn.

## How to contact: the persona

| Persona | What stands out | High risk | Medium risk | Low risk |
|---|---|---|---|---|
| **Core Steady Banking Users** (75% of customers) | Average use, no complaints | Call within 48 hours with a personal offer, such as a fee waiver or a better savings rate | App or e-mail message about a suitable product, no offer yet | No retention action |
| **High-Activity Digital Loyalists** (16%) | 64 transactions in 90 days and 70 logins in 3 months, both more than twice the other groups | Personal offer in the app, then a phone call within 48 hours | In-app message about features and loyalty benefits, no offer yet | No retention action; normal product suggestions |
| **High-Friction Service Risk** (9%) | About one complaint per customer in 3 months | Call within 48 hours, solve the complaint first, then make the offer | Service follow-up with a direct contact, no offer yet | No offer; make sure complaints are closed |

These nine texts are in `models/segmentation/action_policy.json`. The API returns the right one for each customer. They replace the single action per persona in the segmentation report, which gave a customer with 79% risk and one with 3% risk the same advice.

## Where the offer pays off

| Policy for high-risk customers | Contacted | Cost | Value saved | Net value | Return on cost |
|---|---:|---:|---:|---:|---:|
| Contact all of them | 604 | EUR 227,047 | EUR 454,032 | EUR 226,984 | 1.00 |
| Contact only where the offer pays off | 497 | EUR 204,165 | EUR 435,333 | EUR 231,168 | 1.13 |

The second policy skips 107 customers. The app applies it: these customers get an automated message instead of a call, and staff see the reason. The gain of EUR 4,184 is small and its 95% interval runs from a loss of EUR 7,080 to a gain of EUR 14,667, so the reliable benefit is the **lower cost** and fewer calls.

Net value for each persona under the second policy:

| Persona | Contacted | Net value | Return on cost |
|---|---:|---:|---:|
| Core Steady Banking Users | 378 | EUR 168,435 | 1.07 |
| High-Activity Digital Loyalists | 80 | EUR 42,529 | 1.38 |
| High-Friction Service Risk | 39 | EUR 20,204 | 1.28 |

No value is given for the medium band, because the project has no assumption for the cost or effect of a message.

## If staff can only call some customers

Start with the highest scores. The threshold of 0.20 was chosen on validation data because it gave the highest value there. On the test data a stricter cut-off would have earned more:

| Threshold | Contacted | Net value on test |
|---|---:|---:|
| 0.20 (used in the system) | 604 | EUR 226,984 |
| 0.33 (at most 20% of validation customers contacted) | 415 | EUR 243,062 |
| 0.366 (highest F1 on validation) | 378 | EUR 249,221 |

The difference between 0.20 and 0.366 is EUR 22,236 (95% interval EUR 1,809 to 42,692). We did not change the threshold after seeing this, because choosing it on the test data would make the reported result too optimistic. The practical advice is to treat 0.20 as the widest useful list and to call from the top down.

## Before using this in a real bank

1. **Test the offer.** Give the offer to a random part of the high-risk customers and compare churn with the rest. The success rate (30%) and the offer cost (20% of a year's margin) are assumptions, and they change the best threshold more than anything else.
2. **Rebuild the personas on real behaviour.** The current ones describe simulated data.
3. **Review fairness.** The model uses gender and country. The bank must check whether this is allowed and whether offers are distributed fairly.

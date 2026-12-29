# Customer Segmentation Report (Member 4)

## 1. Clustering Model Comparison (Train Split, n = 6,400)

| algorithm | k | silhouette | calinski_harabasz | davies_bouldin | min_cluster_share | max_cluster_share | stability_ari |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kmeans | 3 | 0.363 | 1854.91 | 1.1378 | 0.0836 | 0.7586 | 0.9849 |
| agglomerative_ward | 3 | 0.3487 | 1690.73 | 1.1797 | 0.0867 | 0.7433 | nan |
| kmeans | 4 | 0.217 | 1728.23 | 1.3642 | 0.0688 | 0.5128 | 0.8375 |
| agglomerative_ward | 4 | 0.3466 | 1558.95 | 1.134 | 0.0381 | 0.7052 | nan |
| kmeans | 5 | 0.2408 | 1722.39 | 1.2377 | 0.0238 | 0.5347 | 0.9609 |
| agglomerative_ward | 5 | 0.2661 | 1456.17 | 1.2471 | 0.0381 | 0.7052 | nan |
| kmeans | 6 | 0.2005 | 1680.04 | 1.2749 | 0.0206 | 0.2961 | 0.9535 |
| agglomerative_ward | 6 | 0.1247 | 1349.21 | 1.6694 | 0.0381 | 0.3722 | nan |

## 2. Selected Model
- **Algorithm:** K-Means (`k = 3`, `n_init = 20`, `random_state = 42`)
- **Features (8):** `recency_days, frequency_90d, monetary_90d_cents, mobile_share_90d, txn_delta_3m, login_delta_3m, logins_3m, complaints_3m`
- **Rationale:** Highest Silhouette score (`0.363`), highest subsample stability (`ARI = 0.985`), and all segments exceed 8% of the customer base.

## 3. Persona Profiles & Churn Rates (All Customers, n = 10,000)

| segment | persona | total_customers | sample_share | churn_rate | recency_days | frequency_90d | monetary_90d_cents | logins_3m | complaints_3m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | High-Friction Service Risk | 860 | 0.086 | 0.1779 | 8.546 | 22.254 | 185496.256 | 31.978 | 1.086 |
| 1 | Core Steady Banking Users | 7515 | 0.7515 | 0.2067 | 9.147 | 18.023 | 153431.514 | 28.547 | 0.0 |
| 2 | High-Activity Digital Loyalists | 1625 | 0.1625 | 0.2037 | 2.042 | 64.181 | 556756.239 | 70.058 | 0.029 |

## 4. Suggested Retention Actions

- **Segment 0 — High-Friction Service Risk:** Prioritize proactive service recovery call and fee/issue resolution within 48 hours.
- **Segment 1 — Core Steady Banking Users:** Maintain engagement with targeted mobile-app nudges and periodic balance/product check-ins.
- **Segment 2 — High-Activity Digital Loyalists:** Reward engagement with loyalty perks or cross-sell savings/investment products.
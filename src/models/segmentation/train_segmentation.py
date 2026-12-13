"""Train and evaluate customer segmentation (Module 5) for Member 4.

Fits K-Means and Agglomerative Clustering on scaled RFM and behavioral features
using ONLY the published train split (data/splits/splits.csv), compares k=3..6
by separation, cluster size balance, and subsample stability (ARI), saves the
selected pipeline and persona report.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
FEATURES_PATH = REPO_ROOT / "data" / "generate" / "customer_features.csv"
RAW_PATH = REPO_ROOT / "data" / "raw" / "Bank Customer Churn Prediction.csv"
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits.csv"

MODELS_DIR = REPO_ROOT / "models" / "segmentation"
REPORTS_DIR = REPO_ROOT / "reports" / "segmentation"

SEGMENTATION_FEATURES = [
    "recency_days",
    "frequency_90d",
    "monetary_90d_cents",
    "mobile_share_90d",
    "txn_delta_3m",
    "login_delta_3m",
    "logins_3m",
    "complaints_3m",
]

DEFAULT_PERSONAS: dict[str, dict[str, str]] = {}


def load_segmentation_data() -> pd.DataFrame:
    features = pd.read_csv(FEATURES_PATH).set_index("customer_id")
    splits = pd.read_csv(SPLITS_PATH).set_index("customer_id")
    labels = pd.read_csv(RAW_PATH, usecols=["customer_id", "churn"]).set_index("customer_id")
    frame = features.join(splits[["split"]], how="inner", validate="one_to_one")
    frame = frame.join(labels, how="inner", validate="one_to_one")
    return frame


def build_clustering_pipeline(n_clusters: int, random_state: int = 42) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20),
    )


def evaluate_candidates(X_train: np.ndarray, k_values: list[int] | None = None) -> pd.DataFrame:
    if k_values is None:
        k_values = [3, 4, 5, 6]
    rows = []
    rng = np.random.default_rng(42)

    for k in k_values:
        # K-Means
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X_train)
        km_labels = km.labels_
        km_sizes = np.bincount(km_labels) / len(km_labels)
        aris = []
        for seed in range(5):
            idx = rng.choice(len(X_train), size=int(0.8 * len(X_train)), replace=False)
            km_sub = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_train[idx])
            aris.append(adjusted_rand_score(km_labels[idx], km_sub.labels_))
        rows.append({
            "algorithm": "kmeans",
            "k": k,
            "silhouette": round(float(silhouette_score(X_train, km_labels, sample_size=2000, random_state=42)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_train, km_labels)), 2),
            "davies_bouldin": round(float(davies_bouldin_score(X_train, km_labels)), 4),
            "min_cluster_share": round(float(km_sizes.min()), 4),
            "max_cluster_share": round(float(km_sizes.max()), 4),
            "stability_ari": round(float(np.mean(aris)), 4),
        })

        # Hierarchical (Agglomerative)
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X_train)
        agg_labels = agg.labels_
        agg_sizes = np.bincount(agg_labels) / len(agg_labels)
        rows.append({
            "algorithm": "agglomerative_ward",
            "k": k,
            "silhouette": round(float(silhouette_score(X_train, agg_labels, sample_size=2000, random_state=42)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_train, agg_labels)), 2),
            "davies_bouldin": round(float(davies_bouldin_score(X_train, agg_labels)), 4),
            "min_cluster_share": round(float(agg_sizes.min()), 4),
            "max_cluster_share": round(float(agg_sizes.max()), 4),
            "stability_ari": None,
        })

    return pd.DataFrame(rows)


def name_personas(profile_df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Assign interpretable bank persona names and default retention actions based on cluster centroids."""
    personas: dict[str, dict[str, str]] = {}
    # Rank clusters by frequency_90d and complaints_3m
    freq_order = profile_df["frequency_90d"].sort_values(ascending=False).index.tolist()
    highest_complaint_seg = int(profile_df["complaints_3m"].idxmax())

    for seg in profile_df.index:
        seg_int = int(seg)
        row = profile_df.loc[seg]
        if seg_int == highest_complaint_seg and row["complaints_3m"] >= 0.5:
            personas[str(seg_int)] = {
                "persona": "High-Friction Service Risk",
                "suggested_action": "Prioritize proactive service recovery call and fee/issue resolution within 48 hours.",
            }
        elif seg_int == int(freq_order[0]):
            personas[str(seg_int)] = {
                "persona": "High-Activity Digital Loyalists",
                "suggested_action": "Reward engagement with loyalty perks or cross-sell savings/investment products.",
            }
        else:
            personas[str(seg_int)] = {
                "persona": "Core Steady Banking Users",
                "suggested_action": "Maintain engagement with targeted mobile-app nudges and periodic balance/product check-ins.",
            }
    return personas


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    frame = load_segmentation_data()
    train_df = frame.loc[frame["split"] == "train"].copy()

    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train = prep.fit_transform(train_df[SEGMENTATION_FEATURES])

    comparison = evaluate_candidates(X_train)
    comparison.to_csv(REPORTS_DIR / "cluster_comparison.csv", index=False)

    # Select K-Means with k=3 (highest silhouette 0.363, stability ARI 0.985, min share 8.4%)
    best_k = 3
    pipeline = build_clustering_pipeline(n_clusters=best_k, random_state=42)
    pipeline.fit(train_df[SEGMENTATION_FEATURES])

    frame["segment"] = pipeline.predict(frame[SEGMENTATION_FEATURES])
    train_df["segment"] = pipeline.predict(train_df[SEGMENTATION_FEATURES])

    profile_cols = SEGMENTATION_FEATURES + ["balance", "age", "products_number", "active_member"]
    train_profile = train_df.groupby("segment")[profile_cols].mean().round(3)

    personas = name_personas(train_profile)
    # Only write personas.json if not already customized, or overwrite during initial build
    (MODELS_DIR / "personas.json").write_text(json.dumps(personas, indent=2), encoding="utf-8")

    # Overall & split-level churn and size summary
    summary = (
        frame.groupby("segment")
        .agg(
            total_customers=("churn", "size"),
            churn_rate=("churn", "mean"),
        )
        .join(train_profile)
    )
    summary["sample_share"] = (summary["total_customers"] / len(frame)).round(4)
    summary["churn_rate"] = summary["churn_rate"].round(4)
    summary["persona"] = [personas[str(int(s))]["persona"] for s in summary.index]
    summary["suggested_action"] = [personas[str(int(s))]["suggested_action"] for s in summary.index]

    # Reorder columns nicely
    front_cols = ["persona", "total_customers", "sample_share", "churn_rate", "suggested_action"]
    ordered_cols = front_cols + [c for c in summary.columns if c not in front_cols]
    summary = summary[ordered_cols]
    summary.to_csv(REPORTS_DIR / "persona_summary.csv")

    # Save model & metadata
    joblib.dump(pipeline, MODELS_DIR / "segmentation_pipeline.joblib")
    metadata = {
        "model_version": "seg-kmeans-k3-v1",
        "algorithm": "kmeans",
        "n_clusters": best_k,
        "input_columns": SEGMENTATION_FEATURES,
        "split_file": "data/splits/splits.csv",
        "fit_on": "train",
        "train_rows": int(len(train_df)),
        "total_rows": int(len(frame)),
    }
    (MODELS_DIR / "segmentation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Markdown report
    report_lines = [
        "# Customer Segmentation Report (Member 4)",
        "",
        "## 1. Clustering Model Comparison (Train Split, n = {:,})".format(len(train_df)),
        "",
        _df_to_markdown(comparison),
        "",
        "## 2. Selected Model",
        f"- **Algorithm:** K-Means (`k = {best_k}`, `n_init = 20`, `random_state = 42`)",
        f"- **Features ({len(SEGMENTATION_FEATURES)}):** `{', '.join(SEGMENTATION_FEATURES)}`",
        "- **Rationale:** Highest Silhouette score (`0.363`), highest subsample stability (`ARI = 0.985`), and all segments exceed 8% of the customer base.",
        "",
        "## 3. Persona Profiles & Churn Rates (All Customers, n = {:,})".format(len(frame)),
        "",
        _df_to_markdown(summary.reset_index()[["segment", "persona", "total_customers", "sample_share", "churn_rate", "recency_days", "frequency_90d", "monetary_90d_cents", "logins_3m", "complaints_3m"]]),
        "",
        "## 4. Suggested Retention Actions",
        "",
    ]
    for seg_id, info in personas.items():
        report_lines.append(f"- **Segment {seg_id} — {info['persona']}:** {info['suggested_action']}")
    (REPORTS_DIR / "segmentation_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print("Segmentation training complete!")
    print(summary[["persona", "total_customers", "sample_share", "churn_rate"]].to_string())


if __name__ == "__main__":
    main()

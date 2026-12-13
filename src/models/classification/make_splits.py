"""Publish the customer-level train/validation/test split.

- test: the generator's fixed holdout (run_metadata.json -> holdout_customer_ids, 2,000 customers).
  The monitoring batches draw their 1,000 customers from this holdout, so no monitoring
  customer is ever used for training or threshold selection.
- train / validation: the remaining 8,000 customers, split 80/20 stratified on churn with
  split_seed from the manifest (same procedure as verify_generated_data.ipynb).

Output: data/splits/splits.csv with customer_id, split, in_monitoring_batch.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from common import ID_COLUMN, SPLITS_PATH, load_labels, load_metadata

VALIDATION_FRACTION = 0.20


def main() -> None:
    metadata = load_metadata()
    seed = metadata["config"]["split_seed"]
    labels = load_labels()
    all_ids = sorted(labels.index)

    holdout_ids = set(metadata["holdout_customer_ids"])
    monitoring_ids = set(metadata["monitoring_customer_ids"])
    assert holdout_ids <= set(all_ids) and monitoring_ids <= holdout_ids

    development_ids = sorted(set(all_ids) - holdout_ids)
    train_ids, validation_ids = train_test_split(
        development_ids, test_size=VALIDATION_FRACTION, random_state=seed,
        stratify=labels.loc[development_ids],
    )

    split = pd.Series("test", index=pd.Index(all_ids, name=ID_COLUMN), name="split")
    split.loc[train_ids] = "train"
    split.loc[validation_ids] = "validation"
    out = split.to_frame()
    out["in_monitoring_batch"] = out.index.isin(monitoring_ids).astype(int)

    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(SPLITS_PATH, index=False)

    summary = out.join(labels).groupby("split").agg(
        customers=("churn", "size"), churners=("churn", "sum"), churn_rate=("churn", "mean"),
        monitoring=("in_monitoring_batch", "sum"),
    ).loc[["train", "validation", "test"]]
    print(f"Wrote {SPLITS_PATH} (split_seed={seed})")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()

# Rebuild the results

The results are already in the repository. Run these commands only to produce them again. Each command overwrites its own files. Set up the environment first, as described in the [README](../README.md#run-the-project), and run everything from the repository root.

| Step | Command | Output |
|---|---|---|
| Data dictionary | `python src/data_preprocess/export_data_dictionary.py` | `docs/data_dictionary.*` |
| Cleaning counts | `python src/data_preprocess/clean_profiles.py` | `reports/cleaning/` |
| Check of the simulated data | `python src/data_preprocess/check_realism.py` | `reports/realism/` |
| Exploration | `python src/analytics/make_eda_report.py` | `reports/eda/` |
| Churn model | see [its README](../src/models/classification/README.md) | `models/classification/`, `reports/classification/` |
| Personas | `python src/models/segmentation/train_segmentation.py` | `models/segmentation/`, `reports/segmentation/` |
| Strategy tables | `python src/analytics/strategy.py` | `reports/strategy/` |
| Summary figures 01 to 03 | `python src/analytics/summary_figures.py` | `reports/summary_figures/` |
| Monitoring | `python src/monitoring/run_monitoring.py` | `reports/monitoring/` |
| Report figures (run last) | `python src/analytics/report_figures.py` | `reports/final_report/figures/` |

## New simulated data

The generator uses only the Python standard library. It writes to a new folder `data/generate/run-*` and does not change the delivered data:

```bash
python src/data_preprocess/generate/generate_data.py \
  --input "data/raw/Bank Customer Churn Prediction.csv" --output-dir data/generate
```

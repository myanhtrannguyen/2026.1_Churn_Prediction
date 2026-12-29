# Model comparison

Hyperparameters: RandomizedSearchCV, 25 candidates, 5-fold stratified CV on `train`, scoring = average precision. SMOTENC is applied inside training folds only. Threshold = max F1 on `validation`. Test metrics are held out.

Best by validation PR-AUC: **xgboost / smote / profile_only** (test ROC-AUC 0.8723, test PR-AUC 0.7147).

| model | treatment | feature_set | cv_pr_auc | validation_pr_auc | threshold | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 | test_flagged_share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | none | profile_only | 0.628 | 0.5975 | 0.2627 | 0.8423 | 0.6173 | 0.4853 | 0.6893 | 0.5696 | 0.272 |
| logistic_regression | none | profile_plus_behavior | 0.6245 | 0.5958 | 0.2233 | 0.8414 | 0.6158 | 0.4408 | 0.7389 | 0.5522 | 0.321 |
| logistic_regression | class_weight | profile_only | 0.623 | 0.5912 | 0.5656 | 0.8437 | 0.612 | 0.476 | 0.6997 | 0.5666 | 0.2815 |
| logistic_regression | class_weight | profile_plus_behavior | 0.6195 | 0.5901 | 0.4988 | 0.8423 | 0.6121 | 0.4353 | 0.7728 | 0.5569 | 0.34 |
| logistic_regression | smote | profile_only | 0.6172 | 0.5908 | 0.5734 | 0.8402 | 0.6017 | 0.4888 | 0.6841 | 0.5702 | 0.268 |
| logistic_regression | smote | profile_plus_behavior | 0.6119 | 0.5922 | 0.5971 | 0.8379 | 0.5998 | 0.502 | 0.6449 | 0.5646 | 0.246 |
| random_forest | none | profile_only | 0.6865 | 0.6767 | 0.2929 | 0.8721 | 0.7042 | 0.5857 | 0.6867 | 0.6322 | 0.2245 |
| random_forest | none | profile_plus_behavior | 0.6753 | 0.6746 | 0.2827 | 0.8646 | 0.6992 | 0.5608 | 0.7102 | 0.6267 | 0.2425 |
| random_forest | class_weight | profile_only | 0.6791 | 0.6742 | 0.5566 | 0.8672 | 0.6889 | 0.5693 | 0.6971 | 0.6268 | 0.2345 |
| random_forest | class_weight | profile_plus_behavior | 0.671 | 0.6707 | 0.5874 | 0.8665 | 0.6937 | 0.6048 | 0.6632 | 0.6326 | 0.21 |
| random_forest | smote | profile_only | 0.6438 | 0.6504 | 0.522 | 0.8598 | 0.6489 | 0.5234 | 0.6997 | 0.5989 | 0.256 |
| random_forest | smote | profile_plus_behavior | 0.6369 | 0.6363 | 0.4541 | 0.8566 | 0.6352 | 0.4893 | 0.7728 | 0.5992 | 0.3025 |
| xgboost | none | profile_only | 0.6961 | 0.6955 | 0.3662 | 0.8697 | 0.717 | 0.6534 | 0.6449 | 0.6491 | 0.189 |
| xgboost | none | profile_plus_behavior | 0.6871 | 0.6955 | 0.2842 | 0.8722 | 0.7184 | 0.5933 | 0.6971 | 0.6411 | 0.225 |
| xgboost | class_weight | profile_only | 0.697 | 0.689 | 0.5468 | 0.8712 | 0.7158 | 0.5526 | 0.7128 | 0.6226 | 0.247 |
| xgboost | class_weight | profile_plus_behavior | 0.6879 | 0.6886 | 0.5781 | 0.8749 | 0.7162 | 0.5617 | 0.6893 | 0.619 | 0.235 |
| xgboost | smote | profile_only | 0.6918 | 0.6963 | 0.3626 | 0.8723 | 0.7147 | 0.556 | 0.6997 | 0.6197 | 0.241 |
| xgboost | smote | profile_plus_behavior | 0.6789 | 0.6687 | 0.338 | 0.8668 | 0.6996 | 0.5497 | 0.7363 | 0.6295 | 0.2565 |

# Logistic Regression baseline

Train on `train`, threshold = max F1 on `validation`, report on held-out `test`.
No class-imbalance treatment. Split: `data/splits/splits.csv`.

          feature_set      split    n  positives  threshold  roc_auc  pr_auc  precision  recall     f1  flagged_share
         profile_only validation 1600        331     0.2150   0.7726  0.4500     0.4043  0.6828 0.5079         0.3494
         profile_only       test 2000        383     0.2150   0.7653  0.4789     0.3538  0.6606 0.4608         0.3575
profile_plus_behavior validation 1600        331     0.2076   0.7735  0.4497     0.4007  0.7009 0.5099         0.3619
profile_plus_behavior       test 2000        383     0.2076   0.7642  0.4790     0.3499  0.6789 0.4618         0.3715

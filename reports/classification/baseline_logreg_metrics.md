# Logistic Regression baseline

Train on `train`, threshold = max F1 on `validation`, report on held-out `test`.
Variants: `products_number` numeric vs one-hot; class weights none vs balanced. Split: `data/splits/splits.csv`.

products_encoding class_weight           feature_set      split    n  positives  threshold  roc_auc  pr_auc  precision  recall     f1  flagged_share
          numeric         none          profile_only validation 1600        331     0.2150   0.7726  0.4500     0.4043  0.6828 0.5079         0.3494
           onehot         none          profile_only validation 1600        331     0.2629   0.8248  0.5970     0.5081  0.6647 0.5759         0.2706
           onehot     balanced          profile_only validation 1600        331     0.5664   0.8260  0.5897     0.5045  0.6767 0.5781         0.2775
          numeric         none profile_plus_behavior validation 1600        331     0.2076   0.7735  0.4497     0.4007  0.7009 0.5099         0.3619
           onehot         none profile_plus_behavior validation 1600        331     0.2239   0.8255  0.5950     0.4778  0.7160 0.5732         0.3100
           onehot     balanced profile_plus_behavior validation 1600        331     0.4981   0.8274  0.5888     0.4698  0.7523 0.5784         0.3312
          numeric         none          profile_only       test 2000        383     0.2150   0.7653  0.4789     0.3538  0.6606 0.4608         0.3575
           onehot         none          profile_only       test 2000        383     0.2629   0.8424  0.6141     0.4853  0.6893 0.5696         0.2720
           onehot     balanced          profile_only       test 2000        383     0.5664   0.8436  0.6078     0.4760  0.6997 0.5666         0.2815
          numeric         none profile_plus_behavior       test 2000        383     0.2076   0.7642  0.4790     0.3499  0.6789 0.4618         0.3715
           onehot         none profile_plus_behavior       test 2000        383     0.2239   0.8415  0.6133     0.4431  0.7415 0.5547         0.3205
           onehot     balanced profile_plus_behavior       test 2000        383     0.4981   0.8424  0.6082     0.4357  0.7781 0.5586         0.3420

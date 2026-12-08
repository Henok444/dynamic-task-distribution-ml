# Batch model — P(complete) / P(abandon)

Chronological split: train 1,642 / test 411 labeled batches (ongoing 265 excluded).

## Completion (test, base rate 0.409)

| model         |   n |   positive_rate |   roc_auc |   pr_auc |     brier |   brier_baseline |   calibration_mae |   base_rate |
|:--------------|----:|----------------:|----------:|---------:|----------:|-----------------:|------------------:|------------:|
| logistic      | 411 |        0.408759 |  0.923109 | 0.899708 | 0.103805  |         0.241675 |          0.176262 |    0.408759 |
| random_forest | 411 |        0.408759 |  0.991206 | 0.987128 | 0.0414486 |         0.241675 |          0.107922 |    0.408759 |
| xgboost       | 411 |        0.408759 |  0.99177  | 0.987747 | 0.0381962 |         0.241675 |          0.079096 |    0.408759 |

### GroupKFold stability (train, mean±sd)

| model         |   roc_auc_mean |   roc_auc_sd |   pr_auc_mean |
|:--------------|---------------:|-------------:|--------------:|
| logistic      |         0.9209 |       0.0229 |        0.7801 |
| random_forest |         0.9815 |       0.005  |        0.9567 |
| xgboost       |         0.9806 |       0.0041 |        0.9547 |

## Abandonment (test)

| model         |   n |   positive_rate |   roc_auc |   pr_auc |     brier |   brier_baseline |   calibration_mae |   base_rate |
|:--------------|----:|----------------:|----------:|---------:|----------:|-----------------:|------------------:|------------:|
| logistic      | 411 |        0.591241 |  0.923109 | 0.937147 | 0.103805  |         0.241675 |          0.176262 |    0.591241 |
| random_forest | 411 |        0.591241 |  0.991206 | 0.994344 | 0.0414486 |         0.241675 |          0.107922 |    0.591241 |
| xgboost       | 411 |        0.591241 |  0.990741 | 0.99417  | 0.0385282 |         0.241675 |          0.085234 |    0.591241 |

### GroupKFold stability (train)

| model         |   roc_auc_mean |   roc_auc_sd |   pr_auc_mean |
|:--------------|---------------:|-------------:|--------------:|
| logistic      |         0.9209 |       0.0229 |        0.966  |
| random_forest |         0.9815 |       0.005  |        0.9926 |
| xgboost       |         0.9803 |       0.0055 |        0.9926 |

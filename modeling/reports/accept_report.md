# Acceptance model — P(approval) per submission

Chronological split by submitted_at: train 37,180 / test 9,295 decided submissions (pending-review 24,572 scored separately).

## Test metrics (base rate 0.761)

| model         |    n |   positive_rate |   roc_auc |   pr_auc |    brier |   brier_baseline |   calibration_mae |   base_rate |
|:--------------|-----:|----------------:|----------:|---------:|---------:|-----------------:|------------------:|------------:|
| logistic      | 9295 |        0.760624 |  0.638149 | 0.830931 | 0.217532 |         0.182075 |          0.438203 |    0.760624 |
| random_forest | 9295 |        0.760624 |  0.657917 | 0.847569 | 0.183076 |         0.182075 |          0.389577 |    0.760624 |
| xgboost       | 9295 |        0.760624 |  0.648784 | 0.841934 | 0.190844 |         0.182075 |          0.396167 |    0.760624 |

### GroupKFold stability by contributor (train, mean±sd)

| model         |   roc_auc_mean |   roc_auc_sd |   pr_auc_mean |
|:--------------|---------------:|-------------:|--------------:|
| logistic      |         0.6637 |       0.0431 |        0.7939 |
| random_forest |         0.6552 |       0.027  |        0.7874 |
| xgboost       |         0.6657 |       0.0281 |        0.7904 |

## Feature importance (XGBoost, top 20)

| feature                                |   importance |
|:---------------------------------------|-------------:|
| num__req_batch                         |    0.220924  |
| num__prior_approved                    |    0.0969108 |
| num__contributor_credit_per_microtask  |    0.0875134 |
| num__prior_accept_rate                 |    0.0632123 |
| num__reviewer_credit_per_microtask     |    0.0474205 |
| num__tenure_days                       |    0.0446819 |
| num__prior_decided                     |    0.039933  |
| num__reviewer_completion_time_limit    |    0.0394453 |
| num__max_micro_task_per_contributor    |    0.039287  |
| num__is_gender_specific                |    0.0361989 |
| num__age_years                         |    0.0310925 |
| num__max_dataset_per_reviewer          |    0.0307422 |
| num__audio_duration_clean              |    0.0299567 |
| num__prior_30d_submissions             |    0.0293772 |
| cat__gender_Female                     |    0.0275437 |
| cat__gender_Male                       |    0.0264243 |
| num__contributor_completion_time_limit |    0.0255049 |
| num__prior_7d_submissions              |    0.0249214 |
| num__prior_submissions                 |    0.0221219 |
| num__task_dialect_match                |    0.0156298 |

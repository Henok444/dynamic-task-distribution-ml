# Review model — P(approval) per review at assignment

Chronological split by assigned_at: train 38,586 / test 9,646 decided reviews (pending 6,885 scored separately).

## Test metrics (base rate 0.807)

| model         |    n |   positive_rate |   roc_auc |   pr_auc |    brier |   brier_baseline |   calibration_mae |   base_rate |
|:--------------|-----:|----------------:|----------:|---------:|---------:|-----------------:|------------------:|------------:|
| logistic      | 9646 |        0.807278 |  0.707649 | 0.907301 | 0.158947 |          0.15558 |          0.350746 |    0.807278 |
| random_forest | 9646 |        0.807278 |  0.72441  | 0.909005 | 0.150603 |          0.15558 |          0.327738 |    0.807278 |
| xgboost       | 9646 |        0.807278 |  0.717137 | 0.909804 | 0.171376 |          0.15558 |          0.348357 |    0.807278 |

### GroupKFold stability by reviewer (train, mean±sd)

| model         |   roc_auc_mean |   roc_auc_sd |   pr_auc_mean |
|:--------------|---------------:|-------------:|--------------:|
| logistic      |         0.6755 |       0.0769 |        0.8037 |
| random_forest |         0.6818 |       0.0526 |        0.8077 |
| xgboost       |         0.7017 |       0.0691 |        0.815  |

## Reviewer calibration (test, reviewers with n>=30)

_Per-reviewer table omitted from the public repository so individual reviewers cannot be identified. 17 reviewers shown in the original; gap (predicted − actual approval) ranged from -0.554 to +0.001._

## Feature importance (XGBoost, top 20)

| feature                               |   importance |
|:--------------------------------------|-------------:|
| num__prior_approval_rate              |    0.178772  |
| cat__reviewer_role_Reviewer           |    0.165424  |
| num__contributor_prior_approved       |    0.0805892 |
| num__contributor_prior_accept_rate    |    0.0584914 |
| num__prior_avg_review_seconds         |    0.0481924 |
| num__prior_approved                   |    0.0456428 |
| num__reviewer_credit_per_microtask    |    0.0452462 |
| num__concurrent_open_reviews          |    0.0386265 |
| num__contributor_prior_decided        |    0.0381433 |
| num__prior_reviews                    |    0.0376039 |
| num__is_cold_start_reviewer           |    0.0368265 |
| num__contributor_credit_per_microtask |    0.0356576 |
| num__max_dataset_per_reviewer         |    0.0355742 |
| num__audio_duration_clean             |    0.0312799 |
| num__base_batch                       |    0.0310476 |
| num__reviewer_tenure_days             |    0.0310369 |
| num__is_audio                         |    0.0237034 |
| num__review_age_hours                 |    0.0193955 |
| num__reviewer_completion_time_limit   |    0.0187463 |
| num__audio_duration_negative_flag     |    0         |

# Dynamic task distribution — model summary

Grain: assignment (batch) for completion/abandonment; submission for acceptance; review for reviewer accuracy. Every feature uses only events strictly before the prediction point (leak-audited, PASS in 00_prep).

## 1. Batch model — P(complete) / P(abandon) (chronological test)

| model         |   roc_auc |   pr_auc |   brier |
|:--------------|----------:|---------:|--------:|
| logistic      |    0.9231 |   0.8997 |  0.1038 |
| random_forest |    0.9912 |   0.9871 |  0.0414 |
| xgboost       |    0.9918 |   0.9877 |  0.0382 |

GroupKFold-by-contributor stability (train):

| model         |   cv_auc |   cv_auc_sd |
|:--------------|---------:|------------:|
| logistic      |   0.9209 |      0.0229 |
| random_forest |   0.9815 |      0.005  |
| xgboost       |   0.9806 |      0.0041 |

## 2. Acceptance model — P(approval per submission)

| model         |   roc_auc |   pr_auc |   brier |
|:--------------|----------:|---------:|--------:|
| logistic      |    0.6381 |   0.8309 |  0.2175 |
| random_forest |    0.6579 |   0.8476 |  0.1831 |
| xgboost       |    0.6488 |   0.8419 |  0.1908 |

GroupKFold-by-contributor stability (train):

| model         |   cv_auc |   cv_auc_sd |
|:--------------|---------:|------------:|
| logistic      |   0.6637 |      0.0431 |
| random_forest |   0.6552 |      0.027  |
| xgboost       |   0.6657 |      0.0281 |

**Reading**: approval depends mostly on content quality, unknowable at assignment — AUC ~0.65 is the honest ceiling for profile+task features. The model still ranks risk above random and is used as the submission-level acceptance signal.

## 3. Review model — P(approval per review at assignment)

| model         |   roc_auc |   pr_auc |   brier |
|:--------------|----------:|---------:|--------:|
| logistic      |    0.7076 |   0.9073 |  0.1589 |
| random_forest |    0.7244 |   0.909  |  0.1506 |
| xgboost       |    0.7171 |   0.9098 |  0.1714 |

GroupKFold-by-reviewer stability (train):

| model         |   cv_auc |   cv_auc_sd |
|:--------------|---------:|------------:|
| logistic      |   0.6755 |      0.0769 |
| random_forest |   0.6818 |      0.0526 |
| xgboost       |   0.7017 |      0.0691 |

Reviewer routing (test window, reviewers with n>=30): expected approve-rate vs realized — systematic deviators are the QA candidates.

Biggest over-approvers (predicted << actual):

_Per-reviewer table omitted from the public repository so individual reviewers cannot be identified. 3 reviewers shown in the original; gap (predicted − actual approval) ranged from -0.554 to -0.243._

Closest to / above model expectation:

_Per-reviewer table omitted from the public repository so individual reviewers cannot be identified. 3 reviewers shown in the original; gap (predicted − actual approval) ranged from -0.016 to +0.001._

## 4. Allocation policy & pricing (all batches scored at assignment point)

- Batch size policy by model p_abandon: <=0.30 -> n=25, 0.30-0.55 -> n=10, >0.55 -> n=2 (capped by task max).
- Mean batch size: 107.2 → 4.1
- Completion efficiency per 1,000 allocated microtasks: 133 → 684 (5.1x)
- Payment exposure: 438,004 → 39,580 ETB (-91%)
- Suitability = 0.6 x P(complete|n_rec) + 0.4 x P(accept); price per microtask = task credit (ETB).

## 5. Deliverable columns (artifacts/recommendations.csv)

| column | meaning |
|---|---|
| assignment_id / contributor_id / task_id | ids (kept in the private artifact only) |
| n_current / n_recommended | batch size now vs policy |
| p_complete_current / p_complete_recommended | P(full batch done) |
| p_abandon | P(abandonment) |
| p_accept_expected | P(acceptance) shrunk toward task rate |
| expected_completed_* | n x P(complete), all-or-nothing |
| price_per_microtask_etb / total_payment_*_etb | pricing |
| suitability_score / action | routing + change flag |

## 6. Assumptions & caveats

- Cold start: history features are NaN -> imputed; is_cold_start flags first-batch users; acceptance shrinks to the task/global rate.
- P(complete) is all-or-nothing; partial submissions are not counted in expected completions.
- Extreme batch sizes (n>100) are extrapolated: the model is optimistic there; realized full-completion for n>100 is 13.5%.
- Review 'accuracy' = agreement of reviewer decision with model expectation (no ground truth in the DB); pending reviews scored but unlabeled.
- Payment numbers assume score_value = 1 ETB (task credit), the platform's pricing ground truth.

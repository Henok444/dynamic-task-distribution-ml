# Dynamic Task Distribution & Batch-Size Allocation (ML)

Predicting whether crowd-workers will finish, abandon, or get their work accepted — and using those predictions to size the batches each worker is given.

Built on historical data from **a crowd-work platform** for linguistic data collection (audio recording and text tasks). Contributors get batches of micro-tasks, submit work, and reviewers approve or reject each submission. Every contributor got the same fixed batch size. With that, **62.6% of batch assignments were abandoned** and only **26.0% were completed**.

> The platform's data is private and is **not** in this repository. The code, the method and the aggregate results are here. Section *How to run* describes the expected input schema.

## Team & my role

This was a **team project in the gheero AI/ML Residency (2026)**, *"ML Model for Dynamic Task Distribution & Dynamic Pricing"*, done by five residents.

**What I (Henok) built, and what this repo contains:**

- **Modelling layer (`modeling/`):** the completion/abandonment, acceptance and review models, the chronological train/test splits, GroupKFold cross-validation grouped by contributor (by reviewer for the review model), calibration, the leakage audit of the model frames, the batch-size allocation policy, the payment table and the summary report.
- **My data-layer contribution (`src/`, `reports/`):** my individual branch of the team's data step. It covers SQL extraction of four event grains, the fixed-allocation baselines, the cleaning log, and leakage-safe history features using `merge_asof` with strictly-before matching. It also includes the EDA / leakage-audit report. The team later merged this with teammates' versions into one unified pipeline.

**Built by teammates (not in this repo):** the unified team data pipeline (database loading and verification, the merged analytical-dataset build, the preprocessing contract, EDA features and baseline notebooks) and the branch integration. My modelling layer reads the unified analytical tables that pipeline produced.

## Approach

```
analytical tables ──► 00_prep: model frames + strictly-before history features ──► leakage audit
                                   │
        ┌──────────────────────────┼───────────────────────────┐
        ▼                          ▼                           ▼
 01_batch: P(complete)/      02_accept: P(approval)      03_review: P(reviewer approves)
 P(abandon) per batch        per submission              per review assignment
        │                          │                           │
        └──────────────► 04_pricing: batch-size policy + payment table ◄──┘
                                   │
                                   ▼
                          05_summary: SUMMARY.md
```

**Leakage control (the main risk in this data).** A row's history features use only events that happened *strictly before* its prediction point. For a batch, that point is its creation time. For a submission, it is the submit time, and a past submission counts only if it was already *reviewed* by then. For a review, it is the time the review was assigned. All of this runs through `pd.merge_asof(..., allow_exact_matches=False)` (`modeling/asof.py`). `00_prep.py` then checks it by brute-force recomputing priors for sampled users, and the result is PASS (no differences). A few fields were excluded as leaky: live score and balance snapshots, which reflect the future, and the submission status, which is a mirror of the review decision.

**Evaluation.**
- *Final arbiter:* a chronological split. The earliest 80% of labelled events are used for training and the latest 20% for testing, with no shuffling, to mirror how the model would run in production.
- *Stability:* 5-fold `GroupKFold` on the training window, grouped by contributor (or reviewer). No person appears in both the fit folds and the validation fold.
- *Models:* logistic regression, random forest and XGBoost, with class weighting. Metrics are ROC-AUC, PR-AUC, Brier score (against a base-rate Brier) and decile calibration.

**Allocation policy.** Batch size follows predicted abandonment risk: `p_abandon ≤ 0.30 → 25`, `0.30–0.55 → 10`, `> 0.55 → 2`, capped by the task's per-contributor maximum. The price per micro-task is the task's credit. The suitability score is `0.6 × P(complete | recommended size) + 0.4 × P(accept)`, where P(accept) is the contributor's acceptance rate shrunk toward the task rate.

## Results

Data: 2,318 batch assignments (2,053 with an outcome), 46,475 reviewed submissions, and 48,232 decided reviews.

| Model | Chronological test ROC-AUC (best) | GroupKFold ROC-AUC, mean ± sd (best) | Test base rate |
|---|---|---|---|
| Batch completion | **0.992** (XGBoost) | **0.982 ± 0.005** (RF) / 0.981 ± 0.004 (XGB) | 0.409 |
| Submission acceptance | **0.658** (RF) | 0.655–0.666 across models | 0.761 |
| Review decision | 0.724 (RF) | 0.676–0.702 across models | 0.807 |

What the allocation policy gives, compared with the current fixed allocation. These are **model-estimated** figures over the 2,053 labelled batches:

| Metric | Fixed allocation | Policy |
|---|---|---|
| Mean batch size | 107.2 | 4.1 |
| Micro-tasks allocated | 220,005 | 8,448 |
| Expected fully-completed micro-tasks per 1,000 allocated | 133 | **684 (5.1×)** |
| Payment exposure (ETB) | 438,004 | **39,580 (−91%)** |

Full tables are in [`modeling/reports/`](modeling/reports/SUMMARY.md). Data-layer baselines and the leakage audit are in [`reports/`](reports/).

## Honest limitations

- **The acceptance model sits at a data ceiling (AUC ≈ 0.66).** Whether a submission is approved depends mostly on the content itself, which isn't known when the work is assigned. Profile and task features can only rank risk somewhat better than random. The model is used as a weak acceptance signal, not as a quality gate.
- **The allocation numbers come from an offline simulation, not an A/B test.** "Expected completed" is `n × P(complete)`, counted all-or-nothing per batch. It is scored over all labelled batches, and about 80% of those were in the training window, so it is partly in-sample.
- **Efficiency goes up because far fewer micro-tasks are allocated.** Expected *absolute* completions drop (29,284 → 5,776), and payment exposure falls because less work is handed out, not because prices change. To keep throughput, a real rollout would need more batches per worker.
- **The data is observational and confounded.** Batch size correlates with task and deadline, so P(complete) at a *recommended* size is a counterfactual. For very large batches (n > 100) the model is optimistic: it predicts 0.8–0.9, but only 13.5% of those were actually fully completed.
- **The completion model's AUC is very high.** In a development ablation (not scripted in this repo), removing all batch-size features moved test AUC only from 0.9918 to 0.9910. The signal comes from deadline length, the worker's prior completion and abandonment rates, and tenure, all known when the batch is assigned. The abandonment model is the complement of completion on labelled batches, so it gives the same ranking.
- **Review "accuracy" has no ground truth.** It is measured as each reviewer's agreement with the model's expectation. Reviewers who deviate a lot are candidates for QA, not proven to be wrong.
- **Known bug:** the `days_since_last_submission` feature in the acceptance model is a constant 0, because of a column-name clash in `strictly_before_last_time`. It adds no signal and no leakage. The reported results were produced with it, and `tests/test_asof.py` records the bug as an expected failure.
- Payments assume 1 credit = 1 ETB.

## How to run

The platform data is private, so the pipeline can't be reproduced end-to-end from this repo. The unit tests run without it.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # tests that need the data are skipped automatically
```

With access to a database that has the same schema:

```bash
export DATABASE_URL=postgresql+psycopg2://USER:PASSWORD@HOST:5432/DBNAME   # see .env.example
python -m src.data && python -m src.features && python -m src.eda       # data layer
cd modeling && for s in 00_prep 01_batch 02_accept 03_review 04_pricing 05_summary; do python $s.py; done
```

**Expected inputs for the modelling layer.** These are the team's unified analytical tables, in `modeling/data/`:

| File | Grain | Key columns (beyond the feature lists in `00_prep.py`) |
|---|---|---|
| `batch_features.csv` | one row per batch assignment | `assignment_id, contributor_id, task_id, batch_created_date, dead_line, user_created_date, birth_date, n_micro_tasks_in_batch, max_micro_task_per_contributor, is_completed, is_abandoned, is_ongoing` |
| `assignment_features.csv` | one row per submission | `data_set_id, contributor_id, user_id, task_id, submitted_at, reviewed_at, label_accepted (1/0/NaN=pending), audio_duration_clean, req_dialects (JSON), dialect_id, language_id` |
| `task_features.csv` | one row per task | `task_id, task_type, max_micro_task_per_contributor` |

The review model also reads `data/analytical/review_level.csv`, `task_catalog.csv` and `user_profile.csv`, which `src/data.py` produces. Trained models and per-row predictions go to `modeling/artifacts/` (gitignored).

## Repository structure

```
src/                 data layer: SQL extraction, baselines, leakage-safe features, EDA/audit
reports/             data-layer reports (aggregates only)
modeling/
  asof.py            strictly-before merge_asof helpers
  00_prep.py         model frames + leakage audit
  01_batch.py        completion / abandonment models
  02_accept.py       acceptance model
  03_review.py       review-decision model + per-reviewer calibration
  04_pricing.py      batch-size policy, payments, suitability
  05_summary.py      summary report
  reports/           model reports (aggregates; reviewer ids pseudonymised)
tests/               unit tests (as-of helpers, policy, metrics, pipelines) + data-gated smoke tests
```

## Context

This project was the Week-3 group assignment of the **gheero AI/ML Residency (2026)**. Platform, organisation and personal identifiers have been removed.

## License

MIT, © 2026 Henok. See [LICENSE](LICENSE).

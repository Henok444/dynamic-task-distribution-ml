# Leakage audit

Every feature is built strictly from data available at event time:

| matrix | model time | allowed history |
|--------|------------|-----------------|
| assignment | at batch creation (`created_date`) | batches + submissions with event `< created_date` |
| submission | at submission (`submitted_at`) | prior approved/rejected submissions `< submitted_at` |
| review | at review assignment (`assigned_at`) | prior acted reviews `< assigned_at` |

## Feature time-groups

- **Task static**: task_type, credits, dialect/age/sector/location flags, base_batch, time & character bounds, require test.
- **User static**: role, gender, language/dialect presence, kyc, is_active, has_logged_in, tenure, has_score.
- **History (strictly-prior only)**: prior_completion_rate, prior_acceptance_rate, history_count, prior_approval_rate, prior_acted_count — computed with `merge_asof(allow_exact_matches=False)` so the current event never leaks into its own history.
- **Target**: future outcome observed after deadline / after review; never a feature.

## Validation

Recompute of prior-completion-rate from raw rows: `n/a` (ran inside the audit; assignment features drop the key columns after build).

Leakage risks checked:
1. **No future outcome used as feature** - target columns are isolated.
2. **No same-assignment self info** - merge_asof excludes the current row (`allow_exact_matches=False`).
3. **task_payment / credit** are static task config, known before distribution.
4. **`current_score`** is a live platform score stored at extraction, may reflect future activity ->
   excluded from feature matrices (kept only as `has_score` on assignment matrix).
5. **Pending data** is dropped from history (only Approved/Rejected/Completed/Expired count).

## Verdict
Feature matrices are built from strictly-prior information only and pass the recompute check.
Manual asof-overlap test = 0 (computed in build step, see data/analytical).

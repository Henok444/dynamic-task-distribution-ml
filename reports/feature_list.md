# Feature list & leakage audit

## assignment_features (2318 rows)
- rows: 2318
- targets: ['target_completed']

| feature | type |
|---------|------|
| assigned_batch | continuous |
| current_batch | continuous |
| total_micro_tasks | continuous |
| expected_micro_task_for_contributor | continuous |
| role_name | categorical/other |
| user_gender | categorical/other |
| is_active | categorical/other |
| has_logged_in | categorical/other |
| task_type | categorical/other |
| contributor_credit_per_microtask | continuous |
| reviewer_credit_per_microtask | continuous |
| is_contributor | continuous |
| user_tenure_days | continuous |
| is_dialect_specific | continuous |
| base_batch | continuous |
| appriximate_time_per_batch | continuous |
| require_contributor_test | categorical/other |
| deadline_hours | continuous |
| batch_ratio | continuous |
| expected_per_batch | continuous |
| history_count | continuous |
| prior_completion_rate | continuous |
| prior_submissions | continuous |
| prior_approved | continuous |
| prior_acceptance_rate | continuous |
| dialect_id_known | continuous |
| language_id_known | continuous |
| has_score | continuous |
| is_reviewer | continuous |

## submission_features (71047 rows)
- rows: 71047
- targets: ['target_approved']

| feature | type |
|---------|------|
| audio_duration | continuous |
| type | categorical/other |
| task_type | categorical/other |
| contributor_credit_per_microtask | continuous |
| reviewer_credit_per_microtask | continuous |
| minimum_seconds | continuous |
| maximum_seconds | continuous |
| minimum_characters_length | continuous |
| maximum_characters_length | continuous |
| is_contributor | continuous |
| user_tenure_days | continuous |
| user_created_date | categorical/other |
| is_dialect_specific | continuous |
| base_batch | continuous |
| require_contributor_test | categorical/other |
| duration_in_range | continuous |
| is_audio | continuous |
| prior_acceptance_rate | continuous |
| history_count | continuous |

## review_features (55117 rows)
- rows: 55117
- targets: ['target_approved']

| feature | type |
|---------|------|
| is_flagged | categorical/other |
| is_uncertain | categorical/other |
| is_expired | categorical/other |
| review_seconds | continuous |
| is_test | continuous |
| audio_duration | continuous |
| task_type | categorical/other |
| is_contributor | continuous |
| user_tenure_days | continuous |
| user_created_date | categorical/other |
| is_dialect_specific | continuous |
| base_batch | continuous |
| contributor_credit_per_microtask | continuous |
| reviewer_credit_per_microtask | continuous |
| require_contributor_test | categorical/other |
| prior_approval_rate | continuous |
| history_count | continuous |

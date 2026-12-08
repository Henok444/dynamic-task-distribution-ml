# EDA report

Generated 2026-08-07 19:43.

## Population

- users: **698**
- contributors: **654**, reviewers: **23** ({'Contributor': 654, 'Reviewer': 23, 'Facilitator': 13, 'QualityAssurance': 5, 'ProjectManager': 2, 'SuperAdmin': 1})
- tasks: **36** across 3 projects
- task types: {'text-audio': 21, 'text-text': 15}

## Volumes & primary outcomes

- task distributions (batches): **2,318**
- microtask submissions: **71,047**
- review actions: **55,117**

- batch completion rate: 29.4% (n=2,053)
- submission acceptance rate: 70.6% (n=46,475)
- reviewer approval decision rate: 71.3% (n=48,232)

## Assignment data

- status: Expired=1450, Completed=603, New=191, InProgress=74
- batch size: median 10, mean 18, max 100

## Submission data

- audio submissions: 58,387, text: 12,660
- audio duration (s): median 14.2, mean 14.4

## Feature matrix completeness (non-null %)

-  submission | maximum_characters_length      |   17.8%
-  submission | minimum_characters_length      |   22.8%
-      review | prior_approval_rate            |   36.2%
-  assignment | prior_acceptance_rate          |   61.2%
-  submission | target_approved                |   65.4%
-      review | audio_duration                 |   74.0%
-  assignment | prior_completion_rate          |   80.5%
-  submission | maximum_seconds                |   82.2%
-  submission | audio_duration                 |   82.2%
-  submission | minimum_seconds                |   82.2%
-  submission | prior_acceptance_rate          |   83.0%
-      review | review_seconds                 |   87.5%
-      review | target_approved                |   87.5%
-  assignment | target_completed               |   88.6%

- assignment matrix: 2,318 rows, 30 cols, missing target rows=265
- submission matrix: 71,047 rows, 20 cols, missing target rows=24,572
- review matrix: 55,117 rows, 18 cols, missing target rows=6,885


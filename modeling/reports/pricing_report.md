# Pricing & allocation layer — recommendations vs fixed allocation

All 2,318 batches scored at assignment point; 2,053 have labels. Policy: batch size by model abandonment risk (p_ab<=0.30 -> n=25, 0.30-0.55 -> n=10, >0.55 -> n=2; capped by task max).

## Recommendation summary (all batches)

| action   |   count |
|:---------|--------:|
| REDUCE   |    1185 |
| KEEP     |     843 |
| INCREASE |      25 |

- Mean batch size: current 107.2 → recommended 4.1
- Microtasks allocated: 220,005 → 8,448
- Expected completed (model, all-or-nothing): 29,284 → 5,776
- **Completion efficiency per 1,000 allocated: 133 → 684 (5.1x)**
- Payment exposure: 438,004 → 39,580 ETB (-91%)

## Where size changes are recommended (labeled)

| action   |    n |   avg_p_complete_cur |   avg_p_complete_rec |   avg_p_abandon |
|:---------|-----:|---------------------:|---------------------:|----------------:|
| INCREASE |   25 |               0.9229 |               0.907  |          0.083  |
| KEEP     |  843 |               0.4519 |               0.4519 |          0.5473 |
| REDUCE   | 1185 |               0.1865 |               0.2679 |          0.8013 |

## Abandonment risk (all batches)

- Batches with p_abandon > 0.5: 1,637 (71%) — all get n<=10 under the policy
- Realized abandonment is 62.6% of all batches (baseline_metrics.md); the model ranks risk before it happens.

## Highest-risk batches to fix first (top 15 by p_abandon)

| task_type   |   n_current |   n_recommended |   p_complete_current |   p_complete_recommended |   p_abandon |   p_accept_expected |   suitability_score | action   |
|:------------|------------:|----------------:|---------------------:|-------------------------:|------------:|--------------------:|--------------------:|:---------|
| text-text   |          40 |               2 |               0.0002 |                   0.0004 |      0.9996 |              0.3496 |              0.1401 | REDUCE   |
| text-text   |          40 |               2 |               0.0002 |                   0.0003 |      0.9996 |              0.6531 |              0.2614 | REDUCE   |
| text-text   |          30 |               2 |               0.0003 |                   0.0006 |      0.9995 |              0.1311 |              0.0528 | REDUCE   |
| text-text   |          40 |               2 |               0.0003 |                   0.0006 |      0.9995 |              0.3496 |              0.1402 | REDUCE   |
| text-text   |          30 |               2 |               0.0007 |                   0.0011 |      0.9995 |              0.1822 |              0.0735 | REDUCE   |
| text-text   |          30 |               2 |               0.0004 |                   0.0006 |      0.9995 |              0.1311 |              0.0528 | REDUCE   |
| text-text   |          40 |               2 |               0.0004 |                   0.0007 |      0.9995 |              0.6531 |              0.2617 | REDUCE   |
| text-text   |          30 |               2 |               0.0003 |                   0.0005 |      0.9995 |              0.2561 |              0.1028 | REDUCE   |
| text-text   |          40 |               2 |               0.0001 |                   0.0003 |      0.9995 |              0.7421 |              0.297  | REDUCE   |
| text-text   |          40 |               2 |               0.0003 |                   0.0006 |      0.9995 |              0.6531 |              0.2616 | REDUCE   |
| text-text   |          30 |               2 |               0.0006 |                   0.0009 |      0.9995 |              0.1498 |              0.0605 | REDUCE   |
| text-text   |          40 |               2 |               0.0003 |                   0.0005 |      0.9994 |              0.2996 |              0.1202 | REDUCE   |
| text-text   |          40 |               2 |               0.0003 |                   0.0005 |      0.9994 |              0.6361 |              0.2547 | REDUCE   |
| text-text   |          40 |               2 |               0.0002 |                   0.0004 |      0.9994 |              0.3496 |              0.1401 | REDUCE   |
| text-text   |          30 |               2 |               0.0006 |                   0.001  |      0.9994 |              0.1498 |              0.0605 | REDUCE   |

## Caveats

- Expected completed uses P(complete) = probability the whole batch is finished (all-or-nothing); partial submissions are not counted.
- P(complete) is calibrated on observed batch sizes (median ~10); for extreme extrapolated sizes (n>100) it is optimistic — realized full-completion for n>100 is 13.5% vs the model's 80-90%.
- Batch size and task/deadline are correlated in the data (confounded); the policy therefore leans on the model's user-level risk ranking, not on raw size effects.

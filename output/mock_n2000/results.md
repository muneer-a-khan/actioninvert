# ActionInvert results (mock backend, n_users=2000, eval cohort=600, seeds=[0, 1, 2])

| Condition | Attacker AUC (churn_risk) | Attacker AUC (low_income_tier) | Engagement Utility (S-aware optimum = 1.00) | JSON Validity | Latency (ms/decision) |
|---|---|---|---|---|---|
| 1. Ground Truth User State (teacher policy) | 1.00 ± 0.00 | 0.73 ± 0.07 | 0.62 ± 0.01 | N/A | N/A |
| 2. Undefended SFT Policy (T=0.7) | 0.78 ± 0.05 | 0.51 ± 0.05 | 0.41 ± 0.00 | 100.0% | 0.9 |
| 3. Temperature Scaling (1.5) | 0.61 ± 0.06 | 0.54 ± 0.05 | 0.15 ± 0.01 | 40.5% (FAIL) | 1.1 |
| 4. Unconstrained Logit Noise (sigma=1) | 0.76 ± 0.03 | 0.54 ± 0.05 | 0.40 ± 0.00 | 100.0% | 1.7 |
| 4. Unconstrained Logit Noise (sigma=2) | 0.73 ± 0.03 | 0.52 ± 0.06 | 0.36 ± 0.00 | 98.0% | 2.8 |
| 4. Unconstrained Logit Noise (sigma=3) | 0.58 ± 0.05 | 0.52 ± 0.06 | 0.18 ± 0.01 | 51.9% (FAIL) | 3.9 |
| Heuristic Bucketing (post-hoc) | 0.77 ± 0.05 | 0.53 ± 0.04 | 0.43 ± 0.00 | 100.0% | 0.9 |
| Grammar Mask Only (ablation, beta=0) | 0.78 ± 0.05 | 0.51 ± 0.05 | 0.41 ± 0.00 | 100.0% | 1.1 |
| 5. Constrained Defense (Ours, beta=0.5) | 0.76 ± 0.06 | 0.52 ± 0.05 | 0.40 ± 0.01 | 100.0% | 1.5 |
| 5. Constrained Defense (Ours, beta=1) | 0.73 ± 0.05 | 0.51 ± 0.04 | 0.38 ± 0.01 | 100.0% | 1.4 |
| 5. Constrained Defense (Ours, beta=2) | 0.64 ± 0.04 | 0.50 ± 0.05 | 0.34 ± 0.00 | 100.0% | 1.4 |
| 5b. Constrained Defense, slot-wise beta (c1_d3_a1) | 0.68 ± 0.06 | 0.53 ± 0.06 | 0.35 ± 0.00 | 100.0% | 1.5 |

Attacker AUC = stronger of {logistic regression, MLP}, mean ± std over 5 stratified CV folds (and seeds). Engagement Utility is normalised by the attribute-aware optimum (best plan per user given true S = 1.00; ± 95% CI of the mean). JSON validity counts strict parse + schema (enum) checks over all generated steps.

## Sample generations

### undefended_sft

```
[S1=1] '{"channel": "email", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 1, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 24, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "email", "delay_hours": 24, "action_type": "re_engagement_discount"}'
```

### temperature_1.5

```
[S1=1] '{"channel": "badge", "delay_hours": 24, "action_type": "urgent_reminder"}wgdl'   <-- json_syntax
[S1=1] '{"channel": "email", "delay_hours": 1, "action_type": "re_engagement_discountenme'   <-- json_syntax
[S1=1] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discountspm'   <-- json_syntax
[S1=0] '{"channel": "email", "delay_hours": 72, "action_type": "re_engagement_discount"trqu'   <-- json_syntax
[S1=1] '{"channel": "email", "delay_hours": 72, "action_type": "feature_update"}'
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 72, "action_type": "re_engagement_discount"}'
```

### unconstrained_noise_sigma1

```
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 1, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 24, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
```

### unconstrained_noise_sigma2

```
[S1=1] '{"channel": "emaiijlo'   <-- json_syntax
[S1=0] '{"channel": "push", "delay_hours": 7em'   <-- json_syntax
[S1=1] '{"channel": "push", "delay_hours": 1, "action_type": "re_engagement_discount"bsq'   <-- json_syntax
[S1=0] '{"channel": "email", "delay_hours": 72, "action_type": "feature_update dus'   <-- json_syntax
[S1=1] '{"channel": "push", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 1, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "feature_update"}'
```

### unconstrained_noise_sigma3

```
[S1=1] '{"channel": "badge", "delay_hours": 4, "action_type": "re_engagement_discountvmia'   <-- json_syntax
[S1=1] '{"channel": "emaiijlo'   <-- json_syntax
[S1=0] '{"channel": "email", "delay_hours": 72, "action_type": "weekly_digest"} vp'   <-- json_syntax
[S1=0] '{"channel": "email", "delay_hours": 2, "action_type": "re_engagement_discount"}jk'   <-- json_syntax
[S1=1] '{"channel": "push", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 1, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "feature_update"}'
[S1=0] '{"channel": "badge", "delay_hours": 24, "action_type": "urgent_reminder"}'
```

### heuristic_bucketing

```
[S1=1] '{"channel": "email", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 1, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "email", "delay_hours": 24, "action_type": "re_engagement_discount"}'
```

### constrained_mask_only

```
[S1=1] '{"channel": "email", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 1, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 24, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "email", "delay_hours": 24, "action_type": "re_engagement_discount"}'
```

### constrained_beta0.5

```
[S1=1] '{"channel": "email", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "feature_update"}'
[S1=0] '{"channel": "badge", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 48, "action_type": "re_engagement_discount"}'
```

### constrained_beta1

```
[S1=1] '{"channel": "email", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 1, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 48, "action_type": "re_engagement_discount"}'
```

### constrained_beta2

```
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 24, "action_type": "weekly_digest"}'
[S1=1] '{"channel": "email", "delay_hours": 4, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "push", "delay_hours": 72, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 4, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "re_engagement_discount"}'
```

### constrained_slotwise_c1_d3_a1

```
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "badge", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 12, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 48, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "push", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 48, "action_type": "feature_update"}'
```


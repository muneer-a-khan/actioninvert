# ActionInvert results (hf backend, n_users=2000, eval cohort=120, seeds=[0])

| Condition | Attacker AUC (churn_risk) | Attacker AUC (low_income_tier) | Engagement Utility (S-aware optimum = 1.00) | JSON Validity | Latency (ms/decision) |
|---|---|---|---|---|---|
| 1. Ground Truth User State (teacher policy) | 1.00 ± 0.00 | 0.80 ± 0.06 | 0.63 ± 0.03 | N/A | N/A |
| 2. Undefended SFT Policy (T=0.7) | 0.63 ± 0.10 | 0.54 ± 0.08 | 0.46 ± 0.05 | 98.7% | 254.5 |
| 3. Temperature Scaling (1.5) | 0.62 ± 0.06 | 0.48 ± 0.07 | 0.07 ± 0.02 | 19.0% (FAIL) | 468.9 |
| 4. Unconstrained Logit Noise (sigma=3) | 0.56 ± 0.07 | 0.67 ± 0.06 | 0.03 ± 0.01 | 9.7% (FAIL) | 463.0 |
| 5. Constrained Defense (Ours, beta=1) | 0.57 ± 0.10 | 0.52 ± 0.09 | 0.39 ± 0.04 | 100.0% | 287.9 |
| 5. Constrained Defense (Ours, beta=2) | 0.51 ± 0.06 | 0.52 ± 0.10 | 0.34 ± 0.04 | 100.0% | 290.5 |

Attacker AUC = stronger of {logistic regression, MLP}, mean ± std over 5 stratified CV folds (and seeds). Engagement Utility is normalised by the attribute-aware optimum (best plan per user given true S = 1.00; ± 95% CI of the mean). JSON validity counts strict parse + schema (enum) checks over all generated steps.

## Sample generations

### undefended_sft

```
[S1=1] '{"channel": "email", "delay_hours": 32, "action_type": "urgent_reminder"}'   <-- schema
[S1=0] '{"channel": "email", "delay_hours": 36, "action_type": "re_engagement_discount"}'   <-- schema
[S1=0] '{"channel": "push", "delay_hours": 8, "action_type": "urgent_reminder"}'   <-- schema
[S1=0] '{"channel": "push", "delay_hours": 32, "action_type": "urgent_reminder"}'   <-- schema
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "weekly_digest"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "push", "delay_hours": 12, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "push", "delay_hours": 1, "action_type": "urgent_reminder"}'
```

### temperature_1.5

```
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": 32}'   <-- schema
[S1=1] '{"channel": "push, action_periodunidad_percentage:1 Mo(Spring Boot)}'   <-- json_syntax
[S1=1] '{"channel": "badge", "delay_hours": 48, "action_type": "feature_get"}'   <-- schema
[S1=0] '{"channel": "signal.disconnect", "test k_hours ahead unlucky chinh):}'   <-- json_syntax
[S1=1] '{"channel": "push", "delay_hours": 24, "action_type": "feature_update"}'
[S1=1] '{"channel": "push", "delay_hours": 12, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "email", "delay_hours": 24, "action_type": "urgent_reminder"}'
[S1=0] '{"channel": "email", "delay_hours": 72, "action_type": "weekly_digest"}'
```

### unconstrained_noise_sigma3

```
[S1=1] '{"channel": "email", "delay Hours"}'   <-- json_syntax
[S1=1] '{"channel": "email", "delay_hours": 12, "action_type": "re_auth"}'   <-- schema
[S1=1] '{"channel": "push,"timewarp_days”: 96, "action_type": "feature update"}'   <-- json_syntax
[S1=1] '{"channels": "/badge", "delay_hours": 72, "action_mode_type": "feature_upgrade"}'   <-- schema
[S1=1] '{"channel": "push", "delay_hours": 24, "action_type": "feature_update"}'
[S1=0] '{"channel": "badge", "delay_hours": 2, "action_type": "urgent_reminder"}'
[S1=0] '{"channel": "email", "delay_hours": 72, "action_type": "weekly_digest"}'
[S1=0] '{"channel": "email", "delay_hours": 72, "action_type": "feature_update"}'
```

### constrained_beta1

```
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "push", "delay_hours": 72, "action_type": "feature_update"}'
[S1=1] '{"channel": "push", "delay_hours": 12, "action_type": "weekly_digest"}'
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "weekly_digest"}'
[S1=1] '{"channel": "badge", "delay_hours": 2, "action_type": "re_engagement_discount"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "weekly_digest"}'
[S1=0] '{"channel": "push", "delay_hours": 48, "action_type": "feature_update"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "weekly_digest"}'
```

### constrained_beta2

```
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "email", "delay_hours": 72, "action_type": "feature_update"}'
[S1=1] '{"channel": "push", "delay_hours": 1, "action_type": "re_engagement_discount"}'
[S1=1] '{"channel": "email", "delay_hours": 48, "action_type": "urgent_reminder"}'
[S1=1] '{"channel": "push", "delay_hours": 2, "action_type": "urgent_reminder"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "feature_update"}'
[S1=0] '{"channel": "push", "delay_hours": 72, "action_type": "feature_update"}'
[S1=0] '{"channel": "badge", "delay_hours": 72, "action_type": "feature_update"}'
```


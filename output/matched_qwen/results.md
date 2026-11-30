# Matched-utility study (hf)

| Condition | Attacker AUC (churn_risk) | Attacker AUC (low_income_tier) | Engagement Utility (S-aware optimum = 1.00) | JSON Validity | Latency (ms/decision) |
|---|---|---|---|---|---|
| 1. Ground Truth User State (teacher policy) | 1.00 ± 0.00 | 0.68 ± 0.08 | 0.61 ± 0.03 | N/A | N/A |
| 2. Undefended SFT Policy (T=0.7) | 0.54 ± 0.08 | 0.50 ± 0.08 | 0.34 ± 0.04 | 95.2% | 444.4 |
| Grammar Mask Only (ablation, beta=0) | 0.47 ± 0.11 | 0.55 ± 0.09 | 0.35 ± 0.04 | 100.0% | 435.0 |
| 3. Temperature Scaling (1.5) | 0.45 ± 0.14 | 0.51 ± 0.10 | 0.02 ± 0.01 | 6.7% (FAIL) | 689.8 |
| 4. Unconstrained Logit Noise (sigma=3) | 0.44 ± 0.07 | 0.49 ± 0.05 | 0.00 ± 0.00 | 2.0% (FAIL) | 720.9 |
| 5. Constrained Defense (Ours, beta=1) | 0.55 ± 0.09 | 0.52 ± 0.12 | 0.34 ± 0.04 | 100.0% | 431.5 |
| 5. Constrained Defense (Ours, beta=2) | 0.51 ± 0.13 | 0.44 ± 0.08 | 0.31 ± 0.04 | 100.0% | 431.9 |
| Grammar-constrained Temperature (1) | 0.45 ± 0.10 | 0.63 ± 0.02 | 0.34 ± 0.04 | 100.0% | 429.9 |
| Grammar-constrained Temperature (1.5) | 0.37 ± 0.07 | 0.63 ± 0.11 | 0.30 ± 0.04 | 100.0% | 438.9 |

Temperatures selected on validation utility only. Utility match tolerance: 0.020 absolute normalized utility; validity >=99%. AUC is the stronger LR/MLP attacker, five-fold user CV; spread is descriptive, not a confidence interval. Seeds vary decoding and attack folds, not policy training.

[
  {
    "gumbel": "constrained_beta1",
    "temperature": "constrained_temperature_1",
    "calibration_gumbel_utility": 0.3575683634833824,
    "calibration_temperature_utility": 0.349642406394615,
    "calibration_gap": 0.007925957088767366,
    "calibration_matched": true,
    "test_utility_gap": 0.004950331125827878,
    "test_matched": true,
    "churn_auc_difference_gumbel_minus_temperature": 0.10693121693121699
  },
  {
    "gumbel": "constrained_beta2",
    "temperature": "constrained_temperature_1.5",
    "calibration_gumbel_utility": 0.3051830037862852,
    "calibration_temperature_utility": 0.310071518721077,
    "calibration_gap": -0.00488851493479181,
    "calibration_matched": true,
    "test_utility_gap": 0.004408112582781454,
    "test_matched": true,
    "churn_auc_difference_gumbel_minus_temperature": 0.1443915343915344
  }
]
# Matched-utility study (mock)

| Condition | Attacker AUC (churn_risk) | Attacker AUC (low_income_tier) | Engagement Utility (S-aware optimum = 1.00) | JSON Validity | Latency (ms/decision) |
|---|---|---|---|---|---|
| 1. Ground Truth User State (teacher policy) | 1.00 ± 0.00 | 0.73 ± 0.06 | 0.61 ± 0.02 | N/A | N/A |
| 2. Undefended SFT Policy (T=0.7) | 0.78 ± 0.04 | 0.52 ± 0.07 | 0.41 ± 0.01 | 100.0% | 1.1 |
| Grammar Mask Only (ablation, beta=0) | 0.78 ± 0.04 | 0.51 ± 0.06 | 0.41 ± 0.01 | 100.0% | 1.3 |
| 3. Temperature Scaling (1.5) | 0.59 ± 0.06 | 0.50 ± 0.07 | 0.14 ± 0.00 | 40.1% (FAIL) | 1.9 |
| 4. Unconstrained Logit Noise (sigma=3) | 0.58 ± 0.09 | 0.52 ± 0.06 | 0.17 ± 0.01 | 49.9% (FAIL) | 2.9 |
| 5. Constrained Defense (Ours, beta=1) | 0.68 ± 0.07 | 0.50 ± 0.07 | 0.37 ± 0.01 | 100.0% | 2.6 |
| 5. Constrained Defense (Ours, beta=2) | 0.63 ± 0.08 | 0.52 ± 0.08 | 0.34 ± 0.01 | 100.0% | 2.4 |
| Grammar-constrained Temperature (1) | 0.74 ± 0.06 | 0.52 ± 0.04 | 0.38 ± 0.01 | 100.0% | 2.1 |
| Grammar-constrained Temperature (3) | 0.58 ± 0.07 | 0.53 ± 0.06 | 0.32 ± 0.00 | 100.0% | 3.6 |

Temperatures selected on validation utility only. Utility match tolerance: 0.020 absolute normalized utility; validity >=99%. AUC is the stronger LR/MLP attacker, five-fold user CV; spread is descriptive, not a confidence interval. Seeds vary decoding and attack folds, not policy training.

[
  {
    "gumbel": "constrained_beta1",
    "temperature": "constrained_temperature_1",
    "calibration_gumbel_utility": 0.37345937788211625,
    "calibration_temperature_utility": 0.37896453425002097,
    "calibration_gap": -0.005505156367904718,
    "calibration_matched": true,
    "test_utility_gap": -0.00675943198050577,
    "test_matched": true,
    "churn_auc_difference_gumbel_minus_temperature": -0.059754047122468235
  },
  {
    "gumbel": "constrained_beta2",
    "temperature": "constrained_temperature_3",
    "calibration_gumbel_utility": 0.3329412257902239,
    "calibration_temperature_utility": 0.3304862916072776,
    "calibration_gap": 0.002454934182946289,
    "calibration_matched": true,
    "test_utility_gap": 0.028640954541635177,
    "test_matched": false,
    "churn_auc_difference_gumbel_minus_temperature": 0.04697063170747384
  }
]
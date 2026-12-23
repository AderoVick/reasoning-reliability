# Summary tables

## Reasoners (large-sample description)

| Reasoner | Accuracy | Correct with valid reasoning | Invalid share among correct | Compensation | Chance | Rationalization |
|---|---:|---:|---:|---:|---:|---:|
| careful | 92.7% | 86.8% | 6.4% | 5.0% | 0.9% | 0.5% |
| recall | 87.8% | 73.5% | 16.3% | 7.3% | 1.3% | 7.7% |
| sloppy | 83.3% | 62.0% | 25.6% | 20.5% | 2.3% | 2.9% |

## Verifiers on correct answers (realistic regime)

| Reasoner | Verifier | Sensitivity | False-alarm rate |
|---|---|---:|---:|
| careful | checker | 72.5% | 2.0% |
| careful | judge | 73.4% | 7.5% |
| careful | resolver | 78.5% | 5.3% |
| recall | checker | 74.9% | 2.0% |
| recall | judge | 77.1% | 7.4% |
| recall | resolver | 83.3% | 5.2% |
| sloppy | checker | 75.0% | 2.0% |
| sloppy | judge | 74.6% | 7.2% |
| sloppy | resolver | 77.0% | 5.0% |

## Estimators, independent verifiers

| Method | careful: bias (pp) | careful: coverage | careful: CI width (pp) | recall: bias (pp) | recall: coverage | recall: CI width (pp) | sloppy: bias (pp) | sloppy: coverage | sloppy: CI width (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy only (assume all valid) | -6.29 | 0.0% | 0.00 | -16.35 | 0.0% | 0.00 | -25.67 | 0.0% | 0.00 |
| Checker flags as truth | +1.23 | 39.3% | 2.40 | -1.57 | 61.4% | 3.32 | -4.17 | 0.1% | 3.94 |
| Judge flags as truth | +7.14 | 0.0% | 3.10 | +2.65 | 16.2% | 3.67 | -1.59 | 70.6% | 4.10 |
| Majority of 3 verifiers | -0.23 | 99.8% | 2.17 | -2.04 | 23.8% | 3.27 | -3.75 | 0.1% | 3.97 |
| Judge, misclassification-corrected | -0.03 | 95.1% | 10.79 | -0.11 | 95.6% | 12.64 | +0.04 | 95.7% | 13.75 |
| Latent class model (no audit) | +0.02 | 98.3% | 3.79 | +0.09 | 98.0% | 5.36 | +0.05 | 98.7% | 6.43 |
| Expert audit, simple random | +0.03 | 96.9% | 7.90 | -0.02 | 96.6% | 11.73 | -0.02 | 95.8% | 13.80 |
| Latent class + audit labels | +0.01 | 99.1% | 3.18 | +0.05 | 99.4% | 4.66 | +0.01 | 99.4% | 5.55 |
| Two-phase audit, proportional | -0.02 | 98.6% | 4.46 | -0.02 | 96.3% | 5.91 | +0.03 | 95.9% | 6.63 |
| Two-phase audit, model-guided | -0.00 | 99.6% | 3.89 | +0.02 | 99.2% | 5.28 | +0.02 | 99.8% | 6.04 |

## Estimators, realistic verifiers

| Method | careful: bias (pp) | careful: coverage | careful: CI width (pp) | recall: bias (pp) | recall: coverage | recall: CI width (pp) | sloppy: bias (pp) | sloppy: coverage | sloppy: CI width (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy only (assume all valid) | -6.30 | 0.0% | 0.00 | -16.33 | 0.0% | 0.00 | -25.64 | 0.0% | 0.00 |
| Checker flags as truth | +0.15 | 97.6% | 2.24 | -2.49 | 9.3% | 3.23 | -4.94 | 0.0% | 3.88 |
| Judge flags as truth | +5.27 | 0.0% | 2.91 | +2.39 | 19.1% | 3.65 | -1.15 | 85.7% | 4.12 |
| Majority of 3 verifiers | -0.53 | 97.2% | 2.12 | -1.91 | 31.6% | 3.28 | -4.19 | 0.0% | 3.94 |
| Judge, misclassification-corrected | +0.14 | 95.5% | 8.36 | +0.84 | 95.3% | 9.35 | +0.06 | 97.8% | 10.31 |
| Latent class model (no audit) | -0.52 | 94.0% | 2.82 | -1.35 | 80.9% | 3.86 | -2.66 | 41.6% | 4.86 |
| Expert audit, simple random | +0.04 | 95.6% | 7.90 | +0.10 | 96.8% | 11.76 | -0.04 | 95.4% | 13.79 |
| Latent class + audit labels | -0.37 | 97.0% | 2.71 | -1.02 | 92.0% | 3.85 | -1.88 | 75.7% | 4.84 |
| Two-phase audit, proportional | +0.02 | 98.5% | 4.37 | +0.03 | 96.9% | 5.50 | -0.11 | 94.6% | 6.51 |
| Two-phase audit, model-guided | -0.01 | 99.6% | 3.84 | -0.02 | 98.9% | 4.83 | -0.04 | 98.5% | 5.84 |

## Audit budget (realistic regime): mean 95% CI width, percentage points

| Reasoner | Method | 50 | 100 | 150 | 200 | 300 | 400 |
|---|---|---:|---:|---:|---:|---:|---:|
| careful | Expert audit, simple random | 14.04 | 9.87 | 7.90 | 6.84 | 5.50 | 4.80 |
| careful | Two-phase audit, proportional | 8.95 | 5.63 | 4.32 | 3.63 | 2.78 | 2.30 |
| careful | Two-phase audit, model-guided | 8.85 | 5.27 | 3.82 | 3.11 | 2.27 | 1.80 |
| recall | Expert audit, simple random | 19.87 | 14.32 | 11.71 | 10.17 | 8.33 | 7.21 |
| recall | Two-phase audit, proportional | 11.20 | 7.06 | 5.51 | 4.61 | 3.48 | 2.92 |
| recall | Two-phase audit, model-guided | 11.00 | 6.61 | 4.91 | 3.90 | 2.88 | 2.25 |
| sloppy | Expert audit, simple random | 23.40 | 16.76 | 13.78 | 12.01 | 9.80 | 8.53 |
| sloppy | Two-phase audit, proportional | 12.96 | 8.36 | 6.56 | 5.43 | 4.25 | 3.52 |
| sloppy | Two-phase audit, model-guided | 12.91 | 7.93 | 5.82 | 4.76 | 3.52 | 2.76 |

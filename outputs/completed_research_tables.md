# Completed research: final joint inference

The primary family contains six original-study contrasts and four teacher-trace confirmation contrasts. The 14-slot correction is the separately specified sensitivity analysis. Development comparisons are not confirmatory.

## Independent teacher-trace confirmation

| Condition | Correct / 1,000 | Accuracy | Wilson 95% CI | Boxed | Token limit | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 467 | 46.70% | [43.60, 49.80]% | 88.20% | 11.30% | 570.39 |
| Trained random | 469 | 46.90% | [43.80, 50.00]% | 88.20% | 11.20% | 565.62 |
| Learned Math basis | 456 | 45.60% | [42.50, 48.70]% | 89.20% | 10.40% | 565.06 |
| Calibrated RLVR | 470 | 47.00% | [43.90, 50.10]% | 88.40% | 10.60% | 571.25 |

The baseline-boxed subset contains 882 problems. Correct counts (baseline / RLVR / random / mathematical): 467 / 456 / 467 / 444.

Unboxed responses count as incorrect. Bootstrap intervals are pointwise, not simultaneous.

## All ten primary contrasts

| Study and contrast | Gains | Regressions | Difference | Paired 95% CI | Exact p | Holm, 10 tests | Holm, 14 slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original MATH: RLVR − baseline | 72 | 78 | -0.60 pp | [-3.00, 1.70] pp | 0.683232 | 1 | 1 |
| Original MATH: RLVR − trained random | 75 | 82 | -0.70 pp | [-3.20, 1.80] pp | 0.632185 | 1 | 1 |
| Original GSM8K: RLVR − baseline | 60 | 214 | -11.68 pp | [-14.03, -9.25] pp | 1.8641e-21 | 1.8641e-20 | 2.60973e-20 |
| Original GSM8K: RLVR − trained random | 73 | 201 | -9.70 pp | [-12.13, -7.28] pp | 5.31804e-15 | 4.25443e-14 | 6.38165e-14 |
| Original MATH: RLVR − learned math basis | 73 | 82 | -0.90 pp | [-3.30, 1.50] pp | 0.520633 | 1 | 1 |
| Original GSM8K: RLVR − learned math basis | 61 | 206 | -10.99 pp | [-13.34, -8.64] pp | 1.43469e-19 | 1.29122e-18 | 1.86509e-18 |
| Teacher MATH: RLVR − baseline | 78 | 75 | +0.30 pp | [-2.10, 2.80] pp | 0.871618 | 1 | 1 |
| Teacher MATH: RLVR − trained random | 79 | 78 | +0.10 pp | [-2.40, 2.60] pp | 1 | 1 | 1 |
| Teacher MATH: RLVR − learned math basis | 85 | 71 | +1.40 pp | [-1.10, 3.80] pp | 0.297934 | 1 | 1 |
| Teacher MATH: RLVR − baseline, boxed subset | 64 | 75 | -1.25 pp | [-3.85, 1.36] pp | 0.396415 | 1 | 1 |

## Prespecified teacher-transfer criteria

| Criterion | Ten-test family | Fourteen-slot sensitivity |
|---|---|---|
| Improves over baseline and random | Not established | Not established |
| Also exceeds learned mathematical directions | Not established | Not established |
| Also improves within baseline-boxed problems | Not established | Not established |
| All four primary comparisons | Not established | Not established |

These criteria do not establish general transfer across model families or source checkpoints. The primary endpoint combines correctness and requested-format compliance.

Joint summary SHA-256: `01ba17d0e8d4dbd8e5ccef971620f55169ce7c376aaf25f40689247301753e77`.

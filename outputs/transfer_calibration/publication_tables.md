# Completed transfer study: publication tables

Source: `summary_learned_control.json`; primary inference uses Holm over six contrasts.

## MATH (n=1000)

| Method | Correct | Accuracy | Wilson 95% CI | Boxed | Token limit |
|---|---:|---:|---:|---:|---:|
| Target baseline | 496/1000 | 49.60% | [46.50, 52.70]% | 89.00% | 10.30% |
| Trained random basis | 497/1000 | 49.70% | [46.60, 52.80]% | 89.40% | 9.90% |
| Trained mathematical basis | 499/1000 | 49.90% | [46.80, 53.00]% | 89.40% | 10.00% |
| Fixed RLVR transfer (c=1) | 474/1000 | 47.40% | [44.30, 50.50]% | 86.50% | 12.30% |
| Calibrated RLVR basis | 490/1000 | 49.00% | [45.90, 52.10]% | 89.10% | 9.80% |

| Contrast | Gains | Regressions | Difference | Paired 95% CI | Exact p | Study Holm p |
|---|---:|---:|---:|---:|---:|---:|
| SVD − target baseline | 72 | 78 | -0.60 pp | [-3.00, 1.70] pp | 0.6832 | 1 |
| SVD − trained random basis | 75 | 82 | -0.70 pp | [-3.20, 1.80] pp | 0.6322 | 1 |
| SVD − trained mathematical basis | 73 | 82 | -0.90 pp | [-3.30, 1.50] pp | 0.5206 | 1 |
| SVD − fixed rlvr transfer (c=1) | 100 | 84 | +1.60 pp | [-1.00, 4.30] pp | 0.2688 | Secondary; unadjusted |

Bootstrap intervals are pointwise, not simultaneous; 10,000 resamples, seed 42.

## GSM8K (n=1319)

| Method | Correct | Accuracy | Wilson 95% CI | Boxed | Token limit |
|---|---:|---:|---:|---:|---:|
| Target baseline | 887/1319 | 67.25% | [64.70, 69.70]% | 95.00% | 0.15% |
| Trained random basis | 861/1319 | 65.28% | [62.70, 67.80]% | 93.03% | 0.15% |
| Trained mathematical basis | 878/1319 | 66.57% | [64.00, 69.10]% | 93.25% | 0.08% |
| Calibrated RLVR basis | 733/1319 | 55.57% | [52.90, 58.20]% | 79.38% | 0.23% |

| Contrast | Gains | Regressions | Difference | Paired 95% CI | Exact p | Study Holm p |
|---|---:|---:|---:|---:|---:|---:|
| SVD − target baseline | 60 | 214 | -11.68 pp | [-14.03, -9.25] pp | 1.864e-21 | 1.118e-20 |
| SVD − trained random basis | 73 | 201 | -9.70 pp | [-12.13, -7.28] pp | 5.318e-15 | 2.127e-14 |
| SVD − trained mathematical basis | 61 | 206 | -10.99 pp | [-13.34, -8.64] pp | 1.435e-19 | 7.173e-19 |

Bootstrap intervals are pointwise, not simultaneous; 10,000 resamples, seed 42.

## Development numerical audit

Baseline development NLL: 0.687942706.

| Condition | Adapter NLL | Merged NLL | Merge change | Verified saved tensors |
|---|---:|---:|---:|---:|
| Calibrated RLVR basis | 0.658832721 | 0.658712888 | -0.000119833 | 338 |
| Trained random basis | 0.682114323 | 0.682096848 | -0.000017474 | 338 |
| Trained mathematical basis | 0.676941469 | 0.676962160 | +0.000020691 | 338 |
| Fixed RLVR transfer (c=1) | 0.692624454 | 0.692533609 | -0.000090845 | 338 |

Original unscaled FP16 diagnostic (preserved for comparison with the precision audit below):

| Basis | Unit-Frobenius gradient projection norm | Intended update norm | Descent cosine | Initial derivative along selected update |
|---|---:|---:|---:|---:|
| Calibrated RLVR basis | 0.0486601 | 2.33054 | 0.352877 | -0.0400177 |
| Trained random basis | 0.00797463 | 2.16891 | 0.341857 | -0.00591284 |
| Trained mathematical basis | 0.0100325 | 2.42454 | 0.472645 | -0.0114967 |

Post-confirmation numerical audit, same 64 development examples and zero-update target:

| Basis | Norm at loss scale 1024 | Norm at loss scale 4096 | Relative vector change, 1024 vs 4096 | Relative vector change, unscaled vs 4096 |
|---|---:|---:|---:|---:|
| Calibrated RLVR basis | 0.04943926 | 0.04943672 | 0.0006140156 | 0.09957915 |
| Trained random basis | 0.007959471 | 0.007959395 | 0.000560514 | 0.07372668 |
| Trained mathematical basis | 0.009904344 | 0.009903454 | 0.001592436 | 0.3317408 |

Gradient measurements use only the 64 development examples and the zero-update target; they do not establish finite-step accuracy or causal transfer.

Benchmarks beating baseline and random under the six-test correction: none.

Benchmarks additionally beating the learned mathematical basis: none.

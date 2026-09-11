# Completed follow-up development decisions

These are exposed development sets used for fixed advance rules. Their accuracies are not fresh confirmation and should only be compared within each study.

| Study | Target | n | Baseline | RLVR | Random | Mathematical | Advance |
|---|---|---:|---:|---:|---:|---:|---|
| Fixed input, learned output | Instruct | 100 | 46/100 | 22/100 | 21/100 | 22/100 | Failed; reserve unused |
| Fixed weight transfer | General base, common configuration | 50 | 0/50 | 1/50 | 0/50 | 1/50 | Failed; reserve unused |
| Teacher-trace scalar calibration | Instruct | 100 | 46/100 | 52/100 | 46/100 | 51/100 | Passed; fresh test required |

## Fixed input, learned output

| Condition | Boxed | Token limit | Mean tokens | Median tokens |
|---|---:|---:|---:|---:|
| baseline | 86/100 | 14/100 | 567.73 | 522 |
| svd | 96/100 | 1/100 | 182.69 | 125.5 |
| random | 94/100 | 3/100 | 240.97 | 158 |
| math_basis | 93/100 | 6/100 | 244.62 | 151 |

## Fixed weight transfer

| Condition | Boxed | Token limit | Mean tokens | Median tokens |
|---|---:|---:|---:|---:|
| baseline | 6/50 | 42/50 | 921.36 | 1024 |
| svd | 8/50 | 43/50 | 951.04 | 1024 |
| random | 6/50 | 43/50 | 938.72 | 1024 |
| math_basis | 8/50 | 40/50 | 893.06 | 1024 |

## Teacher-trace scalar calibration

| Condition | Boxed | Token limit | Mean tokens | Median tokens |
|---|---:|---:|---:|---:|
| baseline | 86/100 | 14/100 | 567.73 | 522 |
| svd | 88/100 | 11/100 | 562.24 | 527 |
| random | 88/100 | 12/100 | 568.26 | 517 |
| math_basis | 87/100 | 13/100 | 558.65 | 499 |

Development baselines for the fixed-input and teacher-trace studies reuse the same 100 saved responses. The general-base study generates its own baseline. Counts in this table must not be added as independent test problems.

## Teacher-trace calibration and numerical audit

The fixed 320-attempt teacher budget retained 176 training and 47 development traces. Training has 91,307 completion tokens per epoch; 0 retained traces were truncated.

| Basis | Initial NLL | Selected epoch | Adapter NLL | Merged NLL | Saved tensors checked |
|---|---:|---:|---:|---:|---:|
| svd | 0.274018963 | 2 | 0.260568017 | 0.260574564 | 338 |
| random | 0.274018963 | 2 | 0.272684350 | 0.272691085 | 338 |
| math_basis | 0.274018963 | 2 | 0.270742174 | 0.270718250 | 338 |

Teacher-forced numerical agreement does not establish autoregressive engine equivalence.

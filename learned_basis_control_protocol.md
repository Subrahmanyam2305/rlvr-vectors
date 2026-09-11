# Learned mathematical-basis control — 2026-09-10

This extension is specified before inspecting any fresh MATH or GSM8K outcomes.
The original MATH and GSM8K locks and analyses remain intact as prospective
records. This is an internal research protocol, not an external preregistration.

## Question

Does the imported RLVR basis help more than a non-RLVR learned mathematical
basis under the same target training budget? The existing isotropic random
control does not resolve this question.

## Fixed control

For the same 196 transformer projections, extract leading singular directions
from `Qwen2.5-Math-1.5B − Qwen2.5-1.5B` at the cached revisions already recorded
in the model-configuration audit. This is the mathematical specialization delta.
Normalize each left/right direction to unit norm, and use the corresponding
**original RLVR singular value**. Thus the control matches the nominal operator
norm and scalar parameterization of the original SVD and random conditions.
It imports a learned basis without using the source RLVR update directions.

Extract on CPU in FP32 using deterministic block power iteration (block size 2,
seed 20260910), at least 16 and at most 256 iterations. Stop at relative
leading-value change below 1e-7 and a relative singular-pair residual below 1e-3.
Store all estimates, residuals, convergence flags and model revisions. A finite
iteration estimate is explicitly reported as approximate; no basis is selected
based on generated answer accuracy.

Freeze the target weights and both directions. Fit 196 zero-initialized scalars
using the exact existing 256 training and 64 development-loss examples. Use Adam,
lr 0.05, two epochs, batch 1, accumulation 4, gradient-norm clipping at 1 and
coefficient clipping to [-4,4]. Use the original seed and per-epoch example order.
Choose epoch 0, 1 or 2 by minimum development completion NLL, ties to the earlier
epoch. Do not tune learning rates, bounds, data, basis rank, or training duration.

The control is evaluated regardless of its development or test performance.
There is no new accuracy-based advance rule. Fit nothing on GSM8K. The exact
control factors, selected coefficients, implementation and merged checkpoint
provenance must be locked before control test generation.

## Evaluation

Use the exact existing 1,000 MATH and 1,319 GSM8K problem identities and references.
Use the same target chat prompt and vLLM 0.27.1 configuration: FP16, temperature
zero, repetition penalty 1.1, EOS IDs 151645/151643, max_tokens=1024, input cap
2048, context cap 3072, max_num_seqs=1, no prefix caching and a 256 MiB KV cache.
Independent model processes may share the GPU; each processes one problem at a
time. Complete both samples. Save full responses and regrade every control
response with the unchanged canonical extractor and math-verify implementation.

The original experiments proceed to completion regardless of this control.
Do not inspect partial control accuracy. Keep the original fresh outcomes hidden
until this control's selected coefficients and execution lock are fixed.

## Statistical family and claims

Add two primary contrasts: calibrated RLVR basis versus the learned mathematical
basis on MATH and on GSM8K. The expanded study applies Holm correction across
**six** two-sided exact McNemar tests: SVD versus baseline, trained random and
learned mathematical basis on each of the two benchmarks. Save a new expanded
summary; preserve the original two- and four-contrast summaries unchanged.

A gain over baseline and random supports the narrower claim that this imported
basis helps under the tested training budget. A superiority claim over the
learned mathematical basis additionally requires a positive effect and adjusted
p<0.05 for that third comparison. Report every contrast, including failures and
regressions, and pointwise paired bootstrap intervals (10,000 resamples, seed 42).
Do not use an unplanned control-versus-baseline test to select a replacement
method. This remains one source-target pair and one fit per basis, with a finite
two-epoch training budget rather than optimization to convergence.

# Fixed-input-direction transfer: prospective development follow-up

Written 2026-09-10 after inspecting the completed first MATH confirmation
(SVD 490/1000, baseline 496/1000, random 497/1000). GSM8K outcomes and the
new learned-basis control outcomes have not been inspected. This is a new
development experiment; the first confirmation remains a reported negative result.

## Hypothesis and intervention

The source input direction may be portable even when its output direction is not.
For each of the same 196 projections use
`y = W_target x + sigma * B * ((v.T x) / r)`.
Freeze target weights, v, source sigma, and r; initialize B to zero and learn B.
There are 645,120 trained output entries and 508,928 fixed input entries.
This is a rank-one frozen-input-factor adaptation experiment, related to
[LoRA-FA](https://arxiv.org/abs/2308.03303), not a new optimizer or training-free transfer.

Three conditions use RLVR right singular vectors, isotropic random right vectors,
and Math-minus-general-base right singular vectors. Draw/discard the random left
vector before the random right vector, following the original seed/order exactly.
All conditions retain the corresponding RLVR singular value, so comparisons
isolate directions and are not comparisons against a completely RLVR-free method.

Measure r on the unchanged target using only the 256 training prompts. It is the
square root of mean per-problem mean per-token squared gate plus 1e-8. Use the
same prompts and positions for all three conditions. This equalizes initial
training-prompt gate RMS, not weight norms or future activation distributions.

## Fixed fitting and development decision

Use the original 256 human MATH training solutions and 64 development solutions,
1536-token training cap, two epochs, Adam lr .001, batch one with accumulation
four, global gradient norm clip one, seed 20260910 and original epoch order.
B master parameters are FP32; forward projection is FP16. Use fixed loss scaling
4096, unscale FP32 parameter gradients before clipping/stepping, and cap each
output-vector Euclidean norm at four after each step. Choose epoch 0, 1, or 2
by development completion NLL, ties to earlier epoch. Initial zero-update NLL
must reproduce the original target NLL within 1e-5. Run every condition.

Generate on the first 100 entries of the original frozen MATH1000 order, now
explicitly exposed development data. Reuse its baseline responses. Use the
original vLLM singleton greedy FP16 generation, 1024 new tokens, repetition
penalty 1.1, context 3072, and target EOS IDs. Regrade all saved responses.
Advance only if RLVR-input adaptation has at least five more correct answers
than baseline AND at least three more than matched random on these 100.
Always report the learned mathematical-input control; beating it is a separate,
stronger claim. Development comparisons are selection, not significance evidence.
No hyperparameter sweep or extension after seeing this development result.

Before fitting, reserve 1000 additional MATH test problems by hash seed 20260911,
excluding all MATH500, original train/dev/test, normalized duplicates, and the
published source training prompt. Pin the original dataset revision. Do not
evaluate this reserve unless the advance rule passes. Preserve it if the rule fails.

If the rule passes, freeze all three selected fits and evaluate baseline plus
three conditions on the reserve. GSM8K replication is eligible only if its
original outcomes remain uninspected until this development decision is fixed.
Use six new paired exact McNemar comparisons (RLVR vs baseline/random/learned
on two benchmarks), and conservatively report Holm adjustment across these six
and the original study's six. A benchmark claim requires positive improvement
and adjusted p<.05 against both baseline and random; superiority to the learned
control requires that third comparison too. Fixed sample sizes, no optional stopping.

## Execution and scope

Lock this protocol, implementation, source factors, original train/dev data,
development subset, and reserve before RMS collection/fitting. Keep the original
study unchanged. A failed memory attempt may be retried unchanged after other
workers finish, with the failure retained. Use a single owned disposable merged
checkpoint for development generation; save compact trained vectors, numerical
merge audits, tensor hashes and responses permanently. Verify serialization and
adapter/merged development NLL. Do not remove pre-existing user artifacts.

The changed parameter budget, normalization and loss scaling mean comparisons
to the earlier scalar experiment do not isolate a single mechanism. Only the
three matched conditions support an input-direction comparison. This remains
one model pair, one seed, supervised on human solutions, and same-family transfer.

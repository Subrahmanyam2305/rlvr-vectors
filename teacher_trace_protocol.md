# Final method-development experiment: calibrate against RLVR teacher traces

Written 2026-09-10 after the fixed-input/human-solution experiment failed its
development rule (22/21/22 versus 46 baseline). Its outputs were shorter and
more often boxed, but less accurate. That study remains closed and its reserve
stays unused. The original Instruct MATH confirmation is also known negative.
Original GSM8K and general-base development outcomes remain uninspected.

This is a separate test of the original 196-scalar parameterization with a
different supervision source. It does not relax a failed advance criterion or
retune the fixed-input output vectors. This is the final method-development
candidate in this research run; do not add another method or sweep after it.

## Teacher data

Use the pinned full One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1 checkpoint as teacher.
Generate exactly one greedy trace for each of the original 256 MATH training
and 64 development problems, in their frozen order. Use the common step-by-step
boxed-answer prompt, FP16, batch one, 1024 new tokens, repetition penalty 1.1,
EOS [151645,151643], max context 3072 and seed 20260910. Preserve the teacher's
native architecture/positional configuration. Verify native teacher/student
prompt token IDs agree before generation. No retries with other prompts,
temperatures or token budgets; finish all 320 attempts.

Retain only answer-correct traces that terminate before the length limit.
Correctness uses the original human reference and unchanged math-verify grader.
This verifies final answers, not the validity of every reasoning step. Preserve
all attempted traces, including failures. Retain all eligible development
traces and truncate the eligible training list, in original order, to the
largest multiple of four. Require at least 128 training and 32 development
traces; otherwise record a data-gate failure and perform no target fits/tests.

## Target fitting

Freeze the Instruct target and fit the original scalar rank-one update in
three bases: RLVR singular directions, original seeded random directions, and
learned mathematical-specialization directions. All retain the same RLVR
singular values, 196 trainable scalars, and 1,154,048 fixed direction entries.
Use the same eligible teacher traces for every condition, with target-native
EOS appended, and a 2048-token training cap that must not truncate any retained
trace. No original human solution text is used as a target completion.

Use Adam .05, two epochs, zero initialization, batch one/accumulation four,
global gradient clip one, coefficient bounds [-4,4], seed 20260910 and the
original deterministic epoch-order rule. Use fixed loss scaling 4096 with FP32
gradient unscaling before clipping/stepping. Select epoch 0, 1 or 2 by mean
per-example teacher-trace completion NLL on retained development examples,
ties to earlier epochs. Baseline NLL must be identical across all three fits.
This is supervised distillation using a teacher and reference answers; it is
not training-free transfer or target RLVR. Comparisons with earlier human-label
fits do not isolate a single change (data, retained counts, sequence budget and
loss scaling differ). Within this study the three conditions are matched.

## Fixed development rule and fresh reserve

Use the first 100 original MATH-confirmation problems as exposed development.
Reuse their saved baseline responses. Complete and regrade all three fitted
conditions. Advance only for at least five more correct answers than baseline,
three more than random, and two more within the baseline-boxed subset. Always
report the mathematical-basis control. No further tuning if this rule fails.

Before teacher generation, reserve 1000 further MATH test problems by hash
seed 20260913 from the remaining pool, excluding MATH500, original train/dev/test,
both development follow-ups' reserves, normalized duplicates and the source
training prompt. Pin the original dataset revision. If the method advances,
evaluate baseline and all three fitted conditions on the full reserve. Otherwise
leave it untouched. No additional GSM8K experiment is planned for this method.

Four fresh primary McNemar contrasts are fixed: calibrated RLVR vs baseline,
random and mathematical bases over the full sample, plus RLVR vs baseline
within the baseline-boxed subset. Benchmark-accuracy improvement requires
positive adjusted-significant effects against baseline and random. A claim
beyond obtaining boxed answers additionally requires the subset comparison;
superiority to the learned basis requires its own comparison. Report all
accuracies, paired intervals, boxing and truncation rates.

For final joint claims, preserve earlier summaries and add all executed fresh
contrasts to the original six-test family: four from the general-base target
if advanced and four from this teacher-trace method if advanced. The fixed-input
study failed and executes no fresh comparisons. Thus final Holm uses 6, 10 or
14 contrasts. The additional family rule is fixed before inspecting original
GSM8K scores or either remaining development decision. Keep those GSM8K scores
uninspected until this method's selected fits and development decision are fixed.

## Execution and numerical checks

Lock code, data, source/model provenance and this protocol before teacher
generation. Start teacher inference after the original learned-control numerical
audit and the queued fixed-input Transformers diagnostic release memory. Fit
only with sufficient host/GPU headroom; retry a memory-interrupted fit unchanged
after the original study finishes, retaining its log. Verify adapter/merged
development NLL and exact serialization of all saved tensors before evaluation.
Use only owned disposable merged checkpoints; retain compact coefficients,
factors, traces, audits, manifests and outputs. Finish all committed conditions.

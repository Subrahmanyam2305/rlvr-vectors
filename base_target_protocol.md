# Fixed RLVR transfer to general-base weights

Written 2026-09-10 before inspecting fixed-input development outcomes or GSM8K
outcomes. The original Instruct MATH confirmation is known to be negative.
This is a separate target comparison, not an extension or retuning of the
locked fixed-input experiment. The general-base checkpoint was already cached
for the learned mathematical-basis control.

## Question and fixed interventions

Does the identical uncalibrated RLVR rank-one update behave differently on
Qwen2.5-1.5B general-base weights than on Qwen2.5-1.5B-Instruct? The source is
unchanged: the 196 RLVR-minus-Math leading components. Test general-base baseline,
fixed RLVR components, matched isotropic random components, and leading
Math-minus-general-base components. Every intervention uses the same RLVR
singular values and coefficient one. There is no target fitting, amplitude
sweep, prompt search, or source-model forward pass.

Use general-base weights at revision 8faed761d45a263340a0528343f099c05c9a4323
under the common Instruct configuration/tokenizer and generation settings.
Both checkpoints have RoPE base 1e6; the common configuration removes the
irrelevant difference in maximum configured context (evaluation uses 3072).
Before inference, verify identical prompt token IDs from the two native
tokenizers on all selected inputs and record configuration differences. This
is explicitly a test of general-base weights under the common evaluation
configuration. It is not an evaluation at the base checkpoint's 131k context.

Use the original serial vLLM FP16 evaluator: one active request, greedy,
1024 new tokens, repetition penalty 1.1, EOS [151645,151643], seed 20260910.
All controls share weights/configuration except the specified projection deltas.
Random directions follow the original deterministic draw sequence. Learned
mathematical directions retain RLVR magnitudes; this is not an RLVR-free control.

## Development and untouched reserve

Use only the original 50 MATH500 validation problems as development. Complete
all four conditions and regrade every response. Advance only if fixed RLVR has
at least five additional correct answers over baseline AND three over random
AND at least two additional correct answers within the subset of questions for
which the baseline produced a boxed answer. That subset is defined exclusively
by the baseline's formatting flag, not by treatment outcomes or correctness.
Always report the mathematical-basis comparator. No further tuning if this
criterion fails. Development is selection, never confirmation.

Before any development inference, reserve 1000 further MATH test problems by
hash seed 20260912. Exclude MATH500, original train/dev/test, the fixed-input
study's reserved 1000, normalized duplicates and the source training prompt.
Pin the original MATH dataset revision. Do not evaluate this new reserve unless
the development criterion passes. Preserve it unused if the criterion fails.

If advanced, evaluate all four fixed methods on the full 1000-problem reserve.
No additional GSM8K experiment is planned for this target. Four primary exact
McNemar contrasts are fixed: RLVR vs baseline/random/mathematical over the full
sample, plus RLVR vs baseline within the baseline-boxed subset. A benchmark
accuracy claim requires positive significant effects against baseline and random.
A claim beyond obtaining a boxed answer additionally requires the fourth test.
Superiority to the learned mathematical basis requires the third test too.
Report all samples, paired confidence intervals, boxing and truncation rates.

## Conservative expansion of the final inferential family

Preserve all earlier locked studies and summaries unchanged. For final joint
claims, apply Holm over the original six contrasts plus every newly executed
fresh primary contrast: six from fixed-input confirmation if that study
advances with its eligible GSM8K replication, and four from this general-base
confirmation if it advances. Thus the joint family is 6, 10, 12 or 16 depending
on development advancement, with the full rule fixed before either new
development decision. This only adds correction; it never removes original
contrasts. Development-only comparisons do not become confirmatory tests.

## Execution

Lock this protocol, code, data identities and source/model provenance before
development. Run after the fixed-input development stage to respect memory
limits. Keep the original GSM8K and learned-control jobs unchanged. Use an owned
disposable merged checkpoint, retaining compact factors, exact serialization
hashes, numerical audits and all responses. Unchanged interrupted work may be
resumed with its logs preserved. Any positive result concerns this target and
configuration; comparison with Instruct on a different test draw alone does
not establish a paired target-by-update interaction or a universal transfer rule.

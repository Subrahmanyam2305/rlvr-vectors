# Fixed GSM8K replication — 2026-09-10

This extension is chosen while the original MATH confirmation is still running,
before inspecting any of its generated answers or correctness results. It is an
internal prospective record, not an external preregistration. The original MATH
lock and its two-contrast analysis remain unchanged.

## Question and intervention

Does the same MATH-trained, 196-coefficient RLVR basis improve grade-school
arithmetic reasoning? Use the exact selected SVD and random coefficients and
merged checkpoints from the original experiment. Fit nothing on GSM8K. Compare
the unchanged target, calibrated SVD, and equally trained random basis. The fixed
coefficient-one comparator remains a secondary MATH-only experiment.

This replication will run regardless of the MATH outcome. All benchmark results
will be reported. Neither sample size nor model selection will depend on interim
or final MATH accuracy.

## Data

Use the full `main` test partition of `openai/gsm8k`, recording its revision.
Before generation, remove duplicate questions and normalized prompt matches to
the 256 training, 64 development, 1,000 MATH confirmation and 500 MATH500 problems,
and to the published source pi1 prompt. Record every exclusion. Use the retained
full test set, ordered by the existing SHA-256/seed-20260910 rule. No subgroups or
difficulty levels are selected. Strip the official reference's final `####`
delimiter to obtain its numerical answer; model responses continue to use the
same boxed-answer extractor and math-verify grader as MATH.

## Generation and execution

Use the same canonical user prompt, target chat template, vLLM 0.27.1, FP16,
greedy temperature zero, repetition penalty 1.1, EOS IDs 151645/151643, 1,024 new
tokens, input limit 2,048 and context limit 3,072. Each model handles exactly one
request at a time with `max_num_seqs=1`. Three independent processes may share
the A10G after the MATH runs and numerical audits finish. Save complete responses,
token counts, termination flags, identities, metadata and code/model/data hashes.
Do not inspect partial GSM8K accuracy or change the fixed sample.

## Inference and reporting

GSM8K adds two predeclared contrasts: SVD versus baseline and SVD versus random,
using two-sided exact McNemar. For claims across the expanded two-benchmark study,
use Holm correction over **all four** contrasts (two MATH, two GSM8K). Preserve
the originally locked MATH-only Holm results as a transparent record, but use the
more conservative four-contrast adjustment for the expanded paper's claims.
Report paired 95% bootstrap intervals (10,000 resamples, seed 42) as pointwise
intervals, plus Wilson accuracy intervals, all gains and all regressions.

A benchmark supports a benefit specific to this imported basis under these
controls only if SVD improves on both comparators with positive effects and both
study-wide adjusted p-values below 0.05. A result on one benchmark cannot imply
improvement on the other. These are still one source-target pair, one fit per
basis, and two mathematical benchmarks; broader reasoning and stronger learned
basis/PEFT controls remain outside the evidence.

Primary dataset source: [GSM8K repository](https://github.com/openai/grade-school-math).

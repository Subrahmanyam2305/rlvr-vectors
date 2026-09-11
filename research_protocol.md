# Target calibration of RLVR singular components — 2026-09-10

This protocol was written before running the new fits or evaluations. It is an
internal prospective record, not an externally timestamped preregistration.

## Hypothesis and scope

Global gate rescaling and prompt-average gate replay have not established transfer.
Test whether target-specific functional calibration helps: freeze both singular
vectors of each source RLVR rank-one update and learn just one coefficient per
transformer projection (196 scalars). This preserves the source update basis while
allowing different projections to be amplified, suppressed, or reversed.

The adaptation is **supervised calibration**, not training-free transfer. Human
MATH training solutions provide the objective. There are no teacher generations or
target RLVR runs in this experiment. Gains relative to both the unmodified target
and a calibrated random basis are needed to attribute benefit to the RLVR basis.
Scalar fitting in a singular basis is not itself new (SVFT, NeurIPS 2024); the
specific test concerns transferring another model's RLVR update basis.

## Data and selection

- Download `EleutherAI/hendrycks_math`; record the resolved revision.
- Exclude all 500 MATH500 problems, with whitespace-normalized SHA-256 identities.
  Remove duplicate problems across the new partitions. This is a prompt overlap
  check, not a guarantee against semantic duplicates or pretraining contamination.
- Fixed SHA-256 ordering seeded by 20260910: first 256 remaining MATH **train**
  problems for fitting; next 64 for selecting epoch by completion loss.
- MATH500's existing 50-problem validation partition is development only. All
  historical MATH500 results, including the former n=400 test, have been exposed
  during method development and cannot serve as a fresh confirmatory evaluation.
- Freeze the first 1,000 remaining MATH **test** identities before fitting. Do not
  evaluate it until the candidate is fixed. Do not tune on its intermediate scores.
- Fit SVD and random conditions for two epochs, Adam lr=0.05, batch 1, accumulation
  4, scalar clipping to [-4,4], global gradient norm clipping at 1.0; initialize all
  coefficients at zero. Select among epochs 0, 1, 2 by minimum development
  completion loss, ties to the earlier epoch. Same examples and order in both arms.
- The random control uses independent isotropic unit u and v, the same source
  singular values, 196 parameters, initialization, optimizer and epoch selection.
  This matches weight norms and parameter budgets, not activation amplitudes.
- A fixed rank-one update with coefficient 1 on the same 196 projections is the
  uncalibrated transfer comparator. Embeddings and the output head are excluded.

## Evaluation and inference

Greedy decoding, max_new_tokens=1024, batch_size=1, FP16, SDPA, canonical prompt and
math-verify grading from shared_eval.py. Save checkpoint revisions, library
versions, split identities, complete responses, generated token counts, truncation
flags and paired correctness. Rerun the baseline in the same environment.

Primary fresh-test contrasts, fixed in advance: calibrated SVD versus baseline,
and calibrated SVD versus calibrated random. Use two-sided exact McNemar and Holm
correction across these two contrasts. Report paired bootstrap effect intervals
and all regressions as well as gains. The fixed uncalibrated comparator is
secondary. A positive result on one model pair and one benchmark is still
insufficient for a NeurIPS-level general transfer claim.

Initial execution: prepare data and factors, fit both arms, evaluate all four arms
on development validation. Fresh testing is worthwhile only if the calibrated SVD
arm beats baseline and random on validation; otherwise report this experiment as
a failed candidate and preserve the frozen fresh test for a genuinely new method.
This rule selects a method using development data; it does not claim validation
significance or permit outcome-dependent stopping on the fresh test.

## Related primary sources

- [SVFT](https://arxiv.org/abs/2405.19597): singular-vector coefficient adaptation.
- [UNLOCK / Master Key Hypothesis](https://arxiv.org/abs/2604.06377): cross-model
  capability direction transfer through linear subspace alignment.
- [Few-shot orthogonal task-vector alignment](https://arxiv.org/abs/2505.12021):
  transfers task vectors between differently pretrained vision models.

## Execution

Use `.venv/bin/python3`. Export the existing `.env` token without writing it into
scripts or logs. Launch the experiment with nohup and monitor the log. GPU
execution requires the host environment: the default Codex sandbox omits device
files, while the host A10G was verified healthy with nvidia-smi.

## Execution amendments (before fits or new generation outcomes)

The installed environment on 2026-09-10 provides CUDA directly; no permission
escalation or alternate sandbox is required. The existing paper is `docs/paper.md`;
`paper_draft.md` will be created from that draft, with synchronized updates.

The official MATH corpus contains occasional unbraced `\\boxed 2` and `\\fbox{}`
references. Data preparation accepts these reference-only variants and records
the identities of any remaining unparseable references excluded before hash
ordering. Model-output grading remains the canonical `shared_eval` implementation.
The frozen manifest records exclusions, revision and all selected identities.

The cached rank-one updates are FP16 dense tensors, despite the original
extraction script documenting factor dictionaries. Refactorization gives 196
transformer projection components with maximum relative residual 0.00139366.
All new intervention arms use the same refactorized components and exclude
embeddings and the output head. This is distinct from the historical all-matrix
same-source reconstruction.

## Prospective inference amendment (before fresh testing)

The canonical Transformers validation baseline exactly reproduces all 50 saved
answers and correctness outcomes. Serial vLLM 0.27.1 reproduces all 50 correctness
outcomes (20 correct), while seven extracted answers differ. It is faster but is
not numerically equivalent. We additionally evaluate each frozen intervention on
validation with vLLM, in separate directories. No coefficients or decoding
strengths are reselected for that engine.

To use the accelerated engine for confirmation, require SVD to beat both baseline
and random in **both** completed validation comparisons. This adds a stricter
development criterion; it does not inspect or reuse fresh-test results. If this
criterion fails, preserve the fresh test and report the failed candidate.

If it passes, freeze the four-arm, 1,000-problem confirmation in
`outputs/transfer_calibration/confirmation_lock.json` before any test inference.
Use vLLM for every arm, FP16, greedy temperature 0, repetition penalty 1.1, the
checkpoint's two EOS token IDs, and max_tokens=1024. Each model processes exactly
one prompt at a time with max_num_seqs=1; independent model processes may share
the GPU. This changes the inference kernels from Transformers/SDPA to vLLM and
must be reported. It does not change the sample size, comparisons, multiplicity
correction or stopping rule. Store model, data, fit, code and environment hashes.

The installed FlashInfer package needed a Python 3.10 annotation compatibility
patch (`from __future__ import annotations` in `comm/fd_exchange.py`); the exact
patch is saved at `outputs/flashinfer_python310_compat.patch`. The virtualenv's
`ninja` executable must also be on PATH. Neither fix changes numerical kernels.
For a single active request, a 256 MiB KV cache suffices for the 3072-token model
context; this avoids reserving unnecessary GPU memory for concurrent arms.

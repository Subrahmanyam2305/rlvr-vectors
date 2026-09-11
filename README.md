# Low-Rank RLVR Transfer Across Models

**Testing transfer of low-rank RLVR updates across language models**

This repository contains the code and experimental results for our paper studying the limits of transferring RLVR (Reinforcement Learning with Verifiable Rewards) updates across language models, including SVD-derived steering and target-specific scalar calibration.

## Key Findings

1. **Rank-1 weight transfer = conditional activation steering** — We prove that applying a rank-1 weight delta is mathematically equivalent to input-conditional steering: `y_new = y + σ·(v^T·x)·u`

2. **Gate statistics shift across models** — The prompt-average signal has 45.6% target/source magnitude and 12% sign disagreement. Matched source-gate replay does not beat shuffled replay, so these shifts do not establish the cause of weak transfer.

3. **Fresh MATH confirmation is negative** — Fitting 196 target coefficients in the RLVR singular basis reduces development NLL by 4.23%, but yields 49.0% accuracy on 1,000 new MATH problems versus 49.6% baseline and 49.7% trained random (paired p=.683 and .632).

4. **Teacher-trace calibration also fails independent confirmation** — Fitting the same coefficients on 176 verified RLVR solutions yields 47.0% on another 1,000 MATH problems, versus 46.7% baseline and 46.9% trained random. The +0.3 pp baseline effect has paired 95% CI [−2.1,2.8] pp; all four fresh adjusted p-values equal one. No statistically reliable positive transfer was established.

## Results Summary

The first fresh confirmation uses 1,000 MATH problems disjoint from all MATH500
and from the 256 fitting/64 loss-development examples. It was fixed before
inference; all 5,000 responses, including the added learned control, were regraded.

| Method | Fresh MATH accuracy | Difference vs baseline |
|---|---:|---:|
| Target baseline | 49.6% | — |
| Calibrated RLVR singular basis | 49.0% | −0.6 pp |
| Trained random basis | 49.7% | +0.1 pp |
| Trained mathematical basis | 49.9% | +0.3 pp |
| Fixed RLVR rank-one updates | 47.4% | −2.2 pp |

The completed GSM8K arms give 67.25% baseline, 55.57% calibrated RLVR, 65.28%
trained random and 66.57% learned mathematical basis. The RLVR boxed-answer
rate falls from 95.0% to 79.4%, so the score deficit combines answer correctness
and format compliance. All 10,276 responses in the original study have been
regraded; none of its positive transfer comparisons survives the six-test correction.
The [bounded input-direction follow-up](detector_transfer_protocol.md)
failed its development rule: accuracy was 22% with RLVR inputs, 21% with random
and 22% with mathematical inputs, versus 46% baseline on 100 exposed problems.
All three reduced validation loss. Its separate 1,000-problem reserve remains
untouched.

The final teacher-trace candidate completed its separate four-arm confirmation:

| Method | Teacher-test MATH accuracy | Difference vs baseline |
|---|---:|---:|
| Target baseline | 46.7% | — |
| Teacher-calibrated RLVR basis | 47.0% | +0.3 pp |
| Teacher-trained random basis | 46.9% | +0.2 pp |
| Teacher-trained mathematical basis | 45.6% | −1.1 pp |

RLVR versus random is +0.1 pp (95% CI [−2.4,2.6]); versus the mathematical
basis, +1.4 pp (CI [−1.1,3.8]). On the 882 baseline-boxed problems, RLVR is
−1.25 pp versus baseline (CI [−3.85,1.36]). All four Holm-adjusted p-values
equal one under both the final ten-test family and the 14-slot sensitivity
analysis. All committed studies are complete: **14,276 regraded responses on
3,319 distinct test problems**, with no positive transfer comparison confirmed.
The [final results table](outputs/completed_research_tables.md) includes every
primary contrast; [Figure 6](figures/fig12_teacher_confirmation.pdf) shows this
independent teacher test. The different methods and test sets are not pooled.

Historical results below use an internally disjoint evaluation partition
(n=400). Earlier development exposed part of it; none reaches significance.

| Method | MATH500 Accuracy | Δ vs Baseline | McNemar *p* |
|--------|:---:|:---:|:---:|
| Target baseline (Qwen2.5-1.5B-Instruct) | 46.25% | — | — |
| Full weight delta on `o_proj` + `down_proj` | 47.75% | +1.50 pp | 0.539 |
| SVD top-5 steering (ours) | 48.50% | +2.25 pp | 0.298 |
| **Mean-diff activation steering** | **49.75%** | **+3.50 pp** | 0.125 |

**[Read the full paper →](https://subrahmanyam2305.github.io/rlvr-vectors/)**

The editable [paper draft](paper_draft.md) is synchronized with `docs/paper.md`.
The [target-calibration protocol](research_protocol.md) specifies a new
196-scalar supervised transfer experiment and matched random-basis control.
Execution and results are recorded in [REPORT.md](REPORT.md).

The separate follow-up is specified in
[`detector_transfer_protocol.md`](detector_transfer_protocol.md). Its identities
and implementation were locked before normalization or fitting. After sourcing
the environment below, `bash run_detector_development.sh` resumes its three fits
and 100-problem development runs; `.venv/bin/python3 plot_detector_development.py`
plots the completed decision. That runner never evaluates the fresh reserve.

The [general-base target protocol](base_target_protocol.md) tests the original
fixed update on cached general-base weights, with no target training. Its
separate reserve excludes both prior test selections. The development rule
requires gains on questions whose baseline answer was already boxed, as well
as gains over baseline and random overall. `bash run_base_target_development.sh`
resumes its four development arms after the fixed-input stage finishes.
The completed pilot failed: 0/50 baseline, 1/50 RLVR, 0/50 random and 1/50
mathematical. Severe truncation and the near-zero baseline limit interpretation
under this common chat interface. Its separate reserve remains unused.

The [final teacher-trace candidate](teacher_trace_protocol.md) fits the original
196 coefficients on answer-verified RLVR solutions, with identically trained
random and mathematical-basis controls. It has fixed teacher-data and development
gates, a separate reserve, and no subsequent tuning sweep.
`bash run_teacher_trace_calibration.sh` resumes the committed development workflow.
Its development rule passed: 52/100 RLVR versus 46 baseline, 46 random and 51
mathematical; SVD versus baseline has p=.210, so this is selection rather than
confirmation. Its fixed four-arm, 1,000-problem fresh test is complete and
negative: 47.0% RLVR versus 46.7% baseline and 46.9% random. The development
gain did not replicate.

## Setup

```bash
pip install -r requirements.txt
```

Models are downloaded automatically from HuggingFace Hub.

## Reproducing Experiments

### Current target-calibration experiment

Use the recorded environment in
[`environment.json`](outputs/transfer_calibration/environment.json). The original
requirements file gives broad minimum versions and does not reproduce the
confirmation environment exactly. The vLLM run additionally uses the documented
Python 3.10 compatibility patch in
[`research_protocol.md`](research_protocol.md#prospective-inference-amendment-before-fresh-testing).

```bash
# .env contains HF_TOKEN and is ignored by Git.
set -a
source .env
set +a
export PATH="$PWD/.venv/bin:$PATH"
export OMP_NUM_THREADS=2

bash run_transfer_calibration.sh
.venv/bin/python3 audit_rank1_factors.py
```

The shell script prepares the frozen data, fits SVD and random coefficients, and
runs Transformers development evaluations. Validate each fixed method with the
accelerated engine before the confirmation runner can proceed:

```bash
for mode in baseline svd random fixed; do
  .venv/bin/python3 vllm_transfer_eval.py --mode "$mode" --split val
done
.venv/bin/python3 run_transfer_confirmation.py --prepare-only
.venv/bin/python3 audit_source_training_overlap.py
.venv/bin/python3 gsm8k_replication.py prepare
.venv/bin/python3 run_transfer_confirmation.py --workers 4
bash run_extended_confirmation.sh
.venv/bin/python3 extract_learned_math_basis.py
bash run_learned_basis_control.sh
.venv/bin/python3 summarize_transfer_for_paper.py
.venv/bin/python3 plot_transfer_confirmation.py
.venv/bin/python3 plot_transfer_method.py
```

The runner verifies the development criterion and freezes the test configuration
before generation. It resumes interrupted runs with the same manifests, rejects
changed provenance, and analyzes results only after all four arms finish.
Completed item-level predictions, split identities, fit histories and paired
statistics are stored in `outputs/transfer_calibration/`. The final audit refuses
partial runs and regrades all 4,000 responses.

The [GSM8K extension](gsm8k_replication_protocol.md) freezes a second benchmark
before MATH outcomes are inspected. Its 1,319 test problems use the same baseline,
SVD and random checkpoints with no additional fitting. The extension script
audits MATH, runs all three GSM8K arms, regrades their 3,957 responses, and writes
`summary_two_benchmark.json` with Holm correction over all four primary
comparisons. Both benchmarks are reported regardless of the MATH result.

The [learned-basis control](learned_basis_control_protocol.md) adds directions
from Math-base minus general-base while retaining the RLVR singular values,
196-scalar budget and identical fitting procedure. Its decision was recorded
before fresh outcome inspection. The final artifact is
`summary_learned_control.json`, with **Holm over six** primary comparisons.
It preserves the earlier summaries and separately reports gains over
baseline/random and superiority over this additional learned control. The
control adds 2,319 responses; the full study contains 10,276 responses on 2,319
unique test problems. The publication table and figure scripts require this
complete expanded artifact.

After the original study completes, development follow-ups that have not been
started can run serially with the same exported environment. Skip completed
decisions because downstream provenance records their exact hashes:

```bash
[[ -f outputs/detector_transfer/development_decision.json ]] || bash run_detector_development.sh
[[ -f outputs/base_target_transfer/development_decision.json ]] || bash run_base_target_development.sh
[[ -f outputs/detector_transfer/hf_adapter_generation_probe.json ]] || .venv/bin/python3 probe_detector_generation.py
[[ -f outputs/teacher_trace_calibration/development_decision.json ]] || bash run_teacher_trace_calibration.sh
[[ -f outputs/transfer_calibration/gradient_precision/audit.json ]] || bash run_gradient_precision_audit.sh
.venv/bin/python3 audit_study_partitions.py
```

The teacher runner waits for the learned-control audit and the Transformers
probe above. The gradient audit waits for completed teacher development and
the original study. These runners stop at their development decisions; they
do not silently consume a reserve after a failed criterion. The archived shell
wrappers use `/home/ubuntu/rlvr-vectors`; direct Python entry points locate the
repository from their own file paths.
For an interrupted teacher workflow, resume its next incomplete Python stage
instead of rerunning curation: the selected-data audit is frozen before fitting.

The conditional confirmation runner implements the reserved tests. It skips
failed candidates, waits for committed development to finish, and evaluates
all four conditions for any candidate that advances:

```bash
bash run_followup_confirmation.sh base_target_transfer  # Skips the failed candidate.
[[ -f outputs/teacher_trace_calibration/confirmation/summary.json ]] || bash run_followup_confirmation.sh teacher_trace_calibration
[[ -f outputs/followup_development_summary.json ]] || .venv/bin/python3 summarize_followup_development.py
[[ -f outputs/completed_research_summary.json ]] || .venv/bin/python3 analyze_completed_research.py
.venv/bin/python3 export_completed_research.py
.venv/bin/python3 audit_completed_research.py
```

The joint analysis refuses incomplete studies. It preserves the planned
executed-test correction and adds a sensitivity check over all 14 potential
comparison slots. The implementation lock is
`outputs/followup_analysis_plan.json`.

`bash finalize_research_artifacts.sh` waits for all committed decisions, numerical
audits and any required fresh follow-up, then exports the complete joint analysis,
development tables, publication tables and two benchmark figures. It launches
no fitting or evaluation itself.
`export_completed_research.py` additionally exports the complete ten-comparison
table with both multiplicity corrections and the independent teacher-confirmation
figure; it refuses partial results. `audit_completed_research.py` verifies
frozen provenance, the 14,276-response regrading record, exact p-values, both
Holm corrections, and identity of all three fresh merged interventions. Its
[completed audit](outputs/completed_research_audit.json) passes. Skip completed
summaries when resuming: regenerating timestamps changes the hashes recorded
by subsequent provenance and first-inspection artifacts.

These commands reproduce or resume the archived, frozen study. During the
original execution, the queued workflows were started concurrently with logs
redirected, and original fresh outcomes remained hidden until the learned
control's coefficients and execution configuration were fixed.

Keep `max_new_tokens=1024` and batch size 1. These are also the defaults in
`shared_eval.evaluate()`. Earlier shorter-budget or batched runs produced a
different baseline and are not interchangeable with the current results. The
vLLM confirmation additionally fixes repetition penalty 1.1 and one active
request per model.

These scripts use locally cached model snapshots and the archived
`rank1_factors.pt` in that directory. The compact factor file is part of the
experiment artifact; the much larger original dense rank-one cache is unnecessary
when it is present. Snapshot revisions are recorded in the factor audit and
confirmation lock.

The older phase scripts below document historical exploratory experiments;
their token budgets, graders and expected artifact formats vary. They are not
the reproduction path for the new controlled comparison. In particular,
`eval_weight_transfer.py` expects factor dictionaries, whereas the surviving
`outputs/rank1_vectors.pt` contains dense matrices. The new scripts use audited
compact factors and do not rely on that incompatible legacy loader.

### Phase 1: Spectral Analysis
```bash
.venv/bin/python3 download_math500.py    # Historical dataset preparation
.venv/bin/python3 extract_vectors.py    # Historical spectral extraction
```

### Phase 2: Transfer Evaluation
```bash
.venv/bin/python3 eval_weight_transfer.py  # Legacy factor format required
```

### Phase 3: Vector Consistency
```bash
.venv/bin/python3 compare_vectors.py     # Additional checkpoint required
```

This is a historical script, not a verified current result: its expected output
and the full-RLVR comparison checkpoint are absent from the audited workspace.
The paper excludes the earlier vector-consistency claim.

### Phase 4: Activation Steering
```bash
.venv/bin/python3 approach_steering.py   # Mean-difference steering
```

### Phase 5: Analytical Validation
```bash
.venv/bin/python3 analytical_connection.py  # Measure v^T*x gating mismatch
```

### Phase 6: Recalibrated Transfer
```bash
.venv/bin/python3 recalibrated_transfer.py  # Historical transfer attempt
```

### Phase 7: SVD-Derived Steering
```bash
.venv/bin/python3 svd_steering.py           # Projection-level steering
.venv/bin/python3 eval_steering_comparison.py  # Historical residual steering
```

## Models Used

| Model | Role |
|-------|------|
| [Qwen/Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B) | Source base |
| [ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1](https://huggingface.co/ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1) | Source RLVR |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Target |
| [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | General-base target and learned-basis reference |

## Project Structure

```
├── paper_draft.md               # Current paper; synchronized to docs/paper.md
├── transfer_calibration.py      # Frozen-basis scalar fitting
├── learned_basis_control.py     # Learned mathematical-direction control
├── detector_transfer.py         # Bounded fixed-input development follow-up
├── base_target_transfer.py      # Fixed updates on general-base weights
├── teacher_trace_calibration.py # Final verified-teacher scalar candidate
├── audit_study_partitions.py    # Input-only audit across all selected sets
├── audit_gradient_precision.py  # Post-confirmation numerical sensitivity
├── shared_eval.py              # Unified grading and paired statistics
├── research_protocol.md        # Original prospective experiment
├── detector_transfer_protocol.md
├── download_math500.py         # Dataset preparation
├── extract_vectors.py          # Phase 1: SVD spectral analysis
├── eval_weight_transfer.py     # Phase 2: Weight transfer evaluation
├── compare_vectors.py          # Phase 3: Vector consistency check
├── approach_steering.py        # Phase 4: Activation steering
├── analytical_connection.py    # Phase 5: Gating signal analysis
├── recalibrated_transfer.py    # Phase 6: Recalibrated weight transfer
├── svd_steering.py             # Phase 7: SVD-derived steering
├── eval_steering_comparison.py # Phase 7: Full SVD vs mean-diff comparison
├── REPORT.md                   # Detailed experimental report
├── docs/                       # GitHub Pages site (arXiv-style paper)
│   ├── index.html
│   ├── paper.md
│   └── figures/
├── requirements.txt
├── data/
│   └── math500.json            # MATH500 evaluation set
└── outputs/
    ├── spectral_data.json      # Rank-1 fractions per layer
    ├── analytical_connection.json
    ├── overnight_results.json  # Final comparison results
    └── eval_*.json             # Individual experiment results
```

## Citation

```bibtex
@article{arunachalam2026weight-deltas-steering,
  title={Low-Rank RLVR Transfer Across Models: Structure, Calibration, and Behavioral Tests},
  author={Arunachalam, Subrahmanyam},
  year={2026}
}
```

## License

MIT

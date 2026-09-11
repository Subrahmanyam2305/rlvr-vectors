# RLVR Reasoning Vector Transfer — Research Report

> **Evidence audit, 2026-09-10.** Earlier phases below are a historical experiment
> log, including interpretations later contradicted by better controls. The
> +8–14 pp pilot gains are exploratory. The n=400 differences do not establish
> reliable cross-model transfer. The 512-token null controls cannot validate
> structure under the canonical 1024-token evaluator. The former MATH500 test has
> now been exposed during method development and is not fresh confirmation for
> new methods. Phase 13's fresh MATH1000 confirmation is complete and negative:
> calibrated SVD 49.0%, baseline 49.6%, trained random 49.7% (paired p=.683/.632).
> Its development NLL improvement did not predict accuracy. Phases 15–16 retain
> the committed GSM8K replication and learned mathematical-basis control. Phase
> 17's fixed-input follow-up failed development (RLVR/random/mathematical:
> 22/21/22 versus 46 baseline out of 100); its reserve remains unused. Phases
> 18's general-base pilot also failed under a severe baseline floor. Phase 19's
> teacher-trace candidate passed development (52/100 versus baseline/random
> 46/100 and mathematical 51/100), but its independent Phase 20 confirmation
> gives 47.0% RLVR, 46.7% baseline, 46.9% random and 45.6% mathematical. Its
> +0.3 pp baseline effect has 95% paired CI [−2.1,2.8] pp; all four adjusted
> p-values equal one. All committed studies are complete, with 14,276 regraded
> confirmation responses and no statistically established positive transfer.
> After this decision, original GSM8K scores were opened: SVD 55.57%, baseline
> 67.25%, random 65.28%, mathematical 66.57%. The SVD boxed-answer deficit
> accompanies a marked loss of boxed formatting; it is not an isolated measure
> of mathematical capability. No further method sweep follows the teacher test.

## Overview

This project investigates whether RLVR weight updates can improve mathematical
performance in another model. Historical experiments apply low-rank weight
updates or activation vectors without target training. Phase 13 adds supervised
calibration of 196 coefficients in the frozen source basis.
The first independent MATH confirmation does not establish transfer. Current
experiments distinguish loss improvement from answer accuracy and compare
RLVR-derived directions with matched random and learned mathematical directions.

**Core question:** If RLVR concentrates reasoning in rank-1 weight updates, can we extract and transplant those updates to give other models reasoning abilities?

---

## Models Used

| Model | Role |
|-------|------|
| `Qwen/Qwen2.5-Math-1.5B` | Source base model |
| `ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1` | Source RLVR-trained (1-shot) |
| `Qwen/Qwen2.5-1.5B-Instruct` | Target model (cross-model transfer) |
| `Qwen/Qwen2.5-1.5B` | Common ancestor base |
| Custom RLVR (trained by us on Instruct) | Novel baseline |

---

## Phase 1: Spectral Analysis of RLVR Weight Deltas

**Method:** Compute dW = W_rlvr - W_base for each layer, then SVD to measure rank-1 concentration.

**Key findings:**
- **198 named matrix entries** with non-trivial weight deltas (196 transformer projections and two tied embedding/head aliases)
- **Mean rank-1 fraction: 25.8%** of Frobenius norm energy
- **Max rank-1 fraction: 87.1%** (some layers are nearly perfectly rank-1)
- **57/198 layers (29%)** have >30% energy in rank-1
- Establishes concentrated weight-delta energy in this checkpoint; spectral concentration alone does not identify semantic reasoning content

---

## Phase 2: Transfer Experiments (MATH500, n=100)

### Core Results

| Experiment | Accuracy | Description |
|-----------|----------|-------------|
| Math-1.5B base | 34% | Source base model, no RLVR |
| RLVR 1-shot (actual model) | 72% | Source RLVR model evaluated directly |
| Instruct-1.5B base | 48% | Target model baseline |
| Sanity: rank-1 back to source | 65% | rank-1 applied back to Math-1.5B (captures (65−34)/(72−34) = 81.6% of RLVR gain; earlier evaluator) |
| Random baseline | 47% | Random vectors same norm → no gain |

### Cross-Model Transfer (to Instruct-1.5B)

| Method | Accuracy | Delta vs baseline | Formula |
|--------|----------|-------------------|---------|
| rank-1 alpha=0.5 | 44% | -4 | W_tgt + 0.5*sigma1*u*v^T |
| rank-1 alpha=1.0 | 47% | -1 | W_tgt + sigma1*u*v^T |
| rank-1 alpha=1.5 | 49% | +1 | W_tgt + 1.5*sigma1*u*v^T |
| **rank-1 alpha=2.0** | **50%** | **+2** | W_tgt + 2*sigma1*u*v^T |
| rank-4 alpha=0.5 | 42% | -6 | W_tgt + 0.5*sum(si*ui*vi^T, i=1..4) |
| rank-4 alpha=1.0 | 50% | +2 | W_tgt + sum(si*ui*vi^T, i=1..4) |

**Finding:** Naive weight-space transfer yields minimal improvement (+2% at best). The reasoning vectors work well on the source model (65%) but fail to transfer cross-model.

---

## Phase 3: Vector Consistency (1-shot vs Full RLVR)

The historical log reported high dominant-vector similarity between 1-shot and
full-data RLVR checkpoints. However, the expected `outputs/vector_comparison.json`
artifact and full-data checkpoint are absent from the current workspace/cache.
This comparison is therefore unverified and excluded from the paper's claims.
`compare_vectors.py` specifies the proposed computation but is not evidence that
it completed. No claim of direction stability across training runs follows.

---

## Phase 4: Advanced Transfer Methods (MATH500, n=50)

| Method | Accuracy | Delta | Description |
|--------|----------|-------|-------------|
| Instruct baseline | 48% (46% on n=50 subset) | — | Target model unmodified |
| Activation steering alpha=0.02 | 52% | +4 | Add mean(h_rlvr - h_base) to hidden states |
| **Activation steering alpha=0.05** | **58%** | **+10** | Same, stronger |
| Activation steering alpha=0.1 | 36% | -12 | Too strong, degrades |
| Selective layers (t=0.3, alpha=3) | 44% | -4 | Only layers with rank1_frac > 0.3 |
| Common ancestor (alpha=2.0) | 50% | +2 | Apply rank-1 to raw Qwen2.5-1.5B |
| Procrustes alignment | 0% | -48 | Rotation matrix destroyed model |

**Historical interpretation, superseded:** This pilot suggested an activation-steering advantage. The canonical n=400 results do not establish such a hierarchy; intervention scope and evaluation also differ.

---

## Phase 5: Analytical Connection

### Theorem: Rank-1 Weight Transfer = Conditional Activation Steering

A rank-1 weight modification dW = sigma * u * v^T implicitly performs **conditional** activation steering:

```
y_new = (W + sigma*u*v^T) * x = W*x + sigma*(v^T*x)*u
                                       ^^^^^^^^^^^^^^^^
                                  steering vector u, gated by (v^T*x)
```

The steering magnitude is **conditional on input**: it scales by `v^T * x` (how much the input aligns with the trigger direction v).

### Empirical Validation

We measured `v^T * x` on math problems for source vs target models:

| Metric | Value |
|--------|-------|
| Mean |v^T*x| on source | 1.0x (reference) |
| Mean |v^T*x| on target | ~0.39x (61% reduction) |
| Sign agreement (src vs tgt) | ~90% (10% sign flips) |

**Hypothesis, not an established explanation:** Gate statistics differ between source and target. The later matched-versus-shuffled gate experiment did not support prompt-average mismatch as the causal bottleneck.

Unconditional steering bypasses `v`, but also changes the intervention. Its exploratory +10 pp result does not establish either reliable transfer or the proposed explanation.

---

## Phase 6: Recalibrated Rank-1 Transfer (In Progress)

Based on the analytical finding, we're testing two fixes:

### Approach A: Per-Layer Scale Correction
- For each layer, compute `c_l = (v^T * x_src) / (v^T * x_tgt)`
- Apply `dW_corrected = c_l * sigma * u * v^T`
- This compensates for the magnitude mismatch per layer

### Approach B: Replace v with Target-Native Direction
- Set `v' = normalize(mean_activation_target)`
- Scale so `v'^T * x_tgt = v^T * x_src` (matched effective magnitude)
- Apply `dW' = sigma * scale * u * v'^T`
- Keeps the output steering direction `u` from source but uses target's own input statistics as trigger

### Preliminary Results (n=50)

| Method | Accuracy | Delta |
|--------|----------|-------|
| Baseline (this run) | 46% | — |
| Recalibrated alpha=1.0 | 50% | +4 |
| Recalibrated alpha=0.5 | 48% | +2 |
| v-replaced alpha=1.0 | 42% | -4 |
| v-replaced alpha=0.5 | 44% | -2 |

**Pilot conclusion:** These two calibration rules did not establish transfer. This is insufficient to rule out other weight-space methods.

---

## Phase 7: SVD-Derived Activation Steering

### Motivation

Since weight transfer = conditional steering (Phase 5), and unconditional mean-diff steering works (Phase 4), we test: **use the SVD-extracted `u` vectors directly as activation steering vectors** at the residual-stream level. This is more principled than raw mean-difference because:
1. `u` is the mathematically dominant output direction from RLVR
2. `sigma` provides per-layer importance weighting (which layers to steer more)
3. No need to run both source models at inference — vectors extracted once from weight delta

### Formula

```
h_l' = h_l + alpha * (sigma_l / sigma_max) * u_l
```

Where:
- `u_l` = normalized weighted sum of left singular vectors from o_proj and down_proj SVDs per layer
- `sigma_l` = total singular value for layer l (importance weight)
- Steering applied at the residual stream (after each transformer block)

### Results: SVD Steering vs Mean-Diff Steering (MATH500, n=50)

| Method | Accuracy | Delta | Notes |
|--------|----------|-------|-------|
| **Baseline** | **46%** | — | Qwen2.5-1.5B-Instruct |
| svd_residual alpha=0.5 | **54%** | **+8** | Best SVD config |
| svd_residual alpha=1.0 | 50% | +4 | |
| svd_residual alpha=2.0 | 48% | +2 | |
| svd_residual alpha=3.0 | 52% | +6 | |
| svd_residual alpha=5.0 | 24% | -22 | Too strong |
| meandiff_residual alpha=0.02 | 52% | +6 | |
| **meandiff_residual alpha=0.05** | **60%** | **+14** | **Best overall** |
| meandiff_residual alpha=0.1 | 34% | -12 | Too strong |
| meandiff_residual alpha=0.2 | 0% | -46 | Destroys model |
| svd_top5 alpha=2.0 | 50% | +4 | Only top-5 layers by sigma |
| svd_top10 alpha=2.0 | 54% | +8 | Top-10 layers |
| **svd_top15 alpha=2.0** | **56%** | **+10** | **Top-15 layers, matches mean-diff!** |

### First SVD Experiment (o_proj/down_proj level hooks)

| Method | Accuracy | Delta |
|--------|----------|-------|
| svd_sigma_weighted alpha=0.01 | 48% | +2 |
| svd_sigma_weighted alpha=0.03 | 46% | 0 |
| svd_sigma_weighted alpha=0.05 | 48% | +2 |
| svd_sigma_weighted alpha=0.1 | 44% | -2 |
| svd_top10 alpha=0.05 | 48% | +2 |
| svd_rank1frac_weighted alpha=0.05 | 46% | 0 |

These exploratory results motivate a matched hook-placement experiment; they do
not establish that residual-stream injection is generally superior.

### Key Insights

1. **Exploratory SVD increases:** +8 to +10 pp in these selected pilot configurations; they do not confirm portable reasoning directions.
2. **Exploratory mean-difference increases:** +14 pp on the same small development set; the canonical estimate is smaller and non-significant.
3. **Top-K hypothesis:** Sparse intervention warrants testing, but these selected results do not localize reasoning to particular layers.
4. **SVD advantage:** requires only weight delta (no inference on source model), provides interpretable per-layer importance via sigma, and enables sparse steering

---

## Custom RLVR Training

We trained RLVR directly on Qwen2.5-1.5B-Instruct using GRPO with LoRA:

| Config | Training | Sanity Check (alpha=1.0) |
|--------|----------|--------------------------|
| One-shot (1 problem, 64 steps) | Completed | 48% (no gain) |
| Batch-50 (50 problems, 100 steps) | Completed | 24% (degraded) |

The custom models didn't produce useful reasoning vectors — likely insufficient training or LoRA constraints limiting the rank-1 structure formation.

---

## Phase 8: Clean n=400 Evaluation (paper_eval_suite.py)

**Protocol:** Strict disjoint splits — Calibration (n=50, problems 450–499), Validation (n=50, problems 400–449) for hyperparameter selection, Test (n=400, problems 0–399) for single final evaluation. Uses `math-verify` for symbolic equivalence checking. Significance via exact McNemar test with paired items; Wilson 95% CIs for accuracy.

**VAL sweep results** (used for hyperparameter selection only):

| Method | VAL Acc | Best config |
|--------|---------|-------------|
| SVD top-5 | 58% | α=1.5 |
| SVD top-20 | 58% | α=1.5 |
| SVD full | 52% | α=1.5 |
| MeanDiff | 48% | α=0.01 |

**TEST results** (clean, held-out, single evaluation):

| Method | Accuracy | 95% CI | Δ (pp) | McNemar p |
|--------|----------|--------|--------|-----------|
| Baseline | 46.2% | [41.4, 51.1] | — | — |
| SVD full (α=1.5) | 47.5% | [42.7, 52.4] | +1.2 | 0.672 |
| SVD top-5 (α=1.5, K=5) | 48.5% | [43.6, 53.4] | +2.2 | 0.298 |
| MeanDiff (α=0.01) | **49.8%** | [44.9, 54.6] | **+3.5** | 0.125 |

**Key finding:** At n=400, none of the methods reach statistical significance (all p > 0.05). The effect sizes (+1–4 pp) are substantially smaller than the preliminary n=50 estimates (+8–14 pp). This is consistent with small-sample positive bias in the exploratory phase. The directional ordering (SVD < MeanDiff) is preserved.

---

## Phase 9: Gate Mediation Experiment (gate_mediation.py)

Scope clarification from the code audit: source replay queries the unmodified
Math base on each test prompt, without answer labels. Its "oracle" label denotes
transductive prompt access; it does not use RLVR-teacher activations or replay
teacher generation trajectories. The controlled null result applies to these
coarse prompt-average gate replacements.

**Design:** Hold u, σ, layer positions, and perturbation amplitude fixed. Vary only the gate function g(x) across 7 controlled conditions. Amplitude equalized via calibration-matched mean |σ·g|. Run on TEST (n=400) with best α from VAL.

The key causal question: Does replacing the target gate with the source gate improve performance?

| Condition | Gate | Accuracy | Δ vs baseline |
|-----------|------|----------|---------------|
| Baseline | — | 46.2% | — |
| Natural | v^T x_tgt (what weight-transfer does) | 49.2% | +3.0 |
| Magnitude-corrected | v^T x_tgt * c_l | 48.5% | +2.3 |
| Constant src mean | E[v^T x_src] | 48.5% | +2.3 |
| **Per-problem src oracle** | v^T x_src for problem i | **47.0%** | **+0.8** |
| **Shuffled src oracle** | v^T x_src for perm(i) | **47.2%** | **+1.0** |
| Negated gate | -(v^T x_tgt) | 45.8% | −0.4 |
| MeanDiff (reference) | N/A | 50.5% | +4.3 |

**Critical null result:** The causal contrast `src_replay` (47.0%) vs `shuffled` (47.2%) is effectively zero (−0.2 pp). Replacing the target gate with matched source gates gives *less* benefit than a constant source mean (48.5%). This limits causal claims about gate mismatch as a mechanism. The gate type (natural target gate) appears competitive with source-based gates, suggesting the target model's gate statistics are not the primary bottleneck.

---

## Phase 10: Spectral Null (gate_analysis.py + spectral_null.json)

**Method:** Power iteration (50 draws per shape) to compute σ₁²/‖G‖_F² for random Gaussian matrices of each shape found in the model.

**Confirmed spectral concentration ratios** (RLVR rank-1 fraction vs Gaussian null mean):

| Matrix shape | RLVR mean ρ | Null mean ρ | Concentration |
|-------------|-------------|-------------|---------------|
| (1536, 1536) | 0.286559 | 0.002499 | 114.68× |
| (256, 1536) | 0.287576 | 0.007423 | 38.74× |
| (8960, 1536) | 0.216538 | 0.001251 | 173.12× |
| (1536, 8960) | 0.212473 | 0.001251 | 169.85× |

Range: **39–173×** concentration depending on matrix shape. Larger matrices (more rows/cols) show stronger concentration because the null ρ decreases while RLVR ρ is relatively stable.

The table above was corrected against `outputs/spectral_null.json` on 2026-09-10;
the earlier prose contained incorrect null means. These four shapes cover the
196 transformer projections, excluding the embedding/head aliases. Gaussian
leading singular values used 20-step power iteration and are approximate from
below; the resulting concentration ratios can consequently be slightly high.

---

## Phase 11: Gate Analysis (gate_analysis.py)

**Confirmed gate statistics** (paired, 50 calibration problems, 56 o_proj/down_proj projections, prompt tokens only):

| Metric | Value |
|--------|-------|
| Mean gate magnitude ratio tgt/src | **0.456** (target = 45.6% of source) |
| Median ratio | 0.415 |
| Std of ratio | 0.244 |
| Fraction of projections with ratio < 0.5 | 66.1% |
| Paired sign agreement | **88.0%** (12.0% polarity inversion) |

---

## Phase 12: Null Controls (null_controls_minimal.py)

**Protocol:** 2 seeds, 50 problems each, using TEST subset. Reported as directional evidence.

| Control type | Mean acc | Std | vs. Baseline (36%) |
|-------------|----------|-----|--------------------|
| Random directions (matched norm) | 38.0% | 2.0% | +2 pp |
| Random sign flips | 36.0% | 2.0% | 0 pp |
| Wrong-layer permutation | 38.0% | 0.0% | +2 pp |
| Random K layers (not top-K) | 40.0% | 2.0% | +4 pp |

These controls used the earlier 512-token protocol and two seeds. Their baseline differs materially from the canonical evaluator. They cannot establish that signs or layer rankings are necessary, and 36% is an empirical baseline rather than a meaningful chance rate for free-response mathematics.

---

## Updated Summary of Key Findings

1. **RLVR spectral concentration:** 39–173× the approximate shape-matched Gaussian reference (varies by matrix shape), with mean rank-1 fraction 25.8% across 198 named entries. This includes the tied embedding/head twice; Phase 14 reports unique-matrix and projection-only counts.

2. **Same-model rank-1 recovery:** 65% vs 72% full RLVR, retaining 81.6% of the measured accuracy gain over 34% source base on the earlier n=100 evaluator. This is a same-model reconstruction result.

3. **Cross-model improvement is unestablished:** MeanDiff +3.5 pp and SVD +2.25 pp on n=400; paired intervals include zero and all primary McNemar p-values exceed 0.05.

4. **Preliminary n=50 results were optimistic:** The +10–14 pp figures from exploratory runs do not hold at full n=400 scale, consistent with small-sample selection effects.

5. **Gate mismatch is confirmed but causal evidence is weak:** Target gates are 45.6% of source magnitude with 12% polarity inversion. However, replacing target gates with matched source gates in the causal mediation experiment produces no measurable benefit (+0.8 pp vs +1.0 pp for shuffled — essentially identical).

6. **SVD construction has traceable provenance:** It avoids running the RLVR model (weight delta plus one source calibration pass). Singular-value layer weights are a heuristic, and the results establish neither superiority nor equivalence to mean-difference steering.

7. **Null controls need canonical reruns:** Earlier random and permutation controls do not validate structure because their generation protocol differs.



---

## Conclusions and Novel Contributions (Updated)

### What's Novel
1. **Analytical lens:** The elementary rank-one forward identity motivates an empirical gate analysis. We make no priority claim for this algebraic identity.
2. **SVD-derived steering vectors:** Extracting principled steering directions from RLVR weight deltas; requires only weight delta + single source calibration pass (no RLVR-model inference)
3. **Evaluation artifacts:** Disjoint within-run calibration/validation/test splits and paired statistics; historical test reuse and noncanonical null controls limit confirmatory claims.
4. **Gate mediation experiment:** A controlled comparison of matched and shuffled prompt-average source gates, with a null result in the tested intervention scope.

### Historical Numbers (n=400, previously exposed TEST, McNemar p > 0.05 for all)
- **Baseline (Qwen2.5-1.5B-Instruct):** 46.2%
- **MeanDiff steering (α=0.01):** 49.8% (+3.5 pp, p=0.125)
- **SVD top-5 steering (α=1.5):** 48.5% (+2.2 pp, p=0.298)
- **SVD full (α=1.5):** 47.5% (+1.2 pp, p=0.672)

### Honest Assessment
The preliminary n=50 results (+8–14 pp) were exploratory and subject to positive
selection bias. The n=400 evaluation gives +1–4 pp, all non-significant, and also
has historical exposure. Phase 13 specifies an independent fixed-sample test of
a new supervised candidate. More data can narrow uncertainty; it cannot ensure
that a positive effect exists. Independent source runs, targets and benchmarks
are needed to assess generalizability.

---

## Project Structure

```
rlvr-vectors/
├── extract_vectors.py          # Phase 1: SVD analysis
├── eval_lean.py                # Phase 2: Transfer evaluation
├── compare_vectors.py          # Phase 3: 1-shot vs full RLVR
├── analysis.py                 # Phase 4: Plots
├── approach_steering.py        # Activation steering
├── approach_selective.py       # Selective layer transfer
├── approach_ancestor.py        # Common ancestor
├── approach_alignment.py       # Procrustes (failed)
├── analytical_connection.py    # Phase 5: v^T*x analysis
├── recalibrated_transfer.py    # Phase 6: Recalibrated weight transfer
├── svd_steering.py             # Phase 7: SVD steering (o_proj level)
├── overnight_suite.py          # Phase 7: SVD vs mean-diff (residual stream)
├── shared_eval.py              # Unified eval: disjoint splits, math-verify, McNemar
├── paper_eval_suite.py         # Phase 8: Clean n=400 evaluation (VAL/TEST splits)
├── gate_analysis.py            # Phase 10-11: Spectral null + paired gate stats
├── gate_mediation.py           # Phase 9: Causal gate mediation experiment
├── null_controls_minimal.py    # Phase 12: Multi-seed null controls (fast)
├── comprehensive_suite.py      # Multi-source × multi-target + sign orientation ablations
├── generate_figures.py         # Figure generation from outputs/
├── train_rlvr.py               # Custom RLVR training
├── extract_custom_vectors.py   # Custom vector extraction
├── run_all.sh                  # Orchestration script
├── data/math500.json           # Evaluation dataset
└── outputs/                    # All saved results (JSON)
    ├── spectral_null.json       # Spectral concentration ratios (power iteration)
    ├── gate_analysis.json       # Paired gate stats (56 projections)
    ├── gate_mediation_results.json  # 7-condition gate mediation
    ├── null_controls.json       # Multi-seed null controls
    ├── overnight_results.json   # Preliminary SVD vs mean-diff (n=50)
    ├── spectral_data.json       # Raw SVD spectral data
    └── eval_*.json              # Individual experiment results
```

---

## Phase 13: Target-specific calibration in the source RLVR basis (2026-09-10)

**Question.** Do the source singular components form a useful adaptation basis
when their strengths are fitted to the target's actual supervised loss? Gate
magnitude omits the downstream loss derivative along the output direction. For
`y_l = W_tgt x_l + c_l sigma_l u_l (v_l^T x_l)`, the coefficient gradient is
`sigma_l E_p[sum_t (v_l^T x_{p,t,l}) (u_l^T d ell_p/dy_{p,t,l})]`, where
`ell_p` averages supervised completion loss for example `p`. The position sum
includes prompt activations, since they affect completion predictions. This
elementary chain-rule expression motivates functional calibration; it does not
establish behavioral transfer.

**Intervention.** Freeze the target and all source singular vectors. Fit one
coefficient for each of the 196 transformer projections, initialized to zero.
Embeddings and the output head are excluded. Compare against the unchanged
target, the same 196 components with coefficient 1, and an equally trained random
basis with the same singular values and parameter count. Random directions match
weight norms, not activation amplitude. This is **supervised adaptation** using
human MATH training solutions, not training-free transfer or target RLVR.

**Prospective record.** `research_protocol.md` predates these fits and outputs; it
is an internal record rather than external preregistration. The experiment uses
Adam, lr 0.05, two epochs, batch 1 with accumulation 4, gradient clipping at 1,
coefficient clipping to [−4,4]. Epoch 0/1/2 is selected by loss on 64 development
problems. The four arms are evaluated on the existing 50-problem MATH500
validation partition. Only if SVD beats both baseline and random there will it
advance to the frozen fresh test, with no tuning on test outcomes. Primary tests
are SVD versus baseline and SVD versus random, exact two-sided McNemar with Holm
correction over those two contrasts; fixed transfer is secondary.

**Data.** `EleutherAI/hendrycks_math`, revision
`21a5633873b6a120296cce3e2df9d5550074f4a3`. Remove normalized-prompt matches to all
500 MATH500 problems and corpus duplicates; accept explicit reference-only box
format variants and exclude two remaining unparseable training references before
selection. Remaining pool: 7,495 train and 4,499 test problems. Fixed hash order
selects 256 training, 64 development-loss and 1,000 fresh test problems.
`data/transfer_calibration/manifest.json` stores every identity and split digest.
This checks textual prompt overlap, not semantic duplicates or pretraining
contamination. These identities were frozen before fitting or fresh inference.

**Implementation checks.** Seven unit tests pass: rank-one adapter/dense
equivalence with nonzero scalar gradients and frozen weights, merge preservation,
reference handling, split identity/hash disjointness, rejection of mismatched
paired identities, Holm correction, and an added direct comparison of the
normalized scalar-gradient diagnostic against an explicit dense-weight gradient.
The FP16 cached rank-one matrices were refactorized with maximum relative
residual 0.00139366. Generation stays greedy, FP16, SDPA, batch 1 and 1,024 new
tokens. New outputs save full responses, token counts, truncation flags, model
revisions and library versions. Current environment: PyTorch 2.13.0,
Transformers 5.16.1. The target baseline is rerun in this same environment.

**Historical audit.** `outputs/historical_statistics_audit.json` reproduces the
SVD and mean-difference paired results. The 47.75% full-delta projection result
comes from `items_scope_weight_transfer.json`, confirmed by `outputs/partC.log`.
`items_scope_wt_proj_only.json` contains a different, 33.75% run under the older
protocol and is excluded. The 47.75% comparator should not be labelled rank-one.

**Related work.** [SVFT](https://arxiv.org/abs/2405.19597) already learns singular
coefficients. [Reasoning Vectors](https://arxiv.org/abs/2509.01363) transfers RL
task vectors, and [UNLOCK](https://arxiv.org/abs/2604.06377) aligns activation
directions across models. A contribution here would require evidence that a
foreign RLVR basis improves target adaptation beyond matched controls. The paper
now distinguishes these precedents and the separate One-Shot RLVR and Rank-1
Reasoning papers.

**Fit results (development only):** Baseline validation is 20/50 (40%), boxed
rate 84%; all 50 extracted answers and correctness flags exactly reproduce the
saved canonical validation baseline. The SVD fit selects epoch 2: development
NLL 0.687942706 → 0.658832721 (4.23% reduction), versus 0.682114323 for the random
basis (0.85% reduction), also epoch 2. SVD training took 184.7 seconds and random
training 155.7 seconds on the A10G. Of 196 SVD coefficients, 109 are negative and
21 hit the predeclared ±4 bound; random has 99 negative and 41 at the bound.
Opposite coefficient signs reverse the full source rank-one update and are not
an SVD sign ambiguity. Improved completion likelihood alone does not demonstrate
better mathematical accuracy. Completed development generation follows below.

The completed SVD validation evaluation is **23/50 (46%) versus 20/50 (40%)**:
five gains and two regressions, exact McNemar p=0.453125, paired bootstrap interval
[−4,16] pp. This is development evidence only. Its boxed rate is 78%, below the
baseline's 84%. Serial vLLM also gives 23/50 and 78% boxed, but two per-item
correctness outcomes differ from Transformers. The unchanged-target engines
agree on all 50 correctness outcomes; seven extracted answers differ. The two
engines are therefore compared and documented separately.

The checkpoint's inherited repetition penalty is 1.1; greedy decoding retains
this setting. It is shared across all new target-model conditions. Full
generation configuration is now also saved for subsequent runs. Optional serial
vLLM validation is isolated in separate artifacts; no backend has been changed
for the canonical experiment and no fresh-test outcomes have been observed.

Completed serial-vLLM development comparison: baseline **40%**, calibrated SVD
**46%**, trained random **42%**, fixed transfer **44%**. The corresponding
Transformers outcomes are **40/46/42/40%**. Thus the candidate passes the original primary development
comparison and the additional engine check. No development p-value is treated as
confirmatory.

`audit_rank1_factors.py` additionally checks the cached factors against the actual
RLVR-minus-source checkpoint tensors: maximum relative left/right singular-pair
residuals are **0.0004754 / 0.0001051**, and maximum relative leading-sigma error
is **3.18e−6**. This checks source provenance as well as rank-one structure.
The full audit is `outputs/transfer_calibration/checkpoint_factor_audit.json`.

**Confirmation launched.** The prospective lock was created at
**2026-09-10 03:24:33 UTC**, before fresh-test inference, in
`outputs/transfer_calibration/confirmation_lock.json`. It fixes 1,000 problems in
each of baseline, calibrated SVD, calibrated random and fixed transfer. All use
serial vLLM requests, FP16, max_tokens=1024, repetition penalty 1.1 and greedy
selection. Four independent model processes share the A10G; each receives only
one problem at a time. Model provenance, source-factor audit, fitting artifacts,
dataset identities, implementation files and package versions are locked by
hash. Primary contrasts remain SVD versus baseline and SVD versus random, with
two-sided exact McNemar and Holm over those two tests. Fixed transfer is
secondary. Every arm must finish its full sample before analysis; no interim
testing, retuning, or outcome-dependent sample-size change is permitted.

Fresh MATH result status: **complete; scalar calibration did not improve accuracy**.
The full sample finished before inspection; all 4,000 saved responses were
regraded and all 12 original locked hashes verified (`confirmation_audit.json`).
The learned-basis control's coefficients and execution were locked at
**2026-09-10 09:19:56 UTC** before these MATH outcomes were first inspected;
`math_first_outcome_inspection.json` records the inspection. GSM8K outcomes
remained uninspected at this point.

| Method | Correct / 1,000 | Accuracy | Wilson 95% CI |
|---|---:|---:|---:|
| Target baseline | 496 | 49.6% | [46.5, 52.7]% |
| Calibrated RLVR SVD | 490 | 49.0% | [45.9, 52.1]% |
| Trained random basis | 497 | 49.7% | [46.6, 52.8]% |
| Fixed RLVR rank-one updates | 474 | 47.4% | [44.3, 50.5]% |

SVD versus baseline: **72 gains, 78 losses, −0.6 pp**, paired bootstrap 95%
CI **[−3.0, 1.7] pp**, exact McNemar **p=.68323**. SVD versus random:
**75 gains, 82 losses, −0.7 pp**, CI **[−3.2, 1.8] pp**, **p=.63218**.
Both original two-test Holm-adjusted p-values are 1. SVD versus fixed transfer
is secondary: +1.6 pp, 100 gains/84 losses, CI [−1.0, 4.3], p=.26876.
These are fresh confirmation results; the 4.23% development NLL reduction did
not translate into MATH accuracy. The final six-comparison analysis will retain
these same raw outcomes and recompute study-wide multiplicity adjustment.

**Numerical calibration audit.** Adapter and merged development NLLs are
0.658832721/0.658712888 (SVD), 0.682114323/0.682096848 (random), and
0.692624454/0.692533609 (fixed). All 338 serialized tensors exactly match the
reconstructed intervention in each condition; tied embeddings/head remain tied.
At the common zero-update target, the unit-Frobenius basis projection of the
development gradient has norm 0.0486601 (SVD) versus 0.00797463 (random), a
**6.10×** ratio. Selected update norms are 2.33054 and 2.16891; descent cosines
are .35288 and .34186. The gradient diagnostic was fixed at 06:34:48 UTC before
outcome inspection. It removes source singular-value scale, not differences in
activation amplitude. The accuracy result demonstrates that stronger local
loss-gradient alignment is insufficient evidence for behavioral transfer.

Post-confirmation generation diagnostics are also similar for baseline and
calibrated SVD: mean output lengths **559.66/555.04 tokens**, boxed-answer rates
**89.0/89.1%**, and token-limit rates **10.3/9.8%**. These are descriptive full-sample
statistics, not an analysis conditioned on generation outcomes. They do not
show the large answer-format degradation associated with the old 512-token bug.
Artifact: `math_generation_descriptive.json`.

**Legacy reproduction limitation.** The surviving `eval_weight_transfer.py`
expects per-matrix factor dictionaries, while the older `rank1_vectors.pt`
actually stores dense matrices. Its grader also differs from the unified
framework. The README now marks this as an archived entry point; historical
same-model aggregates remain pilot evidence, and current reproduction uses the
audited compact factors and unified evaluator.

**Input-length audit.** No train, development or fresh-test prompt exceeds the
2,048-token inference input limit; the longest fresh prompt is 900 tokens. The
1,536-token fitting limit truncates one of 256 training sequences and none of 64
development sequences. All examples retain supervised completion tokens, with
59,787 training completion tokens per epoch. Default versus explicit
`add_special_tokens=False` prompt encodings are identical for all selected
examples. This audit reads inputs and training references, not generated fresh
test outcomes (`outputs/transfer_calibration/data_length_audit.json`).

**Model-configuration audit.** Source and target projection shapes match (28
blocks; hidden width 1,536; MLP width 8,960; 12 attention and two key/value heads).
However, Math and RLVR use RoPE base 10,000, while Instruct uses 1,000,000.
All interventions preserve the target configuration. Thus compatible weight
shapes do not imply identical attention behavior; no experiment here isolates
the positional-configuration contribution. Cached configuration values and
revisions are saved in `outputs/transfer_calibration/model_configuration_audit.json`.

The [Qwen release documentation](https://qwenlm.github.io/blog/qwen2.5-math/)
describes general Qwen2.5 base initialization followed by additional mathematical
pretraining; the Math model card identifies Qwen2.5-1.5B as its base. Thus this is
transfer between diverged branches of a related family, not a test of independent
initializations or cross-family compatibility.

**Source-training overlap audit.** The published `pi1` file from
[`ypwang61/One-Shot-RLVR-Datasets`](https://huggingface.co/datasets/ypwang61/One-Shot-RLVR-Datasets)
at revision `5d37ffc0b9f44f454da37fe7d76c82c82e4a979f` contains 128 rows with one
unique user prompt. Removing the appended generation instruction, case and
punctuation yields no match in train (256), development (64), fresh test (1,000)
or MATH500 (500). None contains both the wind and sail keywords either. This
post-launch input audit does not read generated test outcomes or alter the
frozen sample. It does not exclude semantic duplication or pretraining exposure.
Artifact: `outputs/transfer_calibration/source_training_overlap_audit.json`.

![Scalar calibration development losses and selected coefficients.](figures/fig7_scalar_calibration.png)

## Phase 14: Real post-training spectral control (2026-09-10)

Compare `Instruct − Qwen general base` against `One-Shot RLVR − Qwen Math base`
over the same 196 transformer projections. This compares real checkpoint
differences, rather than only isotropic Gaussian matrices. The instruction
checkpoint difference is not a controlled SFT-only run; data, optimization,
initialization and training duration differ.

| Delta | Mean leading-component fraction | Median |
|---|---:|---:|
| RLVR | 25.626% | 22.363% |
| Instruction post-training | 3.544% | 2.755% |

The ratio of means is **7.230×**. Block power iteration (block size 2, 16–64
iterations, tolerance 1e−7) matches the existing exact RLVR fractions with maximum
relative error **1.65e−6**. Instruction fractions are power-iteration estimates;
the saved per-matrix convergence diagnostics must accompany that approximation.
This strengthens the descriptive evidence for concentration in this RLVR update
but does not establish an RLVR-specific law, semantic reasoning directions or
behavioral transfer. The 196 matrices share 28 blocks and are not independent
experimental replicates.

All cached models have `tie_word_embeddings=true`. The historical spectral file
contains 198 named entries including both embedding/head aliases. The mean is
25.807% over those names, 25.717% counting the tied weight once (197 unique
matrices), or 25.626% over the 196 transformer projections used here.

Artifacts: `spectral_posttraining_control.py`,
`outputs/spectral_posttraining_control.json`, and PNG/PDF/SVG exports of Figure 6.
The JSON records all model revisions and every per-matrix estimate.

![RLVR and instruction post-training spectra on matched projection types.](figures/fig6_posttraining_spectral_control.png)

## Phase 15: Fixed GSM8K replication (2026-09-10)

Before inspecting any fresh MATH responses or correctness results, the study is
extended to grade-school arithmetic using the same frozen coefficients. This
checks whether effects extend beyond competition math without fitting on the
second benchmark. The extension runs regardless of the MATH outcome and reports
both benchmarks. See `gsm8k_replication_protocol.md`.

The prospective lock was created at **2026-09-10 04:56:04 UTC** in
`outputs/transfer_calibration/gsm8k_replication_lock.json`. It fixes baseline,
calibrated SVD and trained random, with the same model provenance and generation
settings as MATH. No fixed-coefficient-one arm is added on this benchmark.

Dataset: `openai/gsm8k`, revision
`740312add88f781978c0658806c59bc2815b9866`, `main/test-00000-of-00001.parquet`.
All **1,319** questions survive the specified duplicate/source/training/previous
test overlap checks. No input is truncated (maximum 216 tokens). Official
references are parsed after `####`; generated answers retain the same boxed
extractor and math-verify grading. Data, code, protocol and model hashes are saved.

The expanded study uses **Holm over four** primary contrasts: SVD versus baseline
and random on MATH, and the same two on GSM8K. The original MATH-only Holm results
remain preserved; the four-contrast adjustment governs the expanded claims.
Both comparator effects must be positive and adjusted p<0.05 on a benchmark to
support the imported basis under these controls. A benchmark-specific result
cannot establish improvement on the other benchmark or broader reasoning.

Execution is queued in `run_extended_confirmation.sh`: wait for all four MATH
processes to finish, regrade all 4,000 MATH responses, verify merged-checkpoint
numerics on development data, then run the three complete GSM8K arms. The final
GSM8K analysis regrades all 3,957 responses and writes
`outputs/transfer_calibration/summary_two_benchmark.json` with the joint correction.

Status as of 09:47 UTC: **inference running; outcomes uninspected**.

### Historical figure audit during confirmation

`figures/fig4_5_forest.py` previously used hand-entered gate-mediation interval
widths and approximate p-values, despite saved paired statistics being available.
The plot now recomputes every gate contrast from the saved correctness arrays,
checks agreement with the original paired-statistics artifact, and reads the
historical steering statistics from their audited JSON. The matched-minus-shuffled
source-base prompt-mean contrast has 12 gains, 13 regressions, −0.25 pp,
paired 95% interval [−2.75, 2.25] pp and exact p=1.0. The mean-difference reference
is p=0.0966, not the old figure's illustrative 0.06. No gate comparison is
significant. Full results: `outputs/historical_gate_statistics_audit.json`.

Figures 4–5 now identify the data as historical. Figure A4 explicitly marks
earlier pilot exposure to MATH500 problems 0–49. Both root and documentation
figure copies are regenerated. These corrections use only old saved outcomes;
they do not inspect the new confirmation responses or change the locked runs.

The local paper viewer also needed a presentation fix: it previously emitted
every soft-wrapped Markdown line as a separate paragraph. It now joins wrapped
paragraphs, keeps inline math together, places the author in the title block,
scrolls wide tables and equations, and waits for deferred KaTeX loading before
rendering. JavaScript fixture checks and rendering of the complete current draft
preserve all 12 figures and find no paragraph with unbalanced math delimiters.
The method schematic (`plot_transfer_method.py`) and completed-result table
exporter (`summarize_transfer_for_paper.py`) are also in place. The latter refuses
incomplete studies and uses the four-contrast Holm values directly.

## Phase 16: Learned mathematical-basis control (2026-09-10)

At **08:47:46 UTC**, before inspecting any fresh MATH or GSM8K outcomes, we
recorded `learned_basis_control_protocol.md` and
`outputs/transfer_calibration/learned_control_decision_lock.json`. The isotropic
random control alone cannot show whether RLVR directions offer an advantage
over another learned mathematical basis.

This control uses approximate leading left/right singular directions of
`Qwen2.5-Math-1.5B − Qwen2.5-1.5B`, with unit normalization and the **same RLVR
singular values** used in the original SVD and random conditions. It therefore
isolates the directions under matched nominal weight norms; it still uses
RLVR-derived magnitudes. It fits 196 zero-initialized coefficients with the same
256 solutions, 64 development examples, two epochs, Adam lr 0.05, accumulation 4,
gradient clipping at 1, and coefficient clipping to [−4,4]. Epoch selection is
by development NLL including epoch zero. The control is tested regardless of
development accuracy, without a new accuracy-based advance rule.

`extract_learned_math_basis.py` completed all 196 CPU FP32 extractions in
**407.0 seconds**. Block power iteration uses two starts, 16–256 iterations,
relative leading-energy change below 1e−7 and pair residual below 1e−3 for
convergence. **194/196** meet those criteria; the maximum remaining relative
singular-pair residual is **0.00296437**. All estimates and convergence flags
are saved in `math_basis_extraction_audit.json`; the fixed factor file is
`math_basis_factors.pt`. A rectangular-matrix test with near leading singular
values agrees with exact SVD. A separate synthetic-outcome test checks all six
paired comparisons, preserves the original summaries, and correctly prevents a
superiority claim when SVD and the learned control tie.

The original 1,000 MATH and 1,319 GSM8K identities remain fixed. The final study
adds SVD-versus-learned-control on each benchmark and applies **Holm over six**
primary contrasts. Both the narrower baseline/random claim and the stronger
learned-control comparison are reported. Original two- and four-test summaries
remain unchanged; the expanded artifact is `summary_learned_control.json`.
All 2,319 new control responses are regraded, bringing the planned total to
**10,276 responses on 2,319 unique test problems**.

`run_learned_basis_control.sh` is queued. It waits for extraction and the original
MATH numerical audit, then fits when memory allows beside established GSM8K
workers, or after they finish. The control's coefficients and execution
configuration are locked before original fresh outcomes are inspected. After
the original GSM8K study finishes, it audits the control's merged checkpoint and
development gradient, and evaluates both complete test samples. No original
method, prediction file, fitting result or protocol lock is changed.

The learned mathematical-basis fit completed in **360.29 seconds** while sharing
the GPU with the three GSM8K workers. Its initial development NLL exactly matches
the original target (0.687942706); epoch 1 gives 0.680937769 and selected epoch 2
gives **0.676941469**. Its relative development-loss reduction is **1.60%**;
104 selected coefficients are negative and 43 reach the magnitude-four bound.
Its execution lock was created at **2026-09-10 09:19:56 UTC**, before first
inspection of the original MATH outcomes.
After all original GSM8K arms completed, the checkpoint audit passed. Adapter
and merged NLL are **0.676941469** and **0.676962160**, a change of +0.000020691.
All 338 saved tensors match the reconstructed intervention exactly, and the
embedding/head tie is preserved. The original unscaled development-gradient
projection norm is 0.0100325101 for this basis; the separate precision audit
will assess loss-scaling sensitivity for all three bases. Both complete
benchmark evaluations are running, irrespective of the original study's results.

## Phase 17: Fixed input directions with learned target outputs (2026-09-10)

The clean MATH failure motivates one bounded development follow-up, recorded in
`detector_transfer_protocol.md`. It discards each source output direction,
retains the source input direction, normalizes its gate by target training-prompt
RMS, and trains a zero-initialized target output vector. Matched random-input and
Math-specialization-input controls receive identical fitting. All use the same
source singular values. The budget is **645,120 trainable entries**, not 196;
there are 508,928 fixed input-direction entries. This is supervised frozen-input
factor adaptation related to LoRA-FA, not a new optimizer.

Use the same 256 training/64 development solutions, two epochs, Adam .001,
batch one/accumulation four, gradient clip one, fixed loss scale 4096, per-output
vector norm bound four, and epoch selection by development NLL. Before fitting,
reserve another 1,000 disjoint MATH test problems with seed 20260911. Development
generation uses only the first 100 problems of the now-exposed original MATH
confirmation. Advance only for at least five additional correct answers over
baseline and three over random on these 100. Run all three conditions, report
the learned-input control, and do not tune further if the criterion fails.
No reserve evaluation is allowed before advancement. Original GSM8K outcomes
remain uninspected while fixing this follow-up candidate and development decision.

Implementation: `detector_transfer.py`, `run_detector_development.sh`. Two tests
check dense/adapter forward and gradient equivalence, fixed loss unscaling,
frozen parameters, factor dimensions and identical source scales across controls.
Both passed before launch. Compact weights and serialization audits are retained;
a single newly owned disposable merged checkpoint limits disk use. The original
study files and pre-existing model artifacts remain unchanged.

The development lock was created at **09:48:02 UTC**. The new reserve has 1,000
questions from 3,497 eligible remaining MATH test problems after the stricter
normalization/exclusion check. The first RMS-collection process was terminated
with exit 143 after logging 128/256 prompts; the origin of SIGTERM is unknown
and there was no Python/CUDA error. No RMS summary or fit had been produced.
The partial log and an interruption record are retained, and the unchanged
experiment was relaunched. Original benchmark processes continued normally.

The retry completed all 256 RMS prompts before fitting. Median per-projection
gate-RMS ratios relative to random are **2.483** for RLVR input directions and
**1.263** for mathematical input directions (geometric means 2.450 and 1.524).
Ratios span .552–8.546 and .420–11.240, respectively. These training-prompt
measurements demonstrate that nominal weight-norm matching in Phase 13 did not
match activation amplitude. They do not establish a causal explanation for the
behavioral result. Full values: `outputs/detector_transfer/gate_rms.json`;
descriptive summary: `gate_rms_descriptive.json`.

All three fixed-input fits completed and selected epoch 2. Zero-update NLL
exactly equals 0.687942706 for every condition. The selected values are:

| Fixed input direction | Development NLL | Relative reduction | Fit wall time |
|---|---:|---:|---:|
| RLVR | 0.613012708 | 10.89% | 362.52 s |
| Random | 0.620356775 | 9.82% | 363.60 s |
| Mathematical specialization | 0.618100389 | 10.15% | 363.70 s |

Times include loading/development evaluation while sharing the GPU with the
original GSM8K workers. `selected_fits_lock.json`, created at **10:19:55 UTC**,
records all three fit/weight hashes before any development generation. Original
GSM8K scores remained uninspected. These large loss reductions are shared by
the matched controls; they are not evidence of RLVR-specific answer accuracy.
The locked development advance rule remains unchanged.

**Completed development failure.** The decision was fixed at **11:11:58 UTC**:
baseline 46/100, RLVR input 22/100, random input 21/100, mathematical input
22/100. All 400 responses were regraded (300 new generations and 100 reused
baseline responses). The advance criterion fails; this method is closed and
its fresh 1,000-problem reserve remains untouched. RLVR versus baseline has
4 gains and 28 losses; its descriptive difference is −24 pp, paired bootstrap
95% CI [−34,−14]. Development comparisons do not enter fresh inference.

Despite the accuracy loss, boxed-answer counts rise from 86 to 96/94/93 for
RLVR/random/mathematical inputs. Mean generation lengths fall from 567.73 to
182.69/240.97/244.62 tokens; token-limit counts fall from 14 to 1/3/6.
Three selected RLVR regressions contain incorrect algebra and determinant
arguments despite boxed outputs. These post-decision examples are diagnostic,
not a representative sample or a new selection criterion. Full diagnostics:
`generation_descriptive.json`; figure: `figures/fig11_detector_development.png`.

All three merge audits verify 338 saved tensors exactly. Adapter/merged NLLs
are .613012708/.613092739 (RLVR), .620356775/.620291126 (random), and
.618100389/.618054539 (mathematical). This is not a proof that engines generate
identical sequences. A separate unmerged Transformers probe of the three
selected regressions is queued. Its first attempt was killed with exit 137
during model loading alongside four vLLM workers; no diagnostic generation
completed. The original log and interruption record are retained. The unchanged
retry waits for explicit host/GPU headroom. Its outcome cannot reopen this
failed candidate.

The unchanged Transformers retry completed at **12:57:27 UTC**. On the three
selected regressions (development indices 0, 7, 8), baseline answers all three
correctly, in 560/656/564 tokens. The unmerged RLVR-input adapter answers all
three incorrectly, in 73/193/199 tokens: predictions 1, $\sqrt{2}$ and 175
versus references 8, 1 and −13. The first and third wrong answers match the
merged vLLM outputs; the second differs but remains wrong. Thus these selected
regressions are not solely artifacts of vLLM or merging. This does not establish
full-engine equivalence or a representative error rate. No new advance decision
is made. Artifact: `outputs/detector_transfer/hf_adapter_generation_probe.json`.

**Draft organization and viewer audit.** The paper now places the controlled
calibration and fixed-input studies in the main empirical sections; the full
historical steering construction and MATH500 comparisons are retained in
Appendices G–H. Main figure captions were renumbered while artifact filenames
remain stable. A viewer bug that split two-digit and appendix figure labels
was corrected. The JavaScript renderer preserved all 12 current figures,
13 tables, the title/author, and balanced inline math across 155 paragraphs;
two-digit and appendix-caption fixtures passed. This is a renderer check, not
a full browser end-to-end test.

## Phase 18: Fixed RLVR updates on general-base weights (2026-09-10)

Before inspecting Phase 17's development outcomes or any original GSM8K scores,
we fix a separate target comparison in `base_target_protocol.md`. The general
Qwen2.5-1.5B checkpoint was already cached for the learned-basis control. This
tests the original **coefficient-one, 196-projection rank-one update** on another
target, with zero target training and no amplitude or prompt sweep. Controls
are unmodified general-base weights, fixed random components and fixed learned
mathematical components, all using the same RLVR singular values.

The target uses general-base weights at revision
`8faed761d45a263340a0528343f099c05c9a4323` under the common Instruct configuration,
tokenizer and 1024-token singleton generation settings. Native configurations
differ in EOS, maximum position/window metadata and serialization fields; the
overlay harmonizes them explicitly. Both native tokenizers produce **identical
prompt token IDs on all 1,050 selected inputs**. Maximum prompt length is 921.
This is a common-configuration test of base weights, not an evaluation under
every released base-model default. No source/model files are modified by the
read-only configuration overlay.

The development lock is dated **2026-09-10 11:06:16 UTC**. Development uses the
original MATH500 validation 50. A distinct 1,000-problem reserve is selected
from **2,497 eligible remaining MATH test problems** with seed 20260912, excluding
both the original study and Phase 17's reserve. Advance only for at least five
additional correct answers over baseline, three over random, and two within
the subset whose baseline output already has a boxed answer. This final guard
rejects an improvement confined to producing additional boxed answers. A
synthetic selection test covering that case and a genuine within-subset gain
passed before launch. All four development conditions must finish and be
regraded; the mathematical control is always reported.

If advanced, all four conditions receive the full new MATH reserve. Four fresh
primary contrasts are fixed: SVD vs baseline/random/mathematical, plus SVD vs
baseline within the predefined baseline-boxed subset. No new GSM8K run is
planned for this target. For final joint claims, this protocol conservatively
adds any executed fresh contrasts to the original six and Phase 17's six if
that study advances. Earlier locked summaries remain unchanged. The full
conditional family rule was fixed before either development decision.

Execution is queued after the fixed-input development run, preserving memory
headroom and all original benchmark jobs. Files: `base_target_transfer.py`,
`run_base_target_development.sh`, `test_base_target_transfer.py`, and the separate
`data/base_target_transfer/` and `outputs/base_target_transfer/` directories.

**Completed pilot: advance rule failed at 13:03:08 UTC.** All 200 responses
were regraded: baseline **0/50**, RLVR **1/50**, random **0/50**, mathematical
**1/50**. Only six baseline responses contain boxed answers; RLVR gains one
correct answer within that subset, below the required two. Its overall gains
are also below the fixed thresholds. The conditional runner records a skip,
and the independent 1,000-problem reserve remains untouched.

Boxed counts are 6/8/6/8 and token-limit counts 42/43/43/40 for
baseline/RLVR/random/mathematical. Mean lengths are 921.36/951.04/938.72/893.06
tokens. The first baseline cases include continuation into unrelated problems,
long unfinished mathematical arguments and repeated role-like text. This
near-zero baseline under the common chat interface limits the pilot's value
as a test of mathematical reasoning transfer; it does not characterize base
performance under other prompting protocols. No new prompt or scale sweep is
performed. The teacher protocol and conditional-analysis implementation were
already locked before this decision was inspected; GSM8K scores remain hidden.

A post-decision tokenizer audit verifies byte-for-byte identical tokenizer
files, including the complete 151,643-entry vocabulary, merges, added tokens,
normalization and decoder. Both native model configurations specify tied
embeddings. Thus a different output-token map does not explain these results.
Artifact: `post_decision_tokenizer_audit.json`. The completed pilot's owned
disposable merged checkpoint was removed, freeing 3,098,894,214 bytes; original
model caches, the configuration overlay, compact factors and all audits remain.

Inspection of all six boxed baseline predictions finds five direct numerical
or interval mismatches. The sixth predicts $(a^2+b^2+c^2)/4$ instead of $3R^2$
for a triangle-center identity. An equilateral triangle with circumradius one
is a counterexample: the correct sum is 3, while the prediction is 9/4.
This diagnostic changes no grading flags and confirms that the near-zero
boxed-answer score is not an obvious equivalence-grading artifact. Record:
`post_decision_boxed_answer_audit.json`.

## Phase 19: Final candidate — teacher-trace scalar calibration (2026-09-10)

After Phase 17's failure, `teacher_trace_protocol.md` fixes the final method
candidate in this run. No further candidate or tuning sweep follows it.
Original GSM8K and general-base development scores remain uninspected. The
hypothesis is that calibrating the small scalar update on verified source
solutions may differ from fitting human-written solutions, while the original
parameter budget avoids the larger fixed-input fit's observed degradation.
This is a hypothesis to test, not a claimed explanation of that failure.

Generate exactly 320 greedy source-teacher attempts for the original 256/64
training/loss-development problems at 1024 new tokens and batch one. Preserve
all attempts; retain only correct boxed answers that stop before the length
limit. Final-answer verification does not verify each reasoning step. Retained
training examples are rounded down in original order to a multiple of four.
Require at least 128 training and 32 development traces, or stop the candidate
without target fitting. No additional teacher sampling is permitted.

Fit 196 zero-initialized scalar coefficients in each of the three frozen bases
(RLVR, random, mathematical specialization) using identical retained teacher
traces, source singular values, Adam .05, two epochs, batch one/accumulation four,
clip one, bounds [−4,4] and loss scaling 4096. Select epoch 0/1/2 by teacher-trace
development NLL. The 2048-token training cap must not truncate any retained
trace. This is supervised distillation; comparison with Phase 13 does not
isolate supervision source because sample counts, sequence budget and gradient
scaling also differ. The three conditions within Phase 19 are matched.

Lock all three selected fits before generation on the same 100 exposed
development questions. Advance only for ≥5 additional correct answers over
baseline, ≥3 over random, and ≥2 within the baseline-boxed subset. The new
1,000-problem MATH reserve is selected from **1,497 eligible remaining problems**
with seed 20260913, excluding both previous follow-up reserves and all original
data, normalized duplicates and the source training prompt. A failed data or
development gate leaves this reserve untouched. No new GSM8K run is planned.

If advanced, perform four fresh contrasts as in Phase 18. The final joint Holm
family includes the original six plus four for each of Phases 18/19 that
advances (6, 10 or 14 in total). Phase 17 executes no fresh comparisons. Earlier
analyses remain intact. Original GSM8K outcomes stay uninspected until this
final candidate's selected fits and development decision are fixed.

Implementation: `teacher_trace_calibration.py`, `run_teacher_trace_calibration.sh`.
Both data-filter tests and the shell syntax check passed before preparation.
Preparation verifies pinned model files and teacher/student prompt token IDs,
then freezes code/data/provenance. Teacher generation waits for the original
learned-control numerical audit and the queued Transformers diagnostic, with
explicit host/GPU memory gates. All merged conditions require NLL and exact
serialization audits. Only owned disposable checkpoints may be removed;
compact coefficients, raw traces and provenance remain permanent.

The final development lock was created at **2026-09-10 12:01:05 UTC**. Native
teacher/student prompt token IDs agree on all 320 inputs; the maximum prompt
length is 868 tokens. `audit_study_partitions.py` separately checked all seven
input partitions (historical MATH500, human train/dev, original MATH confirmation,
and all three follow-up reserves): zero within-partition duplicates, zero
between-partition overlaps and zero source-training-prompt matches under both
whitespace-only identity and stricter alphanumeric normalization. The audit
explicitly verifies the intentional reuse of the original first 100 problems
for two follow-ups, MATH500 validation for the general-base pilot, and 256/64
original training/development inputs for the teacher. It loads no model outcomes.
Full artifact: `outputs/study_partition_audit.json`. These checks do not exclude
semantic duplication or pretraining contamination.

**Post-confirmation gradient precision audit.** The original development
gradient diagnostic divides each FP16 loss by 64 without scaling. Small
back-propagated values could therefore underflow before accumulation into FP32
coefficient gradients. `audit_gradient_precision.py` fixes a separate numerical
audit at loss scales 1024 and 4096 for all three bases on the same 64 development
examples and unchanged zero-update target. No parameters are fitted and no
test scores are read. A small half-precision test demonstrates an unscaled
gradient rounding to zero while the scaled/unscaled-back gradient agrees with
the analytic derivative within 0.2%; it passed before the audit was queued.
The original diagnostic will be preserved, with vector differences and projected
norm ratios reported for both new scales. This post-confirmation sensitivity
check is distinct from the prospectively specified original diagnostic.

**Conditional confirmation implementation.** At **12:58:12 UTC**,
`outputs/followup_analysis_plan.json` froze `followup_confirmation.py`,
`run_followup_confirmation.sh` and `analyze_completed_research.py`, before
inspection of either remaining development decision or original GSM8K scores.
These implement the already specified conditional fresh tests; they add no
candidate or tuning choice. A failed advance rule prevents reserve access.
For an advanced candidate, all four 1,000-problem conditions run serially under
the original singleton/1024-token settings. CPU reconstruction is accepted only
when its serialized weight hashes exactly match the GPU-merged development
checkpoint; all 338 tensors are checked. The final analysis regrades all 4,000
responses and retains every primary contrast. Syntax checks passed before locking.
The two conditional workflows are queued in order after existing development
and original learned-control evaluation finish, preventing competing model loads.

The joint analysis preserves the predeclared **6/10/14 executed-test Holm family**.
It additionally reports a stricter sensitivity correction over **all 14 potential
slots**, padding unexecuted follow-up contrasts with p=1. This additional check
was specified while original GSM8K scores remained uninspected; it does not
replace or erase the original analyses. Both adjustments will be reported.

The current paper keeps historical gate details in Appendix I and complete
bounded follow-up methods in Appendix J, with their findings and status retained
in the main text. The reorganized renderer passes 13 figures and balanced
inline math across 165 paragraphs, including appendix figure labels. Both paper
copies remain synchronized. This is a local renderer check, not browser testing.

**Teacher curation and scalar fits completed.** The fixed 320-attempt budget
yielded 178 eligible training and 47 loss-development traces at 14:30:50 UTC.
The planned multiple-of-four rounding retained 176 training traces. They contain
91,307 completion tokens per epoch (mean 518.79, maximum 1,013); retained
development traces contain 23,423 completion tokens. No retained trace was
truncated by the 2,048-token training cap. All three fits selected epoch two:

| Basis | Initial dev NLL | Selected dev NLL | Negative coefficients | Coefficients at bound |
|---|---:|---:|---:|---:|
| RLVR | .274018963 | .260568017 | 80 | 2 |
| Random | .274018963 | .272684350 | 106 | 0 |
| Mathematical | .274018963 | .270742174 | 86 | 0 |

All three selected fits were locked before development generation. Original
GSM8K scores remain uninspected until the development decision is fixed.

The selected-fit lock is dated **14:45:27 UTC**. The first RLVR merge audit gives
adapter/merged NLL **.260568017/.260574564** (change +.000006548), with all 338
saved tensors verified. These numerical checks do not establish behavioral
equivalence across inference engines.

The paper's main text now prioritizes the real post-training spectral comparison,
calibration and independent behavioral tests. Gaussian references, the identity
illustration and detailed gate plots remain in Appendix A; the development
engine comparison and learned-control chronology remain in Appendix F. No
results or limitations were removed in this reorganization.

All three teacher-trace merge audits completed before their respective
development evaluations:

| Basis | Adapter NLL | Merged NLL | Change | Saved tensors checked |
|---|---:|---:|---:|---:|
| RLVR | .260568017 | .260574564 | +.000006548 | 338 |
| Random | .272684350 | .272691085 | +.000006735 | 338 |
| Mathematical | .270742174 | .270718250 | −.000023925 | 338 |

The paper now explicitly records that the original human-solution scalar fits
use FP16 model operations, FP32 coefficients and `(loss / 4).backward()` without
loss scaling. The separate scaled audit measures the original local diagnostic;
it does not establish full-precision equivalence of the original optimization
trajectory. Teacher fits use scaling but also change supervision, so they do
not isolate this numerical choice.

`finalize_research_artifacts.sh` is queued to export the complete joint analysis,
development tables, publication tables and benchmark figures only after all
required stages finish. `cleanup_teacher_development_checkpoint.py` is separately
queued behind the completed teacher decision. It verifies ownership, all three
merge audits and the final checkpoint hash before deleting only that regenerable
development checkpoint; fits, factors, raw responses and audits are preserved.

**Teacher development decision — passed, 16:05:47 UTC.** All 400 responses were
regraded. The RLVR candidate scores **52/100**, versus **46 baseline**, **46
random** and **51 mathematical**. SVD versus baseline/random each has 11 gains
and five regressions: +6 pp, paired interval [−2,14] pp, exact p=.210. Versus
mathematical it has seven gains and six regressions: +1 pp, interval [−6,8] pp,
p=1. Within the 86 baseline-boxed problems, counts are 46/50/45/49 in
baseline/SVD/random/mathematical order; the +4-answer SVD effect passes that
part of the rule. Boxed counts are 86/88/88/87, token-limit counts 14/11/12/13,
and mean token counts 567.73/562.24/568.26/558.65. This is development selection,
not significant transfer. The untouched 1,000-problem reserve now requires all
four fixed conditions. Final primary inference will use **ten** contrasts,
with the separate **14-slot sensitivity** correction retained.

The completed development checkpoint was removed after ownership and hash
verification, freeing **3,098,893,956 bytes**. All compact fits, factors, raw
responses and numerical audits remain. The conditional confirmation is queued
behind completion of the original learned-control evaluation. There is no
new method selection, refitting or decoding change.

**Original GSM8K outcome inspection — 16:07:14 UTC.** The first score inspection
is recorded in `gsm8k_first_outcome_inspection.json`, after the teacher decision.
All four GSM8K conditions have finished (5,276 responses): baseline **887/1,319
(67.25%)**, SVD **733 (55.57%)**, random **861 (65.28%)**, mathematical **878
(66.57%)**. SVD versus baseline has 60 gains/214 regressions, −11.68 pp,
interval [−14.03,−9.25], raw p=1.8641e−21. Versus random it has 73 gains/201
regressions, −9.70 pp, interval [−12.13,−7.28], p=5.3180e−15. The original
3,957 responses were all regraded; the final learned-control audit still awaits
its remaining MATH arm before producing the complete six-test artifact.

**Post-outcome formatting diagnostic.** Boxed counts are 1,253/1,047/1,227/1,230
and token-limit counts 2/3/2/1 for baseline/SVD/random/mathematical. Mean lengths
are 310.72/276.99/305.76/305.78 tokens. Correctness among each condition's own
boxed outputs is 70.79/70.01/70.17/71.38%; these are different subsets, not a
causal comparison. `gsm8k_formatting_diagnostic.json` preserves these counts,
raw-file hashes and the first three unboxed examples per condition. Some give
the correct numerical answer without a box (e.g. SVD index 0 gives 90); others
are mathematically wrong. No score or extraction rule was changed. The locked
endpoint combines answer correctness and requested-format compliance, so its
large decrease must not be described as an isolated loss of mathematical skill.

**Original study completed, 16:23 UTC.** The learned mathematical control gives
**499/1,000 MATH (49.9%; Wilson [46.8,53.0]%)**. SVD versus this control has
73 gains/82 regressions: −0.9 pp, paired interval [−3.3,1.5], raw p=.52063,
six-test Holm p=1. On GSM8K the same comparison has 61 gains/206 regressions:
−10.99 pp, interval [−13.34,−8.64], raw p=1.4347e−19. All 2,319 additional
control responses were regraded, completing **10,276 responses on 2,319 distinct
test problems**. `summary_learned_control.json` passes all audits and confirms
no benchmark gain against baseline/random or all three comparators.

Original six-test Holm p-values for SVD versus baseline/random/mathematical are
**1/1/1 on MATH** and **1.1185e−20 / 2.1272e−14 / 7.1734e−19 on GSM8K**;
the GSM8K effects are adverse boxed-answer effects. The original two- and
four-test summaries remain preserved. The new benchmark figures are generated
from the completed six-test artifact and explicitly state that unboxed answers
count as incorrect.

**Gradient precision audit completed, 16:24:57 UTC.** All six scaled measurements
exactly reproduce NLL .687942706 and have zero zero-valued aggregate scalar
gradients. At scale 4096, projected norms are **.049436719 RLVR**, **.007959395
random** and **.009903454 mathematical**. SVD/random ratios are **6.211375** at
scale 1024 and **6.211115** at scale 4096. Relative vector changes between scales
are .0614%, .0561% and .1592%; between the original unscaled estimate and 4096
they are **9.958%, 7.373% and 33.174%**. The norm advantage survives, but the
componentwise original estimate is less reliable, especially for the learned
mathematical basis. The paper replaces the main numerical claim with this
post-confirmation audit and preserves the original estimates in Appendix E.
This audits local gradients, not full-precision optimization equivalence.

## Phase 20: Independent confirmation of teacher-trace calibration (2026-09-10)

The fixed development pass requires this test; it is not optional after seeing
the negative original GSM8K scores. `confirmation/execution_lock.json` was
created at **16:23:34 UTC** before any reserved inference. It fixes all four
conditions and 1,000 problem identities, with a maximum prompt length of 1,364
tokens. Every condition uses FP16 vLLM, one active request, greedy decoding,
repetition penalty 1.1, 1,024 new tokens and the original target EOS IDs.
No model, fitting result, decoding strength, sample size or endpoint is changed.

All four conditions run to completion before any fresh score inspection.
Four primary contrasts (SVD versus baseline, random and mathematical overall,
plus versus baseline on the baseline-boxed subset) join the six original tests.
Final claims use the **ten-test Holm family**, alongside the previously fixed
**14-slot sensitivity** correction. The baseline has started; subsequent
interventions must reconstruct the exact frozen development weight hashes
before generation. `finalize_research_artifacts.sh` waits for the complete
fresh summary before exporting the final joint analysis.

**CPU reconstruction preflight, 16:55:24 UTC.** While the native baseline was
generating, the unchanged `followup_confirmation.py merge` command reconstructed
the SVD intervention on CPU. It passed exact full-file identity against the
frozen GPU development checkpoint (`f3ac06f5d6b04fa6...`) and verified all 338
saved tensors. `confirmation/cpu_reconstruction_preflight.json` records the
complete hash and audit. No extra inference or score inspection occurred.
The frozen runner will reconstruct again immediately before the SVD arm;
the condition order and all experimental settings remain fixed.

### Phase 20 completion and final inference, 21:29 UTC

All four arms completed 1,000 problems each with no changes to the frozen
models, decoding, sample size or endpoints. Baseline completed at approximately
17:40 UTC, SVD at 18:57, random at 20:13 and mathematical at 21:29. Every merged
intervention verified all 338 saved tensors and exactly matched the full
weight-file hash of its frozen development checkpoint. The final regrading
completed at **21:29:19.141052 UTC**; joint inference completed at
**21:29:33.404964 UTC**. First agent score inspection was recorded at
**21:29:54.604937 UTC** in `confirmation/first_outcome_inspection.json`, after
all four full arms and all 4,000 regrades were complete.

**The development gain did not replicate.** Teacher-calibrated RLVR gives
470/1,000 versus baseline 467, random 469 and mathematical 456. The baseline
effect is +0.3 pp, paired CI [−2.1,2.8] pp, exact p=.871618. All four fresh
Holm-adjusted p-values equal one under both prespecified corrections. Within
the 882 baseline-boxed problems, the effect is −1.25 pp, not positive.

The completed confirmation record comprises **14,276 regraded responses on
3,319 distinct test problems**: original MATH 5,000 responses, original GSM8K
5,276, and teacher MATH 4,000. No positive transfer comparison is established.
Only the three adverse original GSM8K boxed-answer effects survive correction;
their large formatting confound remains explicit. These null confirmations
do not prove impossibility or equivalence. No further method, endpoint or
tuning sweep follows this completed study.

The following tables are exported from the completed joint summary. Bootstrap
intervals are pointwise; different methods and independent test samples are
not pooled. The paper abstract, contributions, main results, conclusion and
Appendix K now reflect these final outcomes; Figure 6 shows the teacher test.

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

### Final artifact verification

`audit_completed_research.py` passed at **21:36:34 UTC**, checking 65
recorded artifact hashes in addition to the protocol verification functions.
It independently recomputed all ten exact McNemar p-values from discordant
counts and both Holm corrections, checked the three fresh reconstruction
audits, and verified the recorded 14,276 regrades and 3,319 distinct test IDs.
`outputs/completed_research_audit.json` retains the full verification record.

The local paper renderer produces 16 figures and 17 tables, with no unbalanced
inline-math paragraphs. All referenced figure files exist and match their
copies under `docs/`; `paper_draft.md` and `docs/paper.md` are identical.
The new teacher-confirmation figure was visually checked. `git diff --check`
passes. This is a Markdown/JavaScript rendering check, not an end-to-end browser
test or verification of NeurIPS PDF page limits.

All execution jobs have exited successfully and the GPU is idle. After the
final audit, the owned, regenerable fresh merged checkpoint was removed,
reclaiming 3,098,893,890 bytes. Its full weight hash was verified first;
`confirmation_disposable_checkpoint_cleanup.json` records the cleanup. Raw
responses, teacher attempts, selected fits, factors, protocols, locks and all
audits remain available. No preexisting user checkpoint or model cache was
removed, and no files were committed, pushed or published.

**Assessment of the original goal.** The significant positive cross-model
transfer result was not achieved. The completed evidence supports a narrower
study of the gap between spectral/loss diagnostics and answer accuracy for
this source–target pair. It does not establish that transfer is impossible,
nor does it justify claiming a submission-ready positive-transfer method.

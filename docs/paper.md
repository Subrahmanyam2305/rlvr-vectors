# Low-Rank RLVR Transfer Across Models: Structure, Calibration, and Behavioral Tests

**Subrahmanyam Arunachalam**

---

## Abstract

Low-rank reconstruction of an RLVR checkpoint need not imply that its updates
transfer to another model. We study this distinction between Qwen2.5-Math-1.5B
and Qwen2.5-1.5B-Instruct. Across 196 transformer projections, the leading
component captures a mean 25.6% of RLVR delta energy, compared with 3.54% for
an instruction-post-training delta of the same shapes. A local forward identity
separates each rank-one update into an input-dependent gate and an output
direction. Target prompt-average gates are attenuated, but matched source-gate
replay does not outperform shuffled replay. We then fit 196 target-specific
coefficients in the frozen RLVR singular basis using 256 human MATH solutions.
Development completion loss falls 4.23%, versus 0.85% for matched random
directions. Nevertheless, a prospectively fixed 1,000-problem MATH confirmation
gives 49.0% accuracy, compared with 49.6% baseline and 49.7% trained random
(paired exact $p=.683$ and $p=.632$). On 1,319 GSM8K questions, the same
calibration reduces the locked boxed-answer score from 67.2% to 55.6%, alongside
a boxed-answer-rate drop from 95.0% to 79.4%; this endpoint does not isolate
mathematical capability from format compliance. A final candidate instead fits
the same 196 coefficients on 176 answer-verified RLVR teacher solutions. Its
independent 1,000-problem confirmation gives 47.0%, versus 46.7% baseline and
46.9% trained random: +0.3 pp against baseline, paired 95% interval
[−2.1,2.8] pp. No positive comparison is significant in the final ten-test
Holm family. Across 14,276 regraded confirmation responses, these results
separate spectral concentration and favorable local loss geometry from
demonstrated cross-model answer-accuracy transfer.

---

## 1. Introduction

Large language models (LLMs) have demonstrated improved mathematical benchmark performance after Reinforcement Learning with Verifiable Rewards (RLVR) [1, 2]. A striking observation from recent work [13] is that dominant low-rank components of some RLVR weight deltas preserve much of the measured benchmark gain. This suggests an appealing geometric picture: at least for some checkpoints, a behaviorally important part of the update may lie along only a few directions. Whether those directions encode a portable "reasoning skill," rather than checkpoint-specific structure, remains unresolved.

This observation raises a natural question: *Which parts of an RLVR update
remain useful after transfer to another model?* Answering it requires separating
three claims: the update has low-rank structure; that structure is useful for
the source checkpoint; and it improves a target's behavior beyond matched
alternatives. The first two do not entail the third. We examine both direct
interventions and supervised target calibration, without additional target RLVR.

In this paper, we investigate this question through formal analysis and empirical study. Our contributions are:

1. **Spectral characterization with a learned comparator:** Across 196 transformer projections, the RLVR delta's mean rank-one energy fraction is 25.6%, versus 3.54% for Instruct-minus-general-base (7.23×). This descriptive comparison complements shape-matched Gaussian references; it does not isolate the training objective from data, duration or initialization.

2. **Low-rank forward identity:** We show that applying a rank-1 weight delta to a linear layer is equivalent to input-conditional activation steering (Proposition 1), where the steering magnitude depends on alignment between the input and a learned "trigger direction." This is a local, per-layer identity; SVD-derived steering at the residual stream is a heuristic *motivated by* this identity but is not equivalent to it.

3. **Cross-model gate analysis:** We characterize prompt-level gate differences across 56 paired `o_proj`/`down_proj` projections. Target gate magnitudes average 45.6% of source magnitudes (median 41.5%), and the mean sign-disagreement rate across projection-problem pairs is 12.0%. A controlled comparison of matched and shuffled source prompt-average gates finds no difference (47.0% vs. 47.25%; direct McNemar $p=1.0$), limiting the explanatory power of these coarse gate statistics.

4. **Controlled behavioral tests of supervised singular-basis transfer:** Human-solution calibration and a subsequent teacher-trace candidate improve development completion loss more than matched random directions, yet neither establishes an accuracy improvement on its own independent 1,000-problem MATH test. The original calibration also reduces the GSM8K boxed-answer score, with a substantial formatting confound. Saved responses, paired inference, learned controls and numerical merge checks make all 14,276 confirmation responses auditable. Earlier MATH500 steering pilots remain exploratory because their evaluation pool was previously exposed.

---

## 2. Related Work

**RLVR for reasoning.** DeepSeek-R1 [1] and subsequent work [2, 4] demonstrated that reinforcement learning with verifiable rewards (correct/incorrect on math problems) can dramatically improve LLM reasoning. The One-Shot RLVR paper [3] demonstrated strong gains with a single training example. Rank-1 Reasoning [13] separately studied low-rank parameter differences and their behavioral effects; these are distinct contributions.

**Model merging and weight interpolation.** Task arithmetic [5] and model merging techniques [6, 7] modify model weights by adding or interpolating weight deltas. These methods often work best when source and target share architecture and pretraining. Our work studies one local algebraic lens through which cross-model degradation can be analyzed.

**Activation steering.** Representation engineering [8] and steering vectors [9, 10] modify model behavior by adding fixed vectors to internal activations during inference. These methods have been applied to control style, truthfulness, and task behavior. At an individual linear projection, a low-rank weight update can be written as an input-dependent activation addition. Our post-block intervention is only heuristically related to that exact identity.

**Direct transfer and singular-basis adaptation.** Reasoning Vectors [14] transfers a GRPO-minus-SFT task vector to compatible models. UNLOCK [15] transfers activation directions through low-rank source–target alignment. SVFT [16] learns coefficients in a singular-vector basis. Our target-calibration experiment applies scalar fitting to another model's RLVR delta basis; neither scalar fitting nor cross-model alignment is itself a novelty claim.

**Low-rank structure in fine-tuning.** LoRA [11] exploits low-dimensional parameterizations of fine-tuning updates. We measure the spectral concentration of one RLVR checkpoint, but do not claim that its concentration is unique to RLVR without comparisons to realistic fine-tuning deltas.

---

## 3. Problem Formulation

### 3.1 Setup

Consider two language models sharing the same architecture:
- **Source base model** with eligible parameter matrices $\{W_l^{\mathrm{src}}\}_{l=1}^{M}$
- **RLVR-trained model** with corresponding matrices $\{W_l^{\mathrm{rlvr}}\}_{l=1}^{M}$, obtained by applying RLVR to the source base

The weight delta for matrix $l$ is:
$$\Delta W_l = W_l^{\text{rlvr}} - W_l^{\text{src}}$$

We also have a **target model** with corresponding matrices $\{W_l^{\mathrm{tgt}}\}$ (different weights but the same architecture) to which we wish to transfer the update.

### 3.2 Spectral Decomposition

Applying SVD to each weight delta:
$$\Delta W_l = U_l \Sigma_l V_l^T = \sum_{i=1}^{r_l} \sigma_{l,i} \cdot u_{l,i} \cdot v_{l,i}^T$$

where $\sigma_{l,1} \geq \sigma_{l,2} \geq \cdots$ are the singular values, $u_{l,i}$ are left singular vectors (output directions), and $v_{l,i}$ are right singular vectors (input directions).

The **rank-1 fraction** for matrix $l$ is:
$$\rho_l = \frac{\sigma_{l,1}^2}{\sum_i \sigma_{l,i}^2} = \frac{\sigma_{l,1}^2}{\|\Delta W_l\|_F^2}$$

### 3.3 Transfer Objective

Given the rank-k approximation $\Delta \hat{W}_l = \sum_{i=1}^{k} \sigma_{l,i} \cdot u_{l,i} \cdot v_{l,i}^T$, the weight-space transfer operation applies:
$$W_l^{\text{transfer}} = W_l^{\text{tgt}} + \alpha \cdot \Delta \hat{W}_l$$

where $\alpha$ is a scaling hyperparameter. The goal is to improve reasoning performance of the target model through this modification.

---

## 4. Algebraic Lens: Low-Rank Forward Identity

### 4.1 Proposition

**Proposition 1** (Rank-1 weight modification as input-conditional activation steering). *For any linear layer with rank-1 weight modification $\Delta W_l = \sigma_1 u v^T$, the modified layer output on input $x$ satisfies:*

$$y^{\text{new}} = y^{\text{old}} + \sigma_1 \cdot (v^T x) \cdot u$$

*where $y^{\text{old}} = W_l x$. This is equivalent to adding an activation steering term with:*
- *Steering direction:* $u$ *(fixed, input-independent)*
- *Steering magnitude:* $\sigma_1 \cdot (v^T x)$ *(input-dependent, gated by alignment with* $v$*)*

**Derivation.** Direct computation:
$$y^{\text{new}} = (W_l + \sigma_1 u v^T) x = W_l x + \sigma_1 u (v^T x) = y^{\text{old}} + \sigma_1 (v^T x) u$$

where the last step uses $v^T x \in \mathbb{R}$. $\square$

**Scope.** This identity applies to a single linear projection in isolation. The historical residual-stream experiments derive vectors from 56 `o_proj` and `down_proj` matrices, combine them per block, and inject the results after each block. That heuristic is motivated by Proposition 1 but is not equivalent to it. The new calibrated rank-one method retains both singular vectors and applies the operator at its original projection; its adapter and merged-weight implementations are compared numerically because FP16 rounding can produce differences.

### 4.2 Interpretation

The scalar $g(x)=v^Tx$ controls the sign and magnitude of the addition along
$u$. It measures linear alignment with the current projection input; an
approximately orthogonal input receives little perturbation. Calling $v$ an
input detector is an algebraic interpretation, not evidence that it recognizes
reasoning specifically. The functional effect also depends on the target's
downstream response to $u$.

### 4.3 Cross-Model Transfer: A Gate-Mismatch Hypothesis

**Hypothesis 1 (Gate Mismatch).** *If the goal is to reproduce the source model's local rank-1 perturbation in the target, a sufficient local condition is:*
$$v^T x^{\text{tgt}} \approx v^T x^{\text{src}}$$

*for typical inputs representing the same mathematical problems processed by source and target models respectively. When this condition fails, the local steering coefficient differs between models.*

This condition is neither necessary nor sufficient for behavioral transfer: scaling may compensate for different gates, while equal gates do not ensure that $u$ has the same functional effect or that downstream layers respond similarly. We therefore test gate mismatch as one possible factor rather than as a complete explanation.

---

## 5. Empirical Analysis

### 5.1 Experimental Setup

**Models.** We use:
- Source base: Qwen2.5-Math-1.5B
- Source RLVR: One-Shot-RLVR-Qwen2.5-Math-1.5B (trained on single problem with RLVR [3])
- Target: Qwen2.5-1.5B-Instruct (same architecture, different training)

All three models have 28 blocks, hidden width 1,536, MLP width 8,960, 12 attention
heads and two key/value heads, so transferred projection shapes match. Their
positional settings differ: source and RLVR checkpoints use RoPE base 10,000,
whereas the target uses 1,000,000. All transfer arms retain the target's positional
configuration. Shape compatibility therefore does not imply identical attention
behavior, and we do not isolate the effect of this configuration difference.
Qwen reports initializing the Math series from the general Qwen2.5 base family
before further mathematical pretraining [18]. This study therefore concerns
diverged branches of a related model family, rather than independently
initialized or cross-family models.

**Evaluation.** Historical development uses MATH500 [12]; the new study uses
1,000 other MATH test problems and a fixed GSM8K replication [17]. We use greedy
decoding, `max_new_tokens=1024`, batch size 1, and `math-verify` for answer
equivalence. Two-sided exact McNemar tests compare paired correctness; paired
bootstrap intervals use 10,000 resamples and seed 42. Section 6 documents
prospective sample selection and the final multiplicity family.
The locked grader extracts the final boxed expression; an unboxed response
counts as incorrect. This endpoint therefore measures mathematical correctness
together with compliance with the requested answer format.

Historical gate calibration uses 50 MATH500 prompts (indices 450–499).
All MATH500 problems are treated as exposed development data for the new study.
Appendix H documents the historical partitions and their earlier pilot exposure.

**Methodology.** For each parameter matrix $l$, we extract $u_l, \sigma_l, v_l$ from $\text{SVD}(\Delta W_l)$. We collect input activations $x_l$ on calibration problems from both source and target models, computing $v_l^T x_l^{\text{src}}$ and $v_l^T x_l^{\text{tgt}}$.

Historical residual-steering sign conventions appear in Appendix G. The new
projection-level scalar method retains both singular vectors and is invariant
to their paired sign ambiguity.

### 5.2 Spectral Concentration

The primary comparison uses the 196 transformer projections, excluding tied
embedding/head aliases. Appendix A records the historical Gaussian reference,
alias counting and numerical limitations.

Across the same 196 transformer projections, the mean leading-component fraction
is 25.626% for the RLVR delta and 3.544% for the Qwen2.5-1.5B-Instruct minus
Qwen2.5-1.5B delta, a 7.230× ratio of means. The medians are 22.363% and 2.755%.
CPU block power iteration (block size 2; 16–64 iterations) reproduces the exact
RLVR fractions to maximum relative error 1.65e−6. The instruction-delta values
remain numerical estimates with saved convergence diagnostics.

This is a descriptive comparison of two real checkpoint differences, not a
matched SFT-versus-RLVR experiment: training data, objectives, initialization and
duration differ. It strengthens the concentration observation beyond an isotropic
null but does not establish that concentrated components encode portable reasoning.
Matrices within a model are not independent training replicates.

![Figure 1: Leading singular energy fractions for RLVR and instruction post-training deltas on 196 matched transformer projections.](figures/fig6_posttraining_spectral_control.png)

### 5.3 Gating Signal Analysis

We measure gate statistics across the 56 `o_proj` and `down_proj` parameter matrices where both SVD and calibration activations are available. We collect per-problem mean gate values using the same 50 calibration problems on the unmodified source Math base and target Instruct models (prompt tokens only), giving **paired** per-problem statistics.

| Metric | Value |
|--------|-------|
| Unweighted mean across 56 projections of $\mathbb{E}_{p}|g^{\text{tgt}}_{l,p}| / \mathbb{E}_{p}|g^{\text{src}}_{l,p}|$ | **0.456** |
| Median ratio | 0.415 |
| Fraction of projections with ratio < 0.5 | 66.1% |
| Mean paired prompt-level sign agreement | **88.0%** (12.0% sign disagreement) |

These values are measured on 56 `o_proj`/`down_proj` matrices using 50 paired calibration problems (prompt tokens only).

Generation-time gate statistics are computed separately as an unpaired distribution (generated sequences differ between models).

A historical mediation experiment replaces target gates with matched or
shuffled source-base prompt-average gates at the same 30 active projections.
Accuracy is 47.00% versus 47.25% on 400 MATH500 problems (12 gains, 13 losses;
paired exact $p=1.0$). Matching these coarse source summaries provides no
evidence of benefit over shuffling. The gates are measured on the unmodified
Math base and held constant through generation; they do not replay RLVR
teacher trajectories. Appendix I retains the full conditions and limitations.

### 5.4 Weight Transfer vs. Activation Steering

The historical comparison appears in Table H.1 (Appendix H.1). Full weight transfer on the 56 `o_proj`/`down_proj` matrices scores 47.75%, a +1.50 pp change from baseline (paired 95% CI [−2.50, 5.50], McNemar $p=0.539$). Because weight transfer, SVD residual steering, and mean-difference steering differ in intervention rank, location, normalization, and conditioning, their accuracies should not be interpreted as a controlled test of Proposition 1.

---

## 6. Supervised Calibration in a Foreign Singular Basis

### 6.1 Target-specific coefficients in the source RLVR basis

We additionally test supervised target calibration. For each of 196 transformer
projections, freeze the source singular directions and fit only $c_l$ in
$W_l^{\mathrm{tgt}}+c_l\sigma_lu_lv_l^T$. Embeddings, the tied output head and
all target parameters remain frozen. A random-basis control uses independent
isotropic $u_l,v_l$, the same source $\sigma_l$, 196 coefficients, optimizer,
initialization and training examples. It matches nominal basis-operator norms
and trainable budgets, not activation amplitudes or selected update norms.
This extends singular-coefficient tuning
[16] to a foreign RLVR delta basis and is explicitly **supervised adaptation**.
The 196 scalars count target-trained parameters; the frozen $u,v$ directions
contain 1,154,048 entries. The transfer therefore imports a substantial learned
basis even though target fitting has only 196 degrees of freedom.
Retaining both $u$ and $v$ makes this intervention invariant to the paired SVD
sign ambiguity. Unlike the residual-vector heuristic, this calibration requires
no source-model forward passes once the factors are available; fitting uses
target-model passes and human training solutions.

![Figure 2: Supervised calibration and the fixed two-benchmark design. The 196 coefficients are target-trained; both singular directions remain frozen. The previously exposed 50-problem MATH500 validation partition provides an additional development-only criterion before fresh testing.](figures/fig10_transfer_method.png)

A prospective internal protocol freezes 256 MATH training problems for fitting,
64 for development completion loss, and 1,000 additional MATH test problems for
confirmation. All are disjoint by normalized prompt identity from
MATH500, which is treated as previously exposed development data. Train with
Adam (lr 0.05), batch 1, accumulation 4, gradient-norm clipping at 1 and
coefficient clipping to [−4,4]. Choose epoch 0, 1 or 2 by minimum development NLL.
The frozen model uses FP16 and the coefficients use FP32. These original fits
back-propagate loss divided by four without loss scaling; all three bases use
that same procedure. The later scaled diagnostic audits local gradients, not
the numerical stability of the full original optimization trajectory.
A candidate must beat both baseline and random on the old 50-problem validation
partition before fresh testing. Primary fresh-test contrasts are against
baseline and random, with exact McNemar and Holm correction for two tests.

The published source $\pi_1$ training file contains 128 copies of one prompt.
After removing its appended generation instruction and normalizing case and
punctuation, we find no match in the selected training, development or fresh-test
problems, or in MATH500. This input audit does not rule out semantic duplicates
or pretraining contamination.

| Basis | Trainable scalars | Selected epoch | Development NLL |
|---|---:|---:|---:|
| No update | 0 | 0 | 0.687943 |
| Source RLVR singular basis | 196 | 2 | 0.658833 |
| Isotropic random basis | 196 | 2 | 0.682114 |
| Learned mathematical basis (§6.4) | 196 | 2 | 0.676941 |

The loss averages completion-token cross-entropy within each example, then
weights examples equally. Training sequences are truncated at 1,536 tokens;
all 256 fitting and 64 development examples retain completion tokens. One fitting
sequence is truncated, leaving 59,787 supervised completion tokens per epoch;
no development sequence is truncated. All fresh-test prompts fit the 2,048-token
input limit (maximum 900 tokens). The original SVD and random fits
take less than four minutes on the A10G, including model loading and development
loss evaluation; this excludes factor extraction, data preparation and generation
evaluation. The selected coefficients are merged into target weights before
generation, leaving no additional inference-time adapter operations.

The reductions are 4.23%, 0.85% and 1.60%, respectively. In the SVD fit, 109 coefficients
are negative and 21 reach the predeclared clipping boundary. The fitted update
therefore reverses many source components. Individual coefficient signs have not
been causally ablated. These are
supervised development diagnostics, not evidence of improved reasoning accuracy.
The initial target validation baseline exactly reproduces all 50 saved extracted
answers and correctness flags (20/50). Target decoding inherits repetition
penalty 1.1 from the checkpoint, in addition to greedy selection, batch 1 and
1,024 new tokens. All new output artifacts preserve responses, token counts,
termination flags, model revisions and software versions.

![Figure 3: Development completion loss and selected scalar distributions for RLVR, random and learned mathematical bases. These loss diagnostics do not establish improved answer accuracy.](figures/fig7_scalar_calibration.png)

### 6.2 Independent MATH confirmation

The frozen SVD candidate passes the development criterion in both Transformers
and vLLM: 23/50 correct, versus 20/50 baseline and 21/50 random. These exposed
development differences are not significant; they select a candidate for fresh
testing. Appendix F.1 reports the complete engine comparison and its limitations.

Before any fresh-test inference, an internal lock dated 2026-09-10 03:24:33 UTC
fixes the four methods, 1,000 problem identities, model and code provenance, and
the two primary contrasts. All fresh arms use vLLM 0.27.1 with FP16, greedy
decoding, repetition penalty 1.1 and 1,024 new tokens. Every model processes one
problem at a time (`max_num_seqs=1`); four independent processes share the GPU.
The full sample is completed before analysis, with no interim accuracy tests or
sample-size changes. This is a prospective internal record, not an externally
registered study. The two primary McNemar tests use Holm correction; paired
bootstrap intervals are pointwise descriptive intervals, not simultaneous ones.

The completed MATH confirmation is negative. Baseline achieves 496/1,000
(49.6%; Wilson 95% CI [46.5,52.7]%), calibrated SVD 490/1,000
(49.0%; [45.9,52.1]%), trained random 497/1,000 (49.7%; [46.6,52.8]%),
and fixed transfer 474/1,000 (47.4%; [44.3,50.5]%). Relative to baseline,
SVD gains 72 answers and loses 78: −0.6 pp, paired 95% CI [−3.0,1.7] pp,
exact McNemar $p=.683$. Relative to random, it gains 75 and loses 82:
−0.7 pp, CI [−3.2,1.8] pp, $p=.632$. Both two-test Holm p-values are 1.
The 4.23% reduction in development completion loss does not produce a
corresponding accuracy improvement on this independent sample.

All 4,000 responses were regraded from saved text. The numerical audit checks
all 338 serialized tensors in each merged intervention against reconstructed
weights. SVD adapter/merged development NLL is .658833/.658713; random is
.682114/.682097. These small merging differences do not explain a material
loss discrepancy between training and generation implementations.
Baseline and SVD mean output lengths are 559.7 and 555.0 tokens, with boxed-answer
rates of 89.0% and 89.1% and token-limit rates of 10.3% and 9.8%. These full-sample
diagnostics do not exhibit the earlier short-budget formatting failure.

![Figure 4: Original MATH confirmation, including the learned mathematical control. All three primary paired intervals include zero, and all MATH p-values adjusted over the original six tests equal one. Unboxed responses count as incorrect.](figures/fig8_transfer_confirmation.png)

### 6.3 A prospectively fixed GSM8K replication

While MATH generation was still running and before inspecting its fresh outcomes,
we extended the fixed experiment to GSM8K [17]. The extension was internally locked
at 2026-09-10 04:56:04 UTC. It uses all 1,319 main-test questions; none matches
the previously selected problems or published source training prompt under the
recorded normalization. The longest target prompt is 216 tokens, so none is
truncated. The SVD and random coefficients, target weights, prompt construction,
generation settings and grader are identical to the MATH experiment. No GSM8K
examples are used for fitting or model selection.

Baseline, calibrated SVD and calibrated random were all evaluated regardless
of the MATH outcome. For claims in the expanded study, we apply Holm correction
to all four SVD-versus-baseline/random contrasts across the two benchmarks.
The original MATH-only correction is preserved in its locked artifact. The
four-contrast analysis is retained as the original replication record; Section
6.4 expands the final study-wide family to six contrasts.
Every retained GSM8K problem is completed before its results are analyzed.

All four conditions, including the learned control in Section 6.4, have completed:

| Condition | Correct / 1,319 | Accuracy | Wilson 95% CI | Boxed answers |
|---|---:|---:|---:|---:|
| Target baseline | 887 | 67.25% | [64.7,69.7]% | 95.00% |
| Calibrated RLVR basis | 733 | 55.57% | [52.9,58.2]% | 79.38% |
| Trained random basis | 861 | 65.28% | [62.7,67.8]% | 93.03% |
| Trained mathematical basis | 878 | 66.57% | [64.0,69.1]% | 93.25% |

SVD versus baseline has 60 gains and 214 regressions: −11.68 pp, paired 95% CI
[−14.03,−9.25] pp, exact $p=1.86\times10^{-21}$. Versus random it has 73 gains
and 201 regressions: −9.70 pp, CI [−12.13,−7.28] pp, $p=5.32\times10^{-15}$.
These are decreases in the locked boxed-answer score. Mean output length is
277.0 tokens for SVD versus 310.7 baseline, with only three and two token-limit
terminations respectively. Thus the drop in boxed answers is not explained by
exhausting the generation budget.

A post-outcome formatting audit finds correctness among each condition's boxed
responses of 70.01% for SVD and 70.79% baseline. These subsets differ and are not
a causal comparison. The first three unboxed examples from each fixed output
order include both correct numerical answers and incorrect solutions. The
primary endpoint remains unchanged; this audit shows why the observed decline
cannot be interpreted as an isolated measure of mathematical capability.

Against the learned mathematical basis, SVD has 61 gains and 206 regressions:
−10.99 pp, paired interval [−13.34,−8.64] pp, exact $p=1.43\times10^{-19}$.
All three adverse GSM8K effects remain significant under the final ten-test
Holm correction: adjusted $p=1.86\times10^{-20}$, $4.25\times10^{-14}$ and
$1.29\times10^{-18}$ against baseline, random and mathematical directions,
respectively. The original six-test record remains available; Appendix K
reports the complete joint analysis including the teacher confirmation.

![Figure 5: Original GSM8K replication with all four conditions. The adverse SVD effects survive six-test Holm correction, but the score requires boxed answers and the SVD condition produces substantially fewer boxes.](figures/fig9_gsm8k_replication.png)

### 6.4 A stronger learned-basis control

The additional learned control uses leading directions of
Qwen2.5-Math-1.5B minus Qwen2.5-1.5B, normalized and paired with the original
RLVR singular values. It therefore compares learned directions at the same
196-scalar budget and fitting procedure, while still importing RLVR-derived
magnitudes. Its fit and execution were fixed before original fresh outcomes
were inspected; both full benchmarks are evaluated regardless of development
accuracy. Appendix F.3 records the extraction and timing details.

The control selects epoch two at development NLL .676941, versus the common
baseline .687943. Adapter/merged NLL is .676941469/.676962160, with all 338 saved
tensors matching the intended intervention. The final original-study family
contains six paired contrasts: SVD versus baseline, random and this learned
control on each benchmark, with Holm correction across all six. A claim of
superiority over the learned control requires its own positive, significant
paired effect.

The learned control achieves 499/1,000 on MATH (49.9%; Wilson interval
[46.8,53.0]%). SVD versus this control has 73 gains and 82 regressions:
−0.9 pp, paired interval [−3.3,1.5] pp, exact $p=.521$, six-test Holm $p=1$.
Together with its 66.57% GSM8K score, this completes the original study:
all 10,276 responses were regraded, and no positive transfer comparison is
confirmed against baseline and random or against the learned control.

## 7. Bounded Follow-ups and Teacher-Trace Confirmation

### 7.1 Development and selection

After the negative MATH confirmation, three bounded follow-ups use explicitly
exposed development problems and separately reserved test sets. Every candidate
has a fixed advance rule and matched random and learned mathematical controls;
a failed rule leaves its reserve unused. Appendix J preserves the full designs,
timestamps and numerical checks. These follow-ups are subsequent development,
not independent confirmation of improvements on the reused problems.

The completed fixed-input experiment normalizes target prompt-gate RMS and
learns 645,120 target output entries while freezing the input directions. All
three bases reduce human-solution development NLL by about 10%, but development
accuracy falls: baseline 46/100, RLVR input 22/100, random 21/100, mathematical
22/100. The RLVR fit produces more boxed answers (96% versus 86%) and shorter
responses (mean 183 versus 568 tokens), so missing formatting does not explain
the loss. The candidate fails its rule and its 1,000-problem reserve stays unused.

The coefficient-one general-base pilot also fails: baseline 0/50, RLVR 1/50,
random 0/50 and mathematical 1/50. Across conditions, 80–86% of outputs reach
the token limit and only 12–16% contain boxed answers. This severe baseline
floor limits interpretation to the common chat protocol; it is a poor setting
for diagnosing transfer of mathematical capability. Its reserve remains unused.

The final candidate fits 196 scalar coefficients on 176 answer-verified RLVR
teacher traces, selecting among two epochs and initialization using 47 separate
teacher traces. The three bases use identical data and fitting settings.
RLVR development NLL falls from .274019 to .260568, versus .272684 for random
and .270742 for mathematical directions. It passes its fixed generation
development rule: 52/100 versus 46/100 baseline,
46/100 random and 51/100 mathematical directions, including four additional
correct answers within the 86 baseline-boxed problems. The +6 pp development
effects against baseline and random each have exact $p=.210$ and interval
[−2,14] pp; they select a candidate, rather than establish transfer. All 400
responses were regraded before the decision at 2026-09-10 16:05:47 UTC.

### 7.2 Independent teacher-trace confirmation

The separate 1,000-problem MATH reserve was fixed before teacher fitting and
excludes all earlier development and test partitions. Its execution lock at
16:23:34 UTC fixes the selected coefficients, four conditions and inference
settings. The four models run serially, each with one active request and 1,024
new tokens. Every intervention reconstructs the exact frozen development
checkpoint, with all 338 saved tensors verified. All 4,000 responses were
completed and regraded before first score inspection at 21:29:54 UTC.

| Condition | Correct / 1,000 | Accuracy | Wilson 95% CI | Boxed answers |
|---|---:|---:|---:|---:|
| Target baseline | 467 | 46.7% | [43.6,49.8]% | 88.2% |
| Teacher-calibrated RLVR basis | 470 | 47.0% | [43.9,50.1]% | 88.4% |
| Teacher-trained random basis | 469 | 46.9% | [43.8,50.0]% | 88.2% |
| Teacher-trained mathematical basis | 456 | 45.6% | [42.5,48.7]% | 89.2% |

Against baseline, SVD gains 78 answers and loses 75: **+0.3 pp**, paired 95%
interval [−2.1,2.8] pp, exact McNemar $p=.872$. Against random it gains 79 and
loses 78: +0.1 pp, interval [−2.4,2.6] pp, $p=1$. Against mathematical
directions it gains 85 and loses 71: +1.4 pp, interval [−1.1,3.8] pp,
$p=.298$. None establishes a positive transfer effect.

The fourth prespecified contrast restricts evaluation to the 882 problems
whose baseline answer is boxed. SVD scores 456/882 versus 467/882 baseline:
64 gains and 75 regressions, −1.25 pp, interval [−3.85,1.36] pp, $p=.396$.
Thus this test does not establish improvement beyond recovering missing
baseline boxes. Overall mean output lengths are 570.4/571.3/565.6/565.1 tokens
and token-limit rates 11.3/10.6/11.2/10.4% for baseline/RLVR/random/mathematical.
The nearly equal boxed rates and lengths differ from the large formatting
change observed for the original calibration on GSM8K.

The four fresh contrasts join the original six, giving **ten primary tests**;
development comparisons do not enter that family. All four teacher-test
Holm-adjusted p-values equal one. The separately fixed 14-slot sensitivity
analysis, assigning $p=1$ to the four unexecuted general-base contrasts, gives
the same decisions. No positive comparison is significant in either family;
only the three adverse original GSM8K effects survive. Appendix K reports all
comparisons. The complete confirmation record contains 14,276 regraded
responses on 3,319 distinct problems. No further method or tuning sweep follows.

![Figure 6: Independent confirmation of teacher-trace scalar calibration on 1,000 new MATH problems. All four paired intervals include zero and all ten-test Holm-adjusted p-values equal one. The fourth contrast uses the prespecified baseline-boxed subset.](figures/fig12_teacher_confirmation.png)

---

## 8. Discussion

### 8.1 Functional compatibility beyond gate magnitude

Let $\mathcal L(c)=\mathbb E_p[\ell_p(c)]$, where $\ell_p$ is mean
completion-token loss for training example $p$. For the rank-one intervention
$y_{p,t,l}'=W_l^{\mathrm{tgt}}x_{p,t,l}+c_l\sigma_l u_l(v_l^T x_{p,t,l})$,
the chain rule gives

$$\frac{\partial\mathcal L}{\partial c_l}
=\sigma_l\,\mathbb E_p\!\left[\sum_t(v_l^T x_{p,t,l})
\left(u_l^T\frac{\partial\ell_p}{\partial y_{p,t,l}'}\right)\right].$$

The sum covers all sequence positions, including prompt positions whose
activations affect supervised completion predictions. The per-example derivative
already includes completion-loss normalization. Gate magnitude alone omits the target's downstream loss
sensitivity along $u_l$ and its covariance with the gate. Matching source gates
therefore need not improve target loss. This chain-rule identity motivates
learning a target-specific coefficient for each fixed source component; it is
not a claim of a new optimization method or a proof that calibration will improve
accuracy. Positive behavioral effects must survive a matched training control.

Appendix E defines a development-only projection of the target loss gradient
onto each frozen basis. Normalizing the basis operators in Frobenius norm
separates this local directional diagnostic from source singular-value scale.
The post-confirmation precision audit gives projected-gradient norms .0494367
for SVD, .00795940 for random and .00990345 for the mathematical basis at loss
scale 4096. The SVD/random ratio is 6.2111, versus 6.2114 at scale 1024.
The scaled vectors agree within 0.16% relative difference, whereas original
unscaled vectors differ by up to 33.2%. Appendix E preserves those original
estimates and the audit timing. The norm advantage is numerically stable under
this check; it does not identify reasoning features or match activation
statistics. The negative MATH result makes the distinction concrete:
favorable local loss geometry does not establish transferable answer accuracy.


### 8.2 Limits of the gate hypothesis

The same input direction can produce different coefficients after training
changes a model's representations. Yet prompt-average attenuation does not
identify which perturbations help the target, and matched source replay does
not beat shuffled replay. Token-aligned interventions and downstream sensitivity
measurements would be needed to investigate a more specific mechanism.
The local identity also applies algebraically to low-rank adapters and task
vectors [5]; their cross-model behavior is not tested here.

### 8.3 Limitations

- **Scale:** Experiments are on 1.5B-parameter models within the Qwen2.5 family; larger models and cross-family transfer (e.g., Llama → Qwen) remain unexplored
- **Effect-size uncertainty:** SVD-minus-baseline intervals are [−3.0,1.7] pp for human-solution calibration and [−2.1,2.8] pp for teacher-trace calibration on their separate MATH tests. Neither supports the large development gains, but these are not equivalence tests and do not establish zero true effect. The different interventions and test samples are not pooled
- **Single RLVR source:** We use one RLVR-trained model; results may vary with different training examples, seeds, or RLVR algorithms
- **Evaluation coverage:** MATH and GSM8K measure mathematical answer accuracy with a fixed 1,024-token budget. They do not establish broader reasoning transfer. Prompt disjointness does not exclude semantic duplication or pretraining contamination
- **Supervised target information:** Original scalar calibration uses 256 human solutions and 64 loss-development examples; the final candidate retains 176 training and 47 development teacher traces from the same input pools. Answer verification uses reference labels. Both methods require target fitting and must be compared against equally supervised alternatives
- **Control coverage:** Scalar controls match parameter count, source singular values and optimization settings, but not activation amplitudes or selected update norms. The mathematical-specialization control still imports RLVR singular values. All fits use one seed and two epochs; the comparison is at a common finite budget, not after independent optimization to convergence. Larger PEFT baselines and historical residual-steering permutation controls remain untested under the canonical evaluator
- **Numerical scope:** Exact checkpoint serialization and small merged-loss changes validate the saved intervention. They do not establish inference-engine equivalence or full-precision training equivalence. The scaled gradient audit checks a local diagnostic; the teacher-trace fits use scaling but change the supervision as well
- **Follow-up scope:** The fixed-input experiment changes the trainable budget, gate normalization and loss scaling together. Its matched direction conditions can compare imported features, but comparison with scalar fitting does not isolate output-direction mismatch. Reusing the first confirmation for subsequent development does not turn it into independent evidence for the new method
- **Fixed-transfer scope:** The new uncalibrated comparator fixes every coefficient at one. Its comparison with calibrated transfer does not show that all globally rescaled source updates fail
- **Gating hypothesis incompleteness:** Prompt-average source replay and shuffled replay are indistinguishable, and token-level source trajectories remain untested

---

## 9. Conclusion

For this source–target pair, low-rank structure and target loss alignment are
insufficient evidence of portable answer accuracy. The RLVR delta is strongly
rank-concentrated, including relative to a real instruction-post-training
comparator. Its singular basis captures more of the target development gradient
than random directions and supports a larger completion-loss reduction after
scalar calibration. Yet human-solution calibration gives 49.0% on its MATH
confirmation, versus 49.6% baseline and 49.7% trained random. Teacher-trace
calibration gives 47.0% on a separate 1,000-problem test, versus 46.7% baseline
and 46.9% random. No positive comparison survives the final ten-test correction.
The original GSM8K decline additionally shows that boxed-answer accuracy can
change alongside format compliance. These findings are compatible with source
usefulness without demonstrated target improvement.

The local gate/output identity provides a precise way to formulate interventions,
but prompt-average gate attenuation does not establish their failure mechanism:
matched replay and shuffled replay are indistinguishable. Demonstrating portable
reasoning requires behavioral comparisons on unexposed problems against matched
learned alternatives, across additional source checkpoints and targets. The
present study does not establish a general impossibility result or a successful
cross-model transfer method.

---

## References

[1] DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv preprint arXiv:2501.12948*, 2025.

[2] Cui, G., et al. Process reinforcement through implicit rewards. *arXiv preprint arXiv:2502.01456*, 2025.

[3] Wang, Y., et al. Reinforcement learning for reasoning in large language models with one training example. *NeurIPS*, 2025. arXiv:2504.20571.

[4] Shao, Z., et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. *arXiv preprint arXiv:2402.03300*, 2024.

[5] Ilharco, G., et al. Editing models with task arithmetic. *ICLR*, 2023.

[6] Yadav, P., et al. TIES-merging: Resolving interference when merging models. *NeurIPS*, 2023.

[7] Wortsman, M., et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. *ICML*, 2022.

[8] Zou, A., et al. Representation engineering: A top-down approach to AI transparency. *arXiv preprint arXiv:2310.01405*, 2023.

[9] Turner, A., et al. Activation addition: Steering language models without optimization. *arXiv preprint arXiv:2308.10248*, 2023.

[10] Li, K., et al. Inference-time intervention: Eliciting truthful answers from a language model. *NeurIPS*, 2023.

[11] Hu, E., et al. LoRA: Low-rank adaptation of large language models. *ICLR*, 2022.

[12] Hendrycks, D., et al. Measuring mathematical problem solving with the MATH dataset. *NeurIPS*, 2021.

---

[13] Ward, J., Riechers, P. M., and Shai, A. [Rank-1 Reasoning: Minimal Parameter Diffs Encode Interpretable Reasoning Signals](https://openreview.net/pdf/45705609cba6e532a99c2b416cdbecde6c11d3af.pdf). *Mechanistic Interpretability Workshop at NeurIPS*, 2025.

[14] Zbeeb, M., Hammoud, H. A. A. K., and Ghanem, B. [Reasoning Vectors: Transferring Chain-of-Thought Capabilities via Task Arithmetic](https://arxiv.org/abs/2509.01363), 2025.

[15] Balasubramanian, R., et al. [The Master Key Hypothesis: Unlocking Cross-Model Capability Transfer via Linear Subspace Alignment](https://arxiv.org/abs/2604.06377), 2026.

[16] Lingam, V., et al. [SVFT: Parameter-Efficient Fine-Tuning with Singular Vectors](https://arxiv.org/abs/2405.19597), 2024.

[17] Cobbe, K., et al. [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), 2021.

[18] Qwen Team. [Qwen2.5-Math](https://qwenlm.github.io/blog/qwen2.5-math/), September 2024.

[19] Zhang, L., Zhang, L., Shi, S., Chu, X., and Li, B. [LoRA-FA: Efficient and Effective Low Rank Representation Fine-tuning](https://arxiv.org/abs/2308.03303), 2023, revised 2026.

---

## Appendix A: Supplementary Algebra, Spectral and Gate Analysis

### A.1 Spectral heterogeneity

Across 198 named matrix entries (196 within 28 transformer blocks, plus the tied embedding/head aliases):
- Mean rank-1 fraction: $\bar{\rho} = 0.258$ (shape-matched i.i.d. Gaussian references have means of $\approx 0.001$–$0.007$, giving ratios of **39–173×** depending on matrix shape)
- Maximum: $\rho_{\max} = 0.871$ (attention V-projection in layer 27)
- Matrices with $\rho > 0.3$: 57/198 (29%)

The 198-entry historical mean counts both tied embedding/head aliases. Counting that shared weight once gives 197 unique matrices and a mean fraction of 25.72%; restricting to the 196 transformer projections gives 25.63%. The Gaussian reference covers the 196 transformer projections and uses 20-step power iteration; its leading-value estimates are lower approximations, so concentration ratios can be slightly high. These spectral statistics establish concentration relative to an isotropic Gaussian reference, not that the dominant component uniquely encodes reasoning or that such concentration is specific to RLVR. Section 5.2 adds a real post-training comparison; matched training experiments remain future work.

![Figure A.1: Spectral concentration by matrix type. Violin/box plots show rank-1 fraction distributions across 28 transformer blocks. Red diamonds mark the median of shape-matched i.i.d. Gaussian null references.](figures/fig2_spectral_concentration.png)

The rank-1 fraction distribution across 198 named matrix entries shows substantial heterogeneity. Attention V-projections have the highest mean concentration in this checkpoint (mean ρ ≈ 0.42), followed by K- and O-projections. MLP matrices have lower concentration but remain above the shape-matched i.i.d. Gaussian reference. Section 5.2 adds a real post-training control; matched training comparisons remain future work.

The top 5 parameter matrices by rank-1 fraction are all attention projections:
1. `model.layers.27.self_attn.v_proj.weight` — ρ = 0.871
2. `model.layers.17.self_attn.k_proj.weight` — ρ = 0.650
3. `model.layers.17.self_attn.o_proj.weight` — ρ = 0.606
4. `model.layers.17.self_attn.v_proj.weight` — ρ = 0.601
5. `model.layers.26.self_attn.v_proj.weight` — ρ = 0.594

These values cover 198 named matrix entries (196 transformer projections),
including the two aliases of the shared embedding/head weight.

![Figure A.2: Block-by-projection heatmap of rank-1 fraction. Attention V- and K-projections in later layers show the strongest spectral concentration.](figures/figA1_heatmap.png)

### A.2 Blockwise gate statistics

![Figure A.3: Source vs target gate magnitudes on log scale. Each point is one projection's mean $|v^T x|$ across calibration problems. The red line shows the mean attenuation factor (0.456); the shaded region highlights the systematic shortfall in target gate magnitudes.](figures/fig3_gate_scatter.png)

The same 56 paired projections show heterogeneous prompt-average attenuation
and sign agreement across the 28 blocks. These descriptive statistics do not
identify which block's perturbation improves target accuracy.

![Figure A.4: Gate attenuation ratio and sign agreement by transformer block. Red bars highlight low sign agreement; their causal effect has not been isolated.](figures/figA2_gate_by_block.png)

### A.3 Local update identity

![Figure A.5: Rank-1 weight update decomposed as input-conditional activation steering. The input detector $v$ gates the steering direction $u$ via the scalar $v^T x$.](figures/fig1_proposition_schematic.png)

## Appendix B: Historical Evaluation Artifacts

The historical results in Table H.1 use:
- Calibration: MATH500 problems 450–499
- Validation: problems 400–449
- Test: problems 0–399
- Greedy decoding with `max_new_tokens=1024` and batch size 1
- Symbolic answer equivalence through `math-verify`

Canonical item-level artifacts record predictions and per-item correctness for each condition, enabling exact McNemar tests. These historical artifacts are separate from the fresh MATH and GSM8K confirmation files. Earlier pilot exposure means the MATH500 results cannot serve as a new method's independent test.

## Appendix C: Pilot Experiments Excluded from Main Claims

The experiments in this appendix were conducted during method development with earlier evaluators or with calibration and evaluation overlap. They are documented for transparency but are not used as evidence in the main paper.

### C.1 Same-Model Rank-1 Reconstruction

On the first 100 MATH500 problems, using the earlier evaluator:

| Method | Accuracy | n |
|--------|----------|---|
| Source base (Qwen2.5-Math-1.5B) | 34% | 100 |
| + rank-1 weight reconstruction ($\alpha=1.0$) | 65% | 100 |
| Full RLVR model | 72% | 100 |

This corresponds to $\frac{65-34}{72-34}=81.6\%$ of the measured improvement on that subset. The result should be rerun with the canonical evaluator before being treated as confirmatory.

### C.2 Recalibrated Weight Transfer

On a 50-problem development subset:

| Method | Accuracy |
|--------|----------|
| Subset baseline | 46% |
| Per-layer gate scaling | 50% |
| Target-direction replacement | 42% |

Calibration and evaluation overlapped, so these values serve only as motivation for the clean gate-mediation experiment.

### C.3 Exploratory Alpha Sweeps

### Weight Transfer (n=100)
| $\alpha$ | 0.5 | 1.0 | 1.5 | 2.0 |
|----------|-----|-----|-----|-----|
| Accuracy | 44% | 47% | 49% | 50% |

### SVD Steering — Residual Stream (n=50, problems 0–49)
| $\alpha$ | 0.5 | 1.0 | 2.0 | 3.0 | 5.0 |
|----------|-----|-----|-----|-----|-----|
| Accuracy | 54% | 50% | 48% | 52% | 24% |

### Mean-Diff Steering — Residual Stream (n=50, problems 0–49)
| $\alpha$ | 0.02 | 0.05 | 0.1 | 0.2 |
|----------|------|------|-----|-----|
| Accuracy | 52% | 60% | 34% | 0% |

The steering sweeps use problems 0–49 for both method development and evaluation and are not evidence for the final method.

![Figure C.1: Exploratory alpha and top-K sweeps (n=50, same data for tuning and evaluation). These curves motivated later validation ranges but are not evidence for the method.](figures/figA3_val_curves.png)

## Appendix D: Pilot Hook-Placement Comparison

An early pilot experiment suggested that hook placement materially affects results:

| Hook placement | Best accuracy | Best Δ (pp) |
|---------------|--------------|-------------|
| `o_proj`/`down_proj` output | 48% | +2 |
| Residual stream (after full transformer block) | 54% | +8 |

Because this comparison used the exploratory protocol, it motivates a future matched-location ablation but does not establish that residual-stream injection is generally superior.

## Appendix E: Development Gradient Diagnostic

At zero coefficients, the SVD and random adapters represent the same unmodified
target. For a nonzero rank-one operator, define

$$a_l=\sigma_l\|u_l\|_2\|v_l\|_2,\qquad
B_l=\frac{u_lv_l^T}{\|u_l\|_2\|v_l\|_2},\qquad \|B_l\|_F=1.$$

Let $G_l=\partial\mathcal L/\partial W_l$ be the target's development-loss
gradient. In exact arithmetic, the scalar derivative satisfies

$$g_l=\frac{\partial\mathcal L}{\partial c_l}
=a_l\langle G_l,B_l\rangle_F.$$

The 196 operators occupy disjoint parameter matrices and are therefore
orthogonal in the full parameter space. The gradient projection into their
span has norm

$$\|P_B G\|_F=\left[\sum_l(g_l/a_l)^2\right]^{1/2}.$$

This is accessible from scalar gradients without allocating dense weight
gradients. For the selected coefficients $c^*$, the intended update norm is
$[\sum_l(a_lc_l^*)^2]^{1/2}$ and its cosine with the projected initial descent
direction is

$$\frac{-\sum_l g_l c_l^*}
{\left[\sum_l(g_l/a_l)^2\right]^{1/2}
 \left[\sum_l(a_lc_l^*)^2\right]^{1/2}}.$$

We compute these descriptive quantities on the 64 development examples at the
zero-update target. The diagnostic code and quantities were recorded before
fresh outcome inspection. A small dense-gradient unit check verifies the
normalization; full-model values retain FP16 numerical limitations. No
coefficient is refitted or selected using these measurements. Greater local
gradient projection does not guarantee a finite-step loss reduction, increased
answer accuracy, or transfer specific to RLVR rather than another learned basis.

After the original MATH confirmation, a separate numerical audit was locked at
2026-09-10 12:10:08 UTC. It repeats the same zero-update, 64-example diagnostic
for all three bases using fixed loss scales 1024 and 4096, then unscales the FP32
coefficient gradients. This addresses possible underflow before FP32 accumulation
in the original unscaled FP16 backward pass. It fits no parameters and reads no
test outcomes. A small analytic test verifies that scaling recovers a derivative
that otherwise rounds to zero. The full-model audit compares both scaled vectors
and the preserved original estimate; it is a post-confirmation sensitivity check.

The audit completed at 2026-09-10 16:24:57 UTC. All six measurements reproduce
baseline NLL .687942706 exactly and have no zero scalar gradients:

| Basis | Original unscaled norm | Norm, scale 1024 | Norm, scale 4096 | Relative vector change, unscaled vs 4096 | Relative vector change, 1024 vs 4096 |
|---|---:|---:|---:|---:|---:|
| RLVR | .0486601 | .0494393 | .0494367 | 9.958% | .0614% |
| Random | .00797463 | .00795947 | .00795940 | 7.373% | .0561% |
| Mathematical | .0100325 | .00990434 | .00990345 | 33.174% | .1592% |

The original SVD/random norm ratio was 6.10; the scaled ratios are 6.2114 and
6.2111. Similar aggregate norms do not imply agreement of individual components.
The original intended update norms (2.33054 SVD, 2.16891 random) and unscaled
descent cosines (.35288, .34186) remain archived in the publication tables; the
cosines are not substituted for results from a full-precision training run.

## Appendix F: Reproduction and Provenance

### F.1 Development generation and inference-engine check

All coefficients were selected using development loss before the following
generation comparison. The 50 previously exposed MATH500 validation problems
serve only to decide whether the frozen candidate merits fresh testing.

| Method | Transformers accuracy | Serial vLLM accuracy |
|---|---:|---:|
| Target baseline | 20/50 (40%) | 20/50 (40%) |
| Calibrated RLVR basis | 23/50 (46%) | 23/50 (46%) |
| Calibrated random basis | 21/50 (42%) | 21/50 (42%) |
| Fixed RLVR basis ($c_l=1$) | 20/50 (40%) | 22/50 (44%) |

The SVD candidate passes the development criterion in both engines, but these
small-sample differences are not significant. SVD versus baseline has five gains
and two regressions ($p=0.453$, paired 95% interval [−4,16] pp). Although the
baseline engines agree on all correctness flags, seven extracted answers differ;
the SVD engines differ on two correctness flags. This checks implementation
consistency on development data without establishing numerical equivalence.

### F.2 Frozen artifacts and execution

The frozen experiment records exact Hugging Face revisions:

| Artifact | Repository | Revision |
|---|---|---|
| Source base | `Qwen/Qwen2.5-Math-1.5B` | `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2` |
| Source RLVR | `ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1` | `776538c8f719ab2f40085ad6839a02e861eee796` |
| Target | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| General base for spectral control | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` |
| MATH corpus | `EleutherAI/hendrycks_math` | `21a5633873b6a120296cce3e2df9d5550074f4a3` |
| GSM8K | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` |
| Source training data | `ypwang61/One-Shot-RLVR-Datasets` | `5d37ffc0b9f44f454da37fe7d76c82c82e4a979f` |

`research_protocol.md` records the initial design and pre-confirmation engine
amendment; `gsm8k_replication_protocol.md` records the second benchmark. Their
prospective execution locks, model/code/data hashes, software versions, fit
histories, compact source factors and numerical audits are stored in
`outputs/transfer_calibration/`. Dataset manifests in
`data/transfer_calibration/` enumerate the selected problems and exclusions.

The source factor file is 4,734,851 bytes. It contains the fixed factors used by
all new SVD conditions and is sufficient for these experiments without the older
dense rank-one cache. A checkpoint audit compares all 196 extracted components
against the actual source RLVR-minus-base tensors; the maximum relative
left/right singular-pair residuals are 4.75e−4 and 1.05e−4, with maximum relative
leading-singular-value error 3.18e−6. The small residuals reflect refactorization
of the historical FP16 dense cache, rather than exact SVD factors at unlimited
precision.

The current workflow uses `.venv/bin/python3` on one A10G GPU. Fitting uses
PyTorch 2.13.0 and Transformers 5.16.1; confirmation uses vLLM 0.27.1 and
math-verify 0.9.0. Python 3.10 requires the saved FlashInfer annotation
compatibility patch. Every model handles a single active request; four models
share the GPU for MATH and three for GSM8K. Each reserves a 256 MiB KV cache
within a 3,072-token context. Model inputs are capped at 2,048 tokens and new
generation at 1,024; none of the selected test inputs is truncated.

Raw JSONL outputs preserve problem identities, reference and extracted answers,
complete responses, generated-token counts and termination information.
`audit_transfer_confirmation.py` verifies all four complete MATH runs and
regrades their 4,000 responses. `gsm8k_replication.py` similarly verifies and
regrades all 3,957 GSM8K responses before producing the joint four-contrast
analysis in `summary_two_benchmark.json`. Partial runs are rejected. The
development numerical audit compares the adapter and merged-weight paths and
checks every saved checkpoint tensor against the reconstructed intervention.
The learned-control extension regrades another 2,319 responses, completing
5,000 MATH and 5,276 GSM8K responses on 2,319 unique test problems. Its six-test
summary and both numerical audits pass. `publication_tables.md` records all
paired contrasts, effect intervals, formatting rates and scaled gradient checks.

### F.3 Learned-control timing, extraction and inference

Before inspecting any fresh MATH or GSM8K outcomes, an internal decision lock
at 2026-09-10 08:47:46 UTC adds a mathematical-specialization control. Its
directions come from the leading singular components of Qwen2.5-Math-1.5B minus
Qwen2.5-1.5B. Each normalized direction pair uses the corresponding original
RLVR singular value. Thus this comparison changes the learned directions while
retaining the RLVR-derived magnitudes, target parameter count, fitting data and
optimization budget. It is not a control without any RLVR information.

CPU FP32 block power iteration (block size 2, 16–256 iterations) converges under
the predeclared criteria for 194 of 196 projections. The maximum relative
singular-pair residual is 0.002964, so these are explicitly approximate leading
directions. Extraction takes 407 seconds and uses no target labels or generated
test outcomes. The control fits the same 196 coefficients for two epochs and
selects epoch 0, 1 or 2 by development NLL. It is evaluated regardless of its
development accuracy, with no new accuracy-based selection rule.

Both existing test samples are retained. The original expanded family comprises
six two-sided exact McNemar contrasts: calibrated SVD versus baseline, trained
random and learned mathematical directions on each benchmark. Holm correction
over all six governs that original study; Appendix K gives the final ten-test
analysis including teacher-trace confirmation. Improvement over baseline and random is
distinguished from superiority over the learned control; the latter requires
its own positive, significant paired effect. The original two- and four-test
summaries remain unchanged. Original fresh outcomes remained hidden until this
control's selected coefficients and execution configuration were fixed.

The learned control selects epoch 2 at development NLL .676941, from the
same zero-update .687943. Its coefficient and execution lock is dated
2026-09-10 09:19:56 UTC, before the first inspection of the original MATH
outcomes. Its evaluation completed on both full benchmarks irrespective of
those outcomes.
Its adapter/merged development NLLs are .676941469/.676962160; all 338 saved
tensors match the intended intervention exactly and the tied head is preserved.

## Appendix G: Historical SVD-Derived Activation Steering

### G.1 Method

Our analysis suggests a natural approach: extract the steering component $u_l$ from the RLVR weight delta and apply it directly as an activation steering vector, bypassing the gating mechanism $v^T x$.

For each transformer block $l$, we:
1. Compute $\Delta W_{l,m}$ for projection $m \in \{\text{o\_proj}, \text{down\_proj}\}$
2. Extract the dominant left singular vector $u_{l,m}$ and singular value $\sigma_{l,m}$ from each
3. Resolve sign ambiguity by orienting each $u_{l,m}$ individually using $\operatorname{sign}(\mathbb{E}[v_{l,m}^T x_{\text{src}}])$ on source base model calibration inputs ("source-gate orientation"; requires one calibration pass on the source base model)
4. Combine into a per-block steering vector: $s_l = \frac{\sum_m \sigma_{l,m} u_{l,m}}{\|\sum_m \sigma_{l,m} u_{l,m}\|}$
5. At inference, apply to the residual stream after transformer block $l$:

$$h_l' = h_l + \alpha \cdot w_l \cdot s_l$$

where $w_l = \sigma_l / \sigma_{\max}$ is the normalized importance weight, and $\sigma_l = \sum_m \sigma_{l,m}$.

**Sign ambiguity note.** Each $u_{l,m}$ must be individually oriented *before* summation, since $(u, v)$ and $(-u, -v)$ represent identical weight deltas — discarding $v$ leaves $u$'s sign undetermined. We use:
$$\tilde{u}_{l,m} = \operatorname{sign}\!\left(\mathbb{E}[v_{l,m}^T x]\right) \cdot u_{l,m}$$
where $x$ is the input to projection $m$ on source-model calibration examples ("source-gate orientation"). Steps 1–2 require only the weight delta; step 3 requires one calibration pass on the source base model only (not the RLVR model). We compare this to a weight-only rule (no calibration) and to mean-difference orientation in ablation experiments.

### G.2 Variants

**Sigma-weighted (full).** Apply to all $L$ blocks with importance weighting $w_l$.

**Top-K sparse.** Apply only to the $K$ blocks with largest $\sigma_l$, reducing interference from low-importance blocks. $K$ is selected on the validation split.

### G.3 Comparison with Mean-Difference Steering

Standard mean-difference steering computes:
$$s_l^{\text{diff}} = \mathbb{E}_{x \sim \mathcal{D}}[h_l^{\text{rlvr}}(x)] - \mathbb{E}_{x \sim \mathcal{D}}[h_l^{\text{src}}(x)]$$

This requires running inference on *both* the source base and RLVR models on calibration data. Our SVD approach requires the weight delta $\Delta W_l = W^{\text{rlvr}}_l - W^{\text{src}}_l$ plus a single calibration pass for sign orientation (vs. two full forward passes for mean-diff). Both methods need calibration data; SVD requires less computation from it.

---


## Appendix H: Historical MATH500 Results

**Historical data splits.** The original evaluation uses three internally disjoint partitions of MATH500:
- **Calibration** (problems 450–499, n=50): orient SVD vector signs and compute mean-difference vectors
- **Validation** (problems 400–449, n=50): select steering strength $\alpha$ and layer count $K$
- **Test** (problems 0–399, n=400): historical evaluation partition used in Appendices H–I

These partitions are disjoint within the canonical runs, but earlier pilot sweeps used problems 0–49, which lie inside the later test partition. The n=400 evaluation reduces the original selection problem; it does not remove historical exposure. New method development treats all of MATH500 as development data and reserves a separate MATH test subset for any fresh confirmation.

![Figure H.1: Historical MATH500 partitions. The partitions are internally disjoint, but earlier pilots used problems 0–49. All 500 problems are development data for the new study.](figures/figA4_protocol.png)

### H.1 Historical Disjoint Evaluation

**Table H.1.** Historical results on the evaluation partition (n=400, problems 0–399). Hyperparameters in these runs were selected on a separate validation partition (n=50, problems 400–449), but earlier pilots had exposed part of the evaluation partition. The baseline is unmodified Qwen2.5-1.5B-Instruct.

| Method | Accuracy | Δ vs baseline | Paired Δ 95% CI | McNemar *p* |
|--------|----------|---------------|-----------------|-------------|
| Baseline | 46.25% | — | — | — |
| Weight transfer (`o_proj` + `down_proj`) | 47.75% | +1.50 pp | [−2.50, 5.50] | 0.539 |
| SVD full ($\alpha=1.5$) | 47.50% | +1.25 pp | [−3.50, 5.75] | 0.672 |
| SVD top-5 ($\alpha=1.5$, $K=5$) | 48.50% | +2.25 pp | [−1.50, 6.00] | 0.298 |
| Mean-difference ($\alpha=0.01$) | **49.75%** | **+3.50 pp** | [−0.75, 7.75] | 0.125 |

None of the observed improvements reaches conventional significance, and every paired bootstrap interval includes zero. Saved item-level predictions reproduce these statistics.

![Figure H.2: Historical steering results (Table H.1), with paired 95% bootstrap intervals and unadjusted exact McNemar p-values. All intervals include zero.](figures/fig4_primary_forest.png)

### H.2 Interpretation

**Directional, not confirmatory, evidence.** Both SVD configurations move accuracy in a positive direction, but the data are compatible with no effect. We therefore do not claim that SVD steering reliably improves the target model.

**Mean-difference is the stronger baseline in this experiment.** It has the largest observed effect (+3.50 pp), although that result is also non-significant. This suggests that a calibration-derived residual direction may retain information not captured by the leading singular directions, but replication is required.

**Top-K selection remains unresolved.** Top-5 and top-20 tied on the 50-example validation split. Python's deterministic first-maximum tie-break selected $K=5$. The test result does not establish that singular values are a generally useful causal importance ranking.

**Small-sample selection bias.** During method development, tuning and evaluation on the same 50 examples produced apparent gains of +8 to +14 pp (Appendix C.3). Under the disjoint protocol, those estimates fall to +1.25 to +3.50 pp. We retain the earlier sweeps in Appendix C as a cautionary record, not as evidence for the method.

### H.3 Practical Comparison

| Property | Mean-diff | SVD-derived |
|----------|-----------|-------------|
| Requires source model inference for vectors | Source base + RLVR | Source base only |
| Requires calibration data | Yes | Yes (sign orientation) |
| Construction | Difference of empirical residual means | SVD of checkpoint weight deltas |
| Structural provenance | Activation-derived direction | Traceable to specific matrices and singular components |
| Layer weighting | Uniform | Singular-value weighting |
| Historical evaluation accuracy | **49.75%** | **48.50%** |
| Evidence of improvement | Non-significant | Non-significant |

The SVD construction is structurally easier to trace back to particular matrices and singular components, but this does not by itself make the directions semantically interpretable. Alpha robustness is left unranked because a canonical comparison has not yet been run.

---


## Appendix I: Historical Gate Mediation

To test whether coarse gate summaries contribute to transfer behavior, we keep steering directions, singular values, and projection locations fixed while varying the gate construction across seven conditions. Expected amplitude is approximately matched using calibration-set mean $|\sigma \cdot g|$. The shuffled condition uses the same source-base prompt-average values as `src_replay`, permuted across problems, making `src_replay` versus `shuffled` the cleanest contrast in this experiment. Both conditions query the unmodified Math base on each test prompt without using its answer label; they do not query the RLVR teacher or replay its generation trajectory. The artifact label "oracle" refers only to this transductive test-prompt access.

**Historical gate mediation (n=400).** The natural condition's $\alpha$ was selected on VAL and then held fixed across gate conditions after calibration-based amplitude scaling.

| Condition | Gate used | Accuracy | Δ vs baseline |
|-----------|-----------|----------|---------------|
| Baseline | — | 46.25% | — |
| Natural | $v^T x_{\text{tgt}}$ (rank-1 projection-equivalent gate) | 49.25% | +3.00 pp |
| Magnitude-corrected | $(v^T x_{\text{tgt}}) \cdot c_l$ | 48.50% | +2.25 pp |
| Global-constant src mean | $\mathbb{E}[v^T x_{\text{src}}]$ | 48.50% | +2.25 pp |
| Matched source-base prompt mean | source prompt-average gate for problem $i$ | 47.00% | +0.75 pp |
| Shuffled source-base prompt mean | source prompt-average gate for problem $\text{perm}(i)$ | 47.25% | +1.00 pp |
| Global-constant src RMS | $\text{rms}(v^T x_{\text{src}})$ | 46.50% | +0.25 pp |
| Negated | $-(v^T x_{\text{tgt}})$ | 45.75% | −0.50 pp |
| Mean-difference reference ($\alpha=0.05$) | Residual-stream vector | 50.50% | +4.25 pp |

**Interpretation.** The key contrast is `src_replay` (47.00%) versus `shuffled` (47.25%). A direct paired exact McNemar test gives $p=1.0$, providing no evidence that matching source prompt-average gates to the corresponding problem helps relative to permuting those same values. This contrast uses one scalar per active projection per problem, held constant during generation; it does not replay token-level source trajectories. The differences among the remaining conditions are also non-significant relative to baseline. The mean-difference reference uses $\alpha=0.05$ rather than the main table's validation-selected $\alpha=0.01$ and is included only for context, not cross-table comparison. Causal claims are limited to the coarse gate summaries and 15-block rank-1 intervention tested here.

We also ran random-direction, random-sign, wrong-layer, and random-layer controls under an earlier 512-token generation protocol. Because that protocol produced a materially different baseline from the canonical 1024-token evaluation, those controls are excluded from the paper's evidentiary tables and must be rerun before supporting structural or layer-ranking claims.

![Figure I.1: Historical gate mediation, with paired 95% bootstrap intervals and unadjusted exact McNemar p-values recomputed from saved correctness outcomes. The red pair compares matched with shuffled source-base prompt means.](figures/fig5_mediation_forest.png)

---


## Appendix J: Bounded Development Follow-ups

### J.1 Fixed input directions with learned target outputs

After the negative MATH confirmation, we fix a new development experiment:
$y_l'=W_l^{\mathrm{tgt}}x_l+\sigma_l B_l(v_l^Tx_l/r_l)$, where $v_l$ is
frozen and $B_l$ is a zero-initialized trainable output vector. For each direction,
$r_l$ is the square root of the equal-problem mean of per-token squared gates
on the 256 unchanged-target training prompts, plus $10^{-8}$ inside the root.
This normalizes initial gate RMS. It does not match weight norms or guarantee
matched activations after adaptation. The three input bases are RLVR, isotropic
random and mathematical specialization; all retain the same RLVR singular values.
Before normalization, the median per-projection RLVR/random RMS ratio is 2.48,
while the mathematical/random ratio is 1.26. Thus the activation-amplitude
mismatch in nominally weight-norm-matched controls is measurable, not merely
a hypothetical limitation. These measurements use training prompts only.

This frozen-input-factor parameterization is related to LoRA-FA [19]. It trains
645,120 entries and imports 508,928 fixed input entries. The same human fitting
and loss-development sets are used, with Adam .001, two epochs, batch one,
accumulation four, gradient clip one, fixed loss scale 4096, and per-output norm
bound four. Choose the epoch by development NLL. Relative to scalar calibration,
several design choices change; only the three matched new conditions isolate
input-direction choice.

Using the per-example loss convention of Section 8.1, the trainable output has
gradient

$$\nabla_{B_l}\mathcal L=\frac{\sigma_l}{r_l}\,
\mathbb E_p\!\left[\sum_t(v_l^Tx_{p,t,l})
\frac{\partial\ell_p}{\partial y_{p,t,l}'}\right].$$

Scalar fitting constrains this target-dependent output response to the imported
$u_l$ direction. Freeing $B_l$ removes that constraint while preserving the fixed
input feature. This is a parameterization distinction, not a proof of improved
accuracy. Replacing $v_l$ by $-v_l$ leaves the available update family unchanged
through $B_l\mapsto-B_l$.

The first 100 original confirmation problems are now explicitly exposed
development data. The fixed advance rule requires at least five additional
correct answers over baseline and three over random. All three conditions
are completed; the learned-input control is always reported. Another 1,000
disjoint MATH problems are reserved before fitting and will remain unevaluated
unless the rule passes. The protocol forbids a subsequent tuning sweep based
on these development outcomes.

All three fits select epoch 2: development NLL is .613013 (RLVR input), .620357
(random input), and .618100 (mathematical input), from the identical .687943
baseline. Each fit takes approximately six minutes while sharing the GPU with
the original replication. The three selected weight files were jointly locked
at 2026-09-10 10:19:55 UTC before development generation. These roughly 10%
loss reductions across all conditions illustrate why an equally trained control
is necessary before attributing improvement to imported RLVR directions.

Development generation fails the fixed advance rule: baseline solves 46/100,
versus 22/100 with RLVR inputs, 21/100 with random inputs and 22/100 with
mathematical inputs. All 400 responses were regraded before the decision at
11:11:58 UTC. The separate reserve remains unused and this candidate is closed.
The RLVR condition produces more boxed answers (96% versus 86%) and shorter
responses (mean 183 versus 568 tokens), yet loses accuracy. Random and
mathematical controls show the same broad pattern (94%/93% boxed, mean 241/245
tokens). Thus missing answer formatting does not explain this failure. These
are development descriptions, not fresh confirmatory comparisons.

Every merged condition preserves all 338 saved tensors exactly; adapter-to-merged
development NLL changes by at most 0.000081. This checks serialization and
teacher-forced numerical agreement, not equivalence of autoregressive trajectories
across inference engines. A separate unmerged Transformers diagnostic reproduces
all three selected regressions: baseline answers all three correctly and the
adapted model answers all three incorrectly, again with much shorter responses.
These particular regressions therefore do not depend solely on vLLM or merging.
This selected diagnostic is not representative inference and does not reopen
the failed advance decision.

![Figure J.1: All fixed-input fits reduce human-solution development NLL, but their development answer accuracies fall sharply. The 100 problems were already exposed; no fresh reserve evaluation is performed for this failed candidate.](figures/fig11_detector_development.png)

### J.2 A separate target: general-base weights

Before inspecting the preceding development outcomes or the original GSM8K
scores, we fix a second target comparison. Apply the original coefficient-one
RLVR rank-one components to Qwen2.5-1.5B general-base weights, with unchanged
baseline, fixed random and fixed mathematical-direction controls. There is
no target training or scale sweep. All conditions use the common Instruct
configuration, tokenizer and generation settings; native prompt token IDs are
identical on all 1,050 selected inputs. The configuration overlay is explicit,
so this does not claim evaluation under all released base-model defaults.

An internal lock dated 2026-09-10 11:06:16 UTC fixes 50 exposed development
problems and a separate 1,000-problem MATH reserve, disjoint from both earlier
reserves. Advance requires five additional correct answers over baseline,
three over random, and two within the subset where the baseline already
produces a boxed answer. This guards against a development improvement confined
to answer formatting. All four conditions are completed, and the learned
mathematical comparator is always reported.

If advanced, the four fresh primary comparisons are SVD versus baseline,
random and mathematical directions, plus SVD versus baseline within the
predefined baseline-boxed subset. Final joint inference adds every executed
fresh comparison from these follow-ups to the original six-test family and
applies Holm correction. The original analyses remain intact. A new target
comparison on a separate sample alone does not identify a paired target-by-update
interaction or establish a general rule about instruction post-training.

All four conditions finish and 200 responses are regraded. The development
decision at 2026-09-10 13:03:08 UTC is negative: 0/50 baseline, 1/50 RLVR,
0/50 random and 1/50 mathematical. Only six baseline responses are boxed;
RLVR gains one correct answer within that subset, below the fixed threshold.
Boxed counts are 6/8/6/8 and token-limit counts are 42/43/43/40 in the same
condition order. The reserve remains unused. Identical prompt token IDs do
not imply that a pretrained base can follow the shared chat interface; the
near-zero baseline and high truncation rates limit the value of this pilot
as a reasoning-transfer comparison. No prompt or scale sweep follows it.

### J.3 Final candidate: calibration on verified teacher solutions

After the fixed-input failure, we specify one final candidate in
`teacher_trace_protocol.md`: fit the original 196 scalar coefficients using
answer-verified solutions generated by the full RLVR source model. Generate
exactly one greedy attempt for each of the original 256 training and 64
loss-development problems, retaining correct boxed answers that finish before
the 1024-token limit. Require at least 128 training and 32 development traces;
otherwise stop without fitting. Verification concerns final answers, not every
reasoning step. Retain all attempted traces for audit.

The code/data/model lock is dated 2026-09-10 12:01:05 UTC. Native teacher/student
prompt token IDs agree on all 320 inputs. An input-only audit finds no exact or
normalized overlap among all seven original and reserved problem partitions;
the development reuse described here is intentional and recorded separately.

RLVR, random and mathematical bases receive identical retained traces and
two-epoch fitting, with epoch selection by teacher-trace development NLL.
Training uses Adam .05, accumulation four, coefficient bounds $[-4,4]$, fixed
loss scaling 4096 and a 2048-token cap that must not truncate retained traces.
This is supervised distillation, not training-free transfer. Comparing it with
the original human-solution fit does not isolate data alone because retained
sample counts, sequence budget and loss scaling also differ.

The fixed teacher budget yielded 178 eligible training and 47 development
traces. Rounding the training count down to a multiple of four retained 176
training traces, with 91,307 completion tokens per epoch and zero truncations.
All three fits selected epoch two from the same initial NLL of .274019.
Selected NLL was .260568 for RLVR, .272684 for random and .270742 for the
mathematical basis. These reductions measure teacher-forced prediction;
development generation and the advance rule determine whether any candidate
receives a fresh behavioral test.

All three selected fits must be locked before evaluation on the same 100
exposed development problems. Advance requires five additional correct answers
over baseline, three over random and two within the baseline-boxed subset.
Only if this rule passes will a further disjoint 1,000-problem MATH reserve be
evaluated. The four fresh contrasts follow Appendix J.2. Final joint Holm
correction therefore includes six original contrasts plus four for each of
the two remaining candidates that advances. Original GSM8K scores were kept
uninspected until this final development decision was fixed. No further method
or tuning sweep will follow this candidate.

The completed development decision passes at 2026-09-10 16:05:47 UTC. Correct
counts are 46 baseline, 52 RLVR, 46 random and 51 mathematical out of 100;
within the 86 baseline-boxed problems they are 46, 50, 45 and 49. RLVR versus
baseline and random each has 11 gains and five regressions ($p=.210$); versus
the mathematical basis it has seven gains and six regressions ($p=1$).
Boxed-answer counts are 86/88/88/87, token-limit counts 14/11/12/13 and mean
lengths 567.7/562.2/568.3/558.7 tokens in the same order. All three merge audits
check 338 saved tensors, with maximum absolute NLL change .000023925.
The development differences are not confirmatory. The independent four-arm
test uses all coefficients and settings unchanged; Section 7.2 reports its
completed negative confirmation.
Original GSM8K scores were first opened at 16:07:14 UTC, after this decision.

The fresh execution lock is dated 2026-09-10 16:23:34 UTC, before any reserve
inference. It fixes 1,000 problems, all four conditions and the four primary
contrasts. The longest prompt is 1,364 tokens, below the fixed 2,048-token
input cap. All conditions retain the original single-request, 1,024-new-token
settings; no coefficients or decoding strengths are reselected.

The conditional confirmation and joint-analysis implementation was locked at
2026-09-10 12:58:12 UTC, before inspecting the general-base development decision
or original GSM8K scores. It additionally specifies the 14-slot sensitivity
correction described in Section 7, preserving the earlier planned analyses.

---

## Appendix K: Complete Joint Inference

The final primary family contains six original-study and four teacher-trace
confirmation contrasts. The 14-slot column is the separately fixed sensitivity
analysis padding four unexecuted general-base tests with $p=1$. All tests are
paired, exact, two-sided McNemar tests. Bootstrap intervals are pointwise;
development comparisons are excluded. "Original" denotes human-solution
calibration; "Teacher" denotes teacher-trace calibration on a separate MATH
test. Neither method has a statistically established positive transfer effect.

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

The three significant original GSM8K effects are adverse changes in the
boxed-answer endpoint and have the formatting limitation described in Section
6.3. Nonsignificant MATH effects are not evidence of equivalence. Different
p-values across methods or benchmarks do not by themselves establish effect
heterogeneity. Machine-readable results and their source hashes are retained
in `outputs/completed_research_summary.json`; all committed comparisons are
complete, and the two failed development candidates leave their reserves unused.

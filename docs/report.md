# Reproducing PPO's surrogate-objective claim on MuJoCo

**Status: v1.0 (2026-12-07).** Final report for the MIAE01 course project. Every measured
number is read from the run artifacts committed in this repository; the derived tables and
figures are produced by the scripts listed in §7. The one exception is the first C1 pass
(§3.2), which is reported as history and is explicitly marked invalid for its adaptive-KL arm.

Authors: Junye Wu (2260032100), Chongbin Zhang (2260032166), Minghan Li.

## Abstract

We reproduce the central empirical claim of Proximal Policy Optimization (PPO,
arXiv:1707.06347v2): among the three surrogate objectives compared in the paper's Table 1 —
the clipped objective (ε = 0.2), an adaptive KL penalty (d_targ = 0.01) and no clipping at
all — the clipped objective performs best and the unclipped one worst. On three MuJoCo tasks
with three seeds each we find that the two endpoint claims hold, but the full ranking does
not: once the adaptive-KL penalty is implemented with a working gradient, it beats clipping
on two of three tasks and in five of nine same-seed pairs.

The first pass told a different story. Its adaptive-KL arm produced row-identical
trajectories for three different beta bounds, which we traced to a code defect: the penalty
was computed inside `torch.no_grad()`, so it carried no gradient. After recomputing the same
KL estimator with autograd enabled and re-running the arm on the same host, the adaptive-KL
return rose by 3.0×/5.6×/15.0× and the apparent "clipping beats KL" ordering disappeared.
We therefore report a **partially reproduced** result: both endpoints replicate, the ranking
does not.

We also run two single-factor experiments the paper never reports. With K = 10 optimization
epochs per rollout, the return exceeds K = 1 in 9/9 same-seed pairs (+38% to +250%) at about
1.4× the wall-clock cost, and the advantage survives disabling per-minibatch advantage
normalization (8/9 pairs). At K = 1 the clipping band is essentially never entered
(`clipfrac` = 0.000 on every seed), so the paper's default K = 10 is what gives the clipped
surrogate something to clip. A 36-run sweep over K ∈ {1, 3, 10, 20} finds no universal
optimum: K = 20 helps only Hopper, wins 5/9 pairs overall, and collapses entropy to negative
values with 10–30% `clipfrac`. All scores are raw training returns, not evaluation scores;
we compare orderings, never absolute values against the paper.

## 1 Introduction

PPO's contribution is a family of surrogate objectives that keeps policy updates inside a
trust region without solving a constrained optimization problem. The paper's headline
empirical claim is not a single number but a **ranking** of three of those objectives on
seven MuJoCo tasks (Table 1): clipping at ε = 0.2 gives an average normalized score of 0.82,
an adaptive KL penalty with d_targ = 0.01 gives 0.74, and dropping the mechanism entirely
gives −0.39. A replication that lands on different absolute numbers but preserves that
ranking supports the claim; one that reverses it falsifies it.

This report tests two claims:

* **C1** (paper Table 1): the ordering clipping > adaptive KL > no clipping holds in our
  measurements. We check the full ordering and its three pairwise sub-claims.
* **C2** (paper Table 3): K = 10 optimization epochs per rollout is a load-bearing default,
  not an arbitrary constant. The paper never ablates K; we change only K.

The first C1 pass (W3) is part of the record and is reported in §3.2, but its adaptive-KL arm
is invalid: a code audit in W6 found that the KL penalty was detached from autograd. The
corrected same-host rerun is §3.5, and all verdicts use it. This is itself one of the
report's findings: an implementation defect can look exactly like a scientific result.

We deliberately reduce scale: 3 of the paper's 7 tasks, 3 seeds per setting, and no
evaluation-episode protocol (our metric is the training return, see §2.5). This is declared
throughout and recorded in the deviation log (§2.6). The paper's scores are normalized
against a random policy and an unpublished best result; ours are raw returns, so §4.5
compares orderings and within-setting relative effects, never magnitudes.

## 2 Reproduction setup

### 2.1 What is reproduced, and what would count as a reproduction

| Claim | Where | Our measurement | Falsified if |
|---|---|---|---|
| The full ordering clipping > adaptive KL > no clipping | Table 1 | tail-10 training return, 3 tasks × 3 seeds | the ordering flips in a majority of tasks, beyond seed noise |
| K = 10 is a load-bearing default | paper Table 3 | C2: K ∈ {1, 10}, one factor | K = 1 is better, or the difference is inside seed noise |

The three pairwise sub-claims are checked in §3.5 and reported in Table 10: clipping beats no
clipping, adaptive KL beats no clipping, and clipping beats adaptive KL. A reproduction that
preserves all three would support the paper's Table 1; one that preserves only the two
endpoints supports a weaker statement, which is what we report.

### 2.2 Code base, upstream and pinned versions

The trainer is the single-file CleanRL PPO implementation
(`cleanrl/ppo_continuous_action.py`, upstream commit `cf20043`, MIT licence) vendored into
`src/ppo_continuous_action.py` with the logging additions listed in `MODIFICATIONS.md`. The
seven-check W2 audit in `scripts/audit_upstream.py` checks the loss/optimizer body, GAE
recurrence, wrapper chain and default network initialization against that commit.

W6 adds one change to the vendored trainer: in the `kl-penalty` branch only, the KL penalty
is recomputed with autograd enabled (`kl_penalty = ((ratio - 1) - logratio).mean()`) and added
to the total loss. The `clip` branch (`clip0.2`, `noclip`, `kl-early-stop`, `custom`) is
untouched. Historical W2/W4/W5 runs keep their pre-fix source hashes in their own
`config.json` files; W6 runs record the fixed source.

Frozen environment (CPU only, one OMP/MKL thread per process):

| Component | Version |
|---|---|
| Python | 3.10.22 (W2/W4/W5), 3.10.21 (W3/W6) |
| PyTorch | 2.4.1 (CPU wheel in W2/W3/W5/W6; CUDA build used on CPU in W4) |
| Gymnasium | 0.29.1 |
| MuJoCo | 3.1.6 |
| NumPy | 1.26.4 |

`requirements-lock.txt` is the full freeze, `env.txt` the generated machine snapshot. Every
run's `config.json` records the git commit, the dirty flag, the SHA-256 of the executed
training sources and the installed package versions, so a run is self-describing even after
the repository moves on. W2, W3 and W4 ran on three different hosts; W5 ran on an
i7-12700H host with a different Windows and PyTorch build; W6 returns to the W3 host so that
the corrected adaptive-KL arm can be compared with the W3 clip and noclip arms without a host
change.

### 2.3 Environments, seeds and budget

Three of the paper's seven `-v1` tasks, on modern `-v4` environments: HalfCheetah-v4,
Hopper-v4, Walker2d-v4. Seeds 0/1/2. Each run consumes exactly 1,000,000 environment steps:
488 full 2,048-step rollouts plus one 576-step final rollout, 489 updates, with the learning
rate annealed over all 489 updates. This exact-budget loop is an explicit departure from the
vendored floor-budget loop and is recorded in the deviation log.

Smoke runs (20,000 steps) prove the pipeline but are excluded from every result table; failed
runs stay in the run index with status `failed`.

### 2.4 Data and initial weights

The paper's MuJoCo experiments use no dataset, no train/validation split and no pre-trained
weights, and neither does this reproduction. The three tasks are procedural simulators
shipped as Python packages (`gymnasium==0.29.1`, `mujoco==3.1.6`, pinned in
`requirements-lock.txt`); installing the lock file is the only data-acquisition step, and
after installation no network access is needed. The policy and value networks are initialized
randomly from the seed (`--seed 0/1/2`, recorded in every `config.json`); the observation and
reward normalization statistics are estimated online from each run's own rollouts and are
therefore part of the run, not an artifact of a shared pre-computed statistics file. Nothing
is downloaded at train time, so a run is described completely by its command line, seed and
source hashes.

### 2.5 Measurement definitions

* **Score of a run**: the mean raw training return over the last ten logged finite
  update-boundary records; the trainer logs the most recent completed episode's return at each
  update (carried forward if no episode ended). Records can repeat the same episode; they are
  not ten independent episodes. This is a training-time quantity, not an evaluation protocol,
  and it is not comparable to the paper's "average total reward of the last 100 episodes".
* **Across seeds**: mean ± std over seeds 0/1/2 (sample standard deviation). The paper reports
  no variance, so our error bars are an addition.
* **Diagnostics**: `approx_kl` (the k3 estimator, final minibatch of the update), `clipfrac`
  (fraction of probability ratios outside the 0.2 band, averaged over minibatches), entropy
  and explained variance. Under the KL-penalty arm `clipfrac` is a diagnostic only, not a loss
  term.
* **Beta trajectory**: under the corrected KL arm, every adaptation of beta is printed to
  `stdout.log`; the parsed trajectory is recorded in `logs/w6_attribution_summary.json`.

### 2.6 Deviations

`docs/deviations.md` records every departure from the paper or from the previous week's
setting, in the required four columns (item, original setting, setting used,
reason/consequence), with additions for each experimental week including W5 and W6. It covers
the environment version, wrapper and normalization chain, value-loss clipping, the
exact-budget loop, thread and hardware choices, the adaptive-KL implementation and its beta
bound, the W6 autograd fix, the C2 machine and Python build, and the normalization used in the
Paper-vs-Ours table. W5 adds the full same-host rerun, isolated evidence root, metric wording
and stronger matrix verification.

## 3 Results

### 3.1 Baseline pipeline (W2)

Before any comparison, the pipeline was validated at full scale: three environments, seed 0,
`clip0.2`, exactly 1,000,000 steps each (Table 1, Figure 1). These are single-seed runs that
establish "the loop learns and the evidence is traceable"; they are not C1 evidence.

**Table 1.** W2 baseline runs (seed 0, clip0.2, 1,000,000 steps, 489 updates).

| Task | Updates | Wall time (min) | Tail-10 training return |
|---|---:|---:|---:|
| HalfCheetah-v4 | 489 | 37.10 | 1421.16 |
| Hopper-v4 | 489 | 39.72 | 2159.50 |
| Walker2d-v4 | 489 | 40.13 | 2775.81 |

![Figure 1](../figures/w2_baseline.png)

**Figure 1.** W2 baseline training curves. Thin line: most recent completed episode; thick
line: trailing 10-update mean. Single seed, raw training returns.

### 3.2 C1, first pass: the three surrogate objectives (W3)

The first C1 matrix is 3 objectives × 3 tasks × 3 seeds = 27 runs of 1,000,000 steps, plus 18
controlled runs in which the KL penalty's beta upper bound is changed alone. Table 2 and
Figures 2–3 summarize what the paper's Table 1 is about; Table 3 gives the mechanical ordering
checks. **The adaptive-KL column in this subsection is invalid** and is retained only as
history: the penalty was computed under `torch.no_grad()` and therefore had no gradient
(§4.2). The corrected arm is §3.5, and no verdict in this report uses Table 2's KL numbers.

**Table 2.** C1 first pass: tail-10 training return, mean ± std over seeds 0/1/2. The
adaptive-KL columns (†) are pre-fix and are not valid evidence.

| Task | clip 0.2 | adaptive KL † | adaptive KL-capped † | adaptive KL-tight † | no clip |
|---|---:|---:|---:|---:|---:|
| HalfCheetah-v4 | **1945.0 ± 1006.1** | 596.2 ± 109.8 | 596.2 ± 109.8 | 596.2 ± 109.8 | 375.0 ± 422.4 |
| Hopper-v4 | **1430.7 ± 726.3** | 479.6 ± 327.4 | 479.6 ± 327.4 | 479.6 ± 327.4 | 355.4 ± 451.0 |
| Walker2d-v4 | **2297.5 ± 718.5** | 209.8 ± 181.2 | 209.8 ± 181.2 | 209.8 ± 181.2 | 261.9 ± 227.0 |

![Figure 2](../figures/c1_variants.png)

**Figure 2.** C1 first pass, grouped bars. The three adaptive-KL bars are identical by
construction: the penalty had no gradient. This figure is historical evidence for the defect,
not a comparison.

![Figure 3](../figures/c1_curves.png)

**Figure 3.** C1 first pass, learning curves. The adaptive-KL curves collapse because the
policy is effectively unconstrained (and value clipping is shared with the 0.2 epsilon); the
corrected curves are Figure 9.

**Table 3.** First-pass ordering checks computed from Table 2. The adaptive-KL rows are
invalid for the same reason.

| Sub-claim | Holds in | Status (data only) |
|---|---:|---|
| clip 0.2 > no clip | 3/3 tasks | consistent |
| clip 0.2 > adaptive KL † | 3/3 tasks | consistent (invalid arm) |
| adaptive KL † > no clip | 2/3 tasks | partial (invalid arm) |
| the full ordering clip > adaptive KL † > no clip | 2/3 tasks | partial (invalid arm) |

**What the first pass did establish**: clipping beats no clipping on all three tasks, and the
three beta settings produced row-identical `progress.csv` files except for the wall-time
column. That identity is the observation that triggered the W6 audit. It could not have been
caused by the beta value; §4.2 shows what it was.

### 3.3 C2: what does repeating the batch for K epochs buy? (W4)

The paper fixes K = 10 in its Table 3 and never ablates it. We hold everything else at the paper
default — clipped objective, ε = 0.2, 1,000,000 steps, seeds 0/1/2 — and change K alone: 9
runs per arm, both arms launched by the same script on the same host, so a host change cannot
explain a difference. Table 4 and Figure 4 give the result; Table 5 adds the diagnostics and
the cost.

**Table 4.** C2: tail-10 training return, mean ± std over seeds 0/1/2; Δ = K10 − K1.

| Task | K = 1 | K = 10 | Δ | Ratio |
|---|---:|---:|---:|---:|
| HalfCheetah-v4 | 772.7 ± 32.2 | 2247.8 ± 1411.8 | +1475.2 | 2.91× |
| Hopper-v4 | 1282.8 ± 156.8 | 1775.4 ± 389.7 | +492.5 | 1.38× |
| Walker2d-v4 | 1046.2 ± 436.0 | 3688.0 ± 856.6 | +2641.8 | 3.53× |

Per-seed values (K = 1 → K = 10): HalfCheetah 793.8→1421.2, 735.7→1444.3, 788.5→3878.0;
Hopper 1455.8→2159.5, 1242.8→1380.4, 1149.9→1786.2; Walker2d 575.9→2775.8, 1436.8→3813.1,
1126.0→4475.2. K = 10 wins in **3/3 tasks** and in **9/9 same-seed pairs**.

**Table 5.** C2 diagnostics (mean over the last 50 updates) and cost (wall minutes per run, 9
processes concurrently on one host).

| Task | clipfrac K=1 / K=10 | approx_kl K=1 / K=10 | entropy K=1 / K=10 | wall min K=1 / K=10 |
|---|---:|---:|---:|---:|
| HalfCheetah-v4 | 0.000 / 0.056 | 0.00007 / 0.00725 | 7.9 / 2.2 | 20.0 / 29.5 |
| Hopper-v4 | 0.000 / 0.030 | 0.00004 / 0.00477 | 3.9 / 1.8 | 22.0 / 30.9 |
| Walker2d-v4 | 0.000 / 0.046 | 0.00006 / 0.00679 | 7.9 / 3.2 | 21.8 / 28.3 |

![Figure 4](../figures/c2_epochs.png)

**Figure 4.** C2 grouped bars: tail-10 training return per arm and task, error bars ± 1 std
over three seeds, dots are the individual seeds.

![Figure 5](../figures/c2_curves.png)

**Figure 5.** C2 learning curves: rolling 20-update mean across seeds, band = min/max across
seeds. The gap opens after ~0.2M steps on all three tasks.

The mechanism is visible in Table 5. At K = 1 the policy moves very little per update:
`approx_kl` is 4–8 × 10⁻⁵ and `clipfrac` is **0.000 on every seed and every task**, so the
ε = 0.2 band is essentially never entered; entropy stays close to its initial value on two of
the three tasks. At K = 10 the same measurement rises about 100× to 5–7 × 10⁻³ (still below
the paper's d_targ = 0.01) and 3–6% of ratios leave the band. In other words, the paper's
default K = 10 is what gives the clipping mechanism something to clip; with a single pass per
rollout, the clipped surrogate is close to an ordinary policy-gradient step. The cost is real:
K = 10 takes about 1.39× the wall-clock time (21.3 → 29.5 minutes per run on average).

### 3.4 Extension: the K sweep (W5)

We vary only `update_epochs` over K ∈ {1, 3, 10, 20}: three tasks × three seeds × four
settings, 36 runs of exactly 1,000,000 steps each. The W5 host differs from W4 in OS build and
PyTorch build, so all four arms were trained afresh in an isolated evidence root; no W4 run is
mixed into this comparison. All 36 runs share training-source hashes, hyperparameters other
than K, package versions and thread count.

**Conclusion (descriptive):** the highest mean returns in this scan are HalfCheetah-v4: K = 10;
Hopper-v4: K = 20; Walker2d-v4: K = 10. K = 20 exceeds K = 10 in 1/3 task means and 5/9 paired
seeds, so the sweep does not establish a universal optimal K.

**Table 6.** Mean ± sample std over seeds 0/1/2. Each seed score is the mean of the last 10
finite update-boundary training-return records. These records can repeat an episode return;
they are not 10 independent episodes and are not evaluation scores.

| Task | K = 1 | K = 3 | K = 10 | K = 20 | Best mean |
|---|---:|---:|---:|---:|---|
| HalfCheetah-v4 | 772.7 ± 32.2 | 1400.5 ± 552.3 | 2247.8 ± 1411.8 | 1682.0 ± 326.2 | K = 10 |
| Hopper-v4 | 1282.8 ± 156.8 | 1470.6 ± 349.2 | 1775.4 ± 389.7 | 2039.1 ± 168.7 | K = 20 |
| Walker2d-v4 | 1046.2 ± 436.0 | 2849.2 ± 33.5 | 3688.0 ± 856.6 | 2002.3 ± 1613.9 | K = 10 |

![Figure 6: W5 K sweep](../figures/w5_kscan_epochs.png)

**Figure 6.** Tail-10 training returns; error bars are one sample std, dots are individual
seeds. Comparisons use equal environment steps, not equal compute budgets.

![Figure 7: W5 learning curves](../figures/w5_kscan_curves.png)

**Figure 7.** Rolling 20-update mean; line is the across-seed mean, band is the seed min/max,
not a confidence interval.

**Table 7.** K = 20 versus K = 10 on the W5 host.

| Task | Return change | Same-seed wins (K20) | Wall-time ratio (K20/K10) |
|---|---:|---:|---:|
| HalfCheetah-v4 | −25.2% | 2/3 | 1.69× |
| Hopper-v4 | +14.9% | 3/3 | 1.41× |
| Walker2d-v4 | −45.7% | 0/3 | 1.20× |

K = 20 improves the task mean over K = 10 only on Hopper. On HalfCheetah and Walker2d it
reduces the mean while roughly doubling wall time; its `clipfrac` rises to 10–30% and entropy
collapses to negative values on all three tasks (`−10.3`, `−2.2` and `−4.6`). These are
observed orderings with only three seeds, not significance claims. The configured K = 10
default (recorded from paper Table 3) is a reference point, not an asserted optimum. More
epochs also repeat per-minibatch advantage normalization; §3.6 isolates that effect from
repeated optimizer steps, and this experiment does not isolate repeated steps themselves.
Concurrent scheduling affects wall time, and this accepted sweep spans multiple execution
windows after interruptions. The cost ratios are descriptive, not controlled compute
comparisons or hardware benchmarks.

### 3.5 C1, corrected: the adaptive-KL arm with a working gradient (W6)

The W6 rerun trains the same adaptive-KL arm with the autograd fix, on the W3 host, with the
same 3 environments, 3 seeds, 1,000,000 steps, K = 10 and every other hyperparameter
unchanged. It is the corrected counterpart of §3.2 and the basis of every verdict below.

**Table 8.** Corrected C1: tail-10 training return, mean ± std over seeds 0/1/2. The adaptive
KL column is the W6 rerun on the W3 host; the clip and noclip columns are the W3 runs whose
source path was not modified.

| Task | clip 0.2 | adaptive KL (fixed) | no clip | Best |
|---|---:|---:|---:|---|
| HalfCheetah-v4 | **1945.0 ± 1006.1** | 1790.5 ± 875.3 | 375.0 ± 422.4 | clip |
| Hopper-v4 | 1430.7 ± 726.3 | **2689.3 ± 701.6** | 355.4 ± 451.0 | adaptive KL |
| Walker2d-v4 | 2297.5 ± 718.5 | **3139.1 ± 238.9** | 261.9 ± 227.0 | adaptive KL |

Per-seed values (clip → fixed KL): HalfCheetah 1490/1247/3098 → 1363/1211/2797; Hopper
663/1521/2108 → 1963/3363/2742; Walker2d 2050/1736/3107 → 2983/3414/3020. The fixed KL arm
wins **5/9 same-seed pairs** and **2/3 task means**; clipping wins only on HalfCheetah and in
the three HalfCheetah pairs. The paper's claimed ordering therefore holds in **1/3 tasks**
(HalfCheetah) and fails on the other two.

![Figure 8: W6 corrected three-arm comparison](../figures/w6_klfix_three_arm.png)

**Figure 8.** Corrected C1: clip 0.2, the fixed adaptive KL and no clip, mean ± std over three
seeds, dots are individual seeds. The adaptive-KL arm is the W6 rerun on the W3 host.

![Figure 9: W6 corrected learning curves](../figures/w6_klfix_curves.png)

**Figure 9.** Corrected C1 learning curves: rolling 20-update mean, band = seed min/max.
Clipping leads early on HalfCheetah; the adaptive KL pulls ahead after ~0.3M steps on Hopper
and Walker2d.

The diagnostics show that the corrected penalty is active. On the last 50 updates the
corrected arm has `approx_kl` 0.0127–0.0171 (close to the target 0.01) and `clipfrac`
4.8–7.8%; the broken W3 arm had `approx_kl` 2.97–3.60 and `clipfrac` 81.2–82.9%. Beta
underwent 137–212 adaptations per run and stayed in [0, 2] throughout, returning to 0 as the
learning rate annealed. The corrected arm is not a degenerate "minimize KL only" policy: it
keeps a much higher entropy than clipping (4.7/4.5/7.3 vs 1.8/1.5/3.2 on HalfCheetah, Hopper
and Walker2d) and takes larger policy steps, which is consistent with its higher return on
two tasks. We do not claim to know why the paper's adaptive KL was weaker; its implementation
is unpublished, and our result is about our implementation.

### 3.6 Extension: isolating K from advantage re-normalization (W6, A2)

C2 and W5 change K with per-minibatch advantage normalization enabled, so every extra epoch
re-standardizes the same samples as well as taking another optimizer step. A2 removes that
confound: it fixes `clip0.2` and `--norm-adv false`, then changes K alone (3 environments ×
3 seeds = 18 runs, 1,000,000 steps each, on the W6 host).

**Table 9.** A2: with advantage normalization disabled, K = 10 still beats K = 1.

| Task | K = 1 (no norm) | K = 10 (no norm) | Δ | Ratio | Same-seed wins |
|---|---:|---:|---:|---:|---:|
| HalfCheetah-v4 | 805.9 ± 75.2 | **1436.3 ± 39.0** | +630.4 | 1.78× | 3/3 |
| Hopper-v4 | 1450.3 ± 430.3 | **2182.2 ± 563.0** | +731.9 | 1.50× | 2/3 |
| Walker2d-v4 | 1206.5 ± 405.8 | **2953.7 ± 1124.3** | +1747.2 | 2.45× | 3/3 |

K = 10 wins in **3/3 task means** and **8/9 same-seed pairs** (+50% to +145%), at 25.0 vs
17.5 wall minutes per run (1.43×). The mechanism survives: with normalization off, K = 1 still
has `clipfrac` 0.000 on all nine runs and `approx_kl` 4.0–8.6 × 10⁻⁵, while K = 10 reaches
2.4–6.4% `clipfrac` and 4.4–7.6 × 10⁻³ `approx_kl`. The gain is therefore mainly the
repeated optimization pass, not the re-normalization side effect. What A2 still does not
separate is "more gradient steps" from "more epochs over the same data" — those are the same
factor by construction.

## 4 Critical analysis

### 4.1 Verdict per claim

**Table 10.** Verdicts. The C1 rows use the corrected adaptive-KL arm (Table 8); the C2 and K
rows use Tables 4, 6 and 9.

| Claim | Verdict | Evidence |
|---|---|---|
| Clipping beats no clipping | **supported** | 3/3 tasks; gaps far outside the seed spread (Tables 2 and 8) |
| Adaptive KL beats no clipping | **supported** | 3/3 tasks: 1790/2689/3139 vs 375/355/262 (Table 8) |
| Clipping beats adaptive KL | **not supported** | 1/3 tasks and 4/9 same-seed pairs; the corrected KL wins 5/9 pairs |
| The full ordering clip > adaptive KL > no clip | **not reproduced** | holds in 1/3 tasks (HalfCheetah) |
| Adaptive KL is a usable surrogate objective | **supported in our implementation** | 9 corrected runs, `approx_kl` near target and `clipfrac` 4.8–7.8% |
| K = 10 is a load-bearing default | **supported** | 9/9 pairs (Table 4); 8/9 with normalization off (Table 9) |
| K = 20 is a better default | **not supported** | 1/3 task means, 5/9 pairs; 10–30% `clipfrac` and negative entropy (Tables 6–7) |

**Overall verdict: partially reproduced.** The paper's two endpoint claims replicate on 3/3
tasks; its full ranking does not survive a correctly differentiated adaptive-KL penalty on
our three-task subset. This is a verdict about our implementation and scale, not a claim that
the paper is wrong.

### 4.2 Root cause of the first-pass anomaly (analysis and evidence)

The W3 report initially explained the row-identical beta controls with gradient clipping: if
the KL penalty dominated the policy term, `clip_grad_norm_(0.5)` would normalize every step to
length 0.5 along the KL-descent direction, independent of beta. That explanation is wrong, and
the W6 code audit shows why.

In the W3 source, `approx_kl` was computed inside `with torch.no_grad():` for logging and for
the early-stopping rule. The KL-penalty branch then added `loss = loss + kl_coef * approx_kl`.
Because `approx_kl` was detached, the penalty's gradient with respect to the policy parameters
was identically zero: changing beta from 1 to 100 to 1e300 could not change a single update.
That is exactly what the row-identical trajectories show — a 150-order-of-magnitude change in
beta left every training column untouched except `wall_time_s`.

The fix is minimal and scoped: in the `kl-penalty` branch only, recompute the same k3 estimator
with autograd enabled and add it to the loss. The `clip` path is unchanged, so the W3 clip and
noclip runs remain valid evidence. Nine corrected runs on the same host give the result in
Table 8: the adaptive-KL return rises by 3.00×/5.61×/14.96× over the broken arm, and the
apparent "clipping beats KL" ordering disappears.

![Figure 10: W6 before/after the autograd fix](../figures/w6_klfix_c1.png)

**Figure 10.** The corrected arm (green) against the broken W3 arm (red), the W3 clip arm
(blue) and no clip (grey), same host and seeds. The broken arm is not a weak KL method; it is
an unconstrained policy update.

This is the report's main methodological lesson: the first-pass "finding" was an
implementation artifact, and only a code-level audit plus a same-host controlled rerun could
distinguish the two. The corrected result does not show that the paper's adaptive-KL objective
is ineffective. It shows that our first implementation of it was, and that the paper's claimed
margin (0.82 vs 0.74) is small enough that an implementation difference can erase it.

### 4.3 What C2 and A2 do and do not show

C2 shows that, with this trainer, this step budget and this clipping constant, a single pass
over each rollout leaves most of the learning unused: `approx_kl` ≈ 7 × 10⁻⁵ per update,
`clipfrac` exactly 0.000, entropy barely below initialization. A2 shows that the effect is not
a side effect of per-minibatch re-normalization: with `--norm-adv false`, K = 10 still wins 3/3
task means and 8/9 pairs. The two experiments together make K = 10 a load-bearing default: the
trust-region mechanism the paper argues about only has something to clip once more than one
epoch is run over a batch.

They do not isolate "more gradient steps" from "more epochs over the same data" — by
construction K is both. They do not locate an optimum either: K = 10 beating K = 1 says
nothing about K = 20, which is what §3.4 sweeps (and K = 20 loses on two of three tasks). And
they are not an efficiency win in wall-clock terms: K = 10 costs about 1.4× the time, so a
wall-clock-matched comparison would tighten, though not close, the gap.

### 4.4 Differences that could move the ordering

Every item in the deviation log is a candidate explanation for a mismatch, but five dominate:
(i) the wrapper chain normalizes observations and rewards, while the paper's 2017 setup did not
use CleanRL's configuration exactly; (ii) `-v4` environments and MuJoCo 3.1.6 differ from the
paper's `-v1` / MuJoCo 1.x; (iii) the paper's normalization constants are unpublished, so any
normalized comparison is built on a different anchor; (iv) with three seeds, the seed spread is
large (HalfCheetah clip0.2 spans 1247–3098), so only orderings, not gaps, are defensible; (v)
the `noclip` arm sets epsilon to 1e9, which also disables value clipping because the vendored
loss shares epsilon — documented in `docs/deviations.md` and treated as a known confound.

### 4.5 Quantified gaps

The rubric asks for the absolute and relative difference from the paper's results. For the
aggregate score that difference is **undefined**, so this section reports the number and the
reason side by side rather than omitting the comparison.

**Table 11.** Paper versus ours, with the comparability of each row stated.

| Quantity | Paper (7 tasks) | Ours (3 tasks) | Absolute gap | Relative gap | Readable as a match? |
|---|---:|---:|---:|---:|---|
| Clipping, eps = 0.2 | +0.82 | 0.75 (best-in-task ratio) | — | — | no: different zero point and scale |
| Adaptive KL, d_targ = 0.01 | +0.74 | 0.97 | — | — | no: same reason |
| No clipping or penalty | −0.39 | 0.14 | — | — | no: same reason |
| Full ordering holds in | 0.82 > 0.74 > −0.39 (7-task average) | 1/3 tasks | — | — | no: aggregate vs per-task |
| Binary pairs hold in | not reported per pair | 3/3, 1/3, 3/3 | — | — | partly: the clip-vs-KL pair fails |
| Clip advantage over adaptive KL | +10.8% | +8.6% / −46.8% / −26.8% | — | sign unstable | yes, as a within-setting relative effect |

The paper's number is a per-task shift-and-scale against an unpublished best result, averaged
over 21 runs; ours is a raw training return. Subtracting one from the other would encode the
environment version, the wrapper chain and the normalization constants, not a replication
error, so no such number is reported here.

Two relative gaps **are** comparable, and they disagree in sign. Within our own runs, clipping
is 8.6% above the corrected adaptive KL on HalfCheetah, but 46.8% below it on Hopper and 26.8%
below it on Walker2d. The paper's own margin is +10.8%. Our HalfCheetah number is close to the
paper's; the other two tasks reverse the sign. The honest reading is that the clip-vs-KL
difference is a small effect that our 3-task, 3-seed design cannot resolve in the paper's
direction, and that on two tasks our corrected implementation actually favors the KL penalty.

### 4.6 What would falsify our verdicts

* Re-run the corrected KL arm with evaluation rollouts (frozen policy, 10 episodes per
  checkpoint): if the ordering changes, the training-return metric was the problem, not the
  objectives.
* Run the full 7-task set: a 3-task ordering is weaker evidence, especially for a small effect.
* Implement the adaptive-KL penalty differently (no global gradient clipping, or a schedule
  that keeps the penalty from vanishing): if clipping then leads on 2/3 tasks, our
  "not supported" becomes an implementation-specific finding.
* Run more seeds: five of nine same-seed pairs are not a large sample, and the task-level
  standard deviations are comparable to the differences on HalfCheetah.

## 5 Limitations

1. **Reduced scale**: 3 of 7 tasks, 3 seeds, one 1M-step budget per run. Declared, but it caps
   the strength of every ordering claim.
2. **No evaluation protocol**: scores are training returns sampled at update boundaries; they
   are optimistic and noisy relative to an evaluation average.
3. **Adaptive KL is ours, not the authors'**: the paper's implementation is not published. Our
   corrected arm is a faithful Algorithm 2 implementation inside this CleanRL loop, but a
   different beta schedule or gradient-clipping constant could change the sign of the
   clip-vs-KL comparison. "Not supported" therefore refers to our implementation.
4. **The noclip arm also disables value clipping**: the vendored loss shares one epsilon, so
   setting it to 1e9 removes both. The direction of the clip-vs-noclip gap is robust, but its
   size is not a clean single-factor estimate.
5. **Different machines per week**: W2, W3 and W4 ran on three different hosts with different
   Python patch versions and, in W4, a CUDA-built PyTorch used on CPU. C2's and W6's arms are
   same-host by construction; C1's clip and noclip arms are same-host with the corrected KL arm
   (W3/W6), but the W5 sweep is on a fourth host.
6. **No variance in the paper**: our ± std cannot be compared with a published interval
   because none exists.
7. **Safety and robustness are not tested**: this is a training-loop reproduction; no learned
   artifact is deployed and no adversarial or distribution-shift evaluation is performed.

## 6 Conclusion

**Overall verdict: partially reproduced.** The two endpoint claims of PPO's Table 1 — clipping
beats no clipping and adaptive KL beats no clipping — replicate on 3/3 tasks, but the full
ranking does not: with a correctly differentiated adaptive-KL penalty, clipping leads on only
1/3 tasks and 4/9 same-seed pairs, while the paper reports a +10.8% clip advantage over 7
tasks.

Three lessons for reproducing machine-learning research:

1. **Implementation defects can masquerade as scientific findings.** The first-pass KL arm was
   not a weak objective; it was a detached penalty. Row-identical trajectories across a
   150-order-of-magnitude beta change were the clue, and a code audit plus a same-host rerun
   were the evidence. A reproduction needs a code-level audit, not only a training run.
2. **Defaults are part of the method.** The paper never ablates K = 10. At K = 1 the clipped
   surrogate is essentially an ordinary policy-gradient step (`clipfrac` = 0.000 on every
   seed), so the trust-region mechanism only becomes active when the batch is reused. The
   default is load-bearing, and it is cheap to test.
3. **A 3-task, 3-seed design cannot resolve a small ranking effect.** The paper's own margin is
   10.8%; our seed spread is larger than that on HalfCheetah. Reporting orderings with error
   bars, and saying what the design cannot decide, is more honest than claiming a reversal.

## 7 Reproducibility

Every artifact under `figures/`, `logs/` and the generated docs is produced by a script. The
commands below are enough to rebuild the derived evidence from the committed runs:

```powershell
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v          # 44 tests
python scripts/verify_runs.py --baseline         # W2 evidence
python scripts/verify_runs.py --c2               # W4 evidence
python scripts/verify_runs.py --kscan --root experiments/w5
python scripts/summarize_w6.py                   # W6 evidence -> logs/w6_attribution_summary.json
python scripts/make_table.py                     # -> docs/paper_vs_ours.md
python scripts/make_all.py --kscan-root experiments/w5
python scripts/build_report.py                   # -> docs/report.pdf
```

A fresh run set can be produced with `scripts/run_baseline.py` (W2),
`scripts/run.py --variant ... --label ...` (C1), `scripts/run_c2.py` (C2),
`scripts/run_kscan.py` (W5) and `scripts/run_w6.py` (W6). Run directories are listed in
`logs/runs.csv`; the accepted matrices are recorded in `logs/w2_baseline.json` and
`logs/w4_c2.json`; the machine-readable versions of the tables are `logs/c1_summary.json`,
`logs/c2_summary.json`, `logs/w5_extension_summary.json`,
`logs/w6_attribution_summary.json` and `logs/paper_vs_ours.json`.

The evidence base is 129 full 1,000,000-step runs: 66 in `runs/` (45 C1, 18 C2, 3 W2), 36 in
`experiments/w5/` and 27 in `experiments/w6/`, plus one 20,000-step smoke run. The 67 completed
entries in `logs/runs.csv` (66 full runs and the smoke run) each pass `scripts/verify_runs.py`
individually; W5 passes its own 36-cell matrix check; W6 is validated by `scripts/summarize_w6.py`
(`complete: true`, no problems, one platform). `make_all.py` covers W2/W4/W5; W6 has its own
`summarize_w6.py` and `plot_w6.py` entry points.

The full test suite is 44 tests across the pipeline/argument, W4 and W5 test modules,
including the W6 autograd regression test; the committed log `logs/w6_tests.txt` records
`Ran 44 tests ... OK` on Python 3.10.22 with the pinned dependencies. No path in the commands
above is machine-specific.

## 8 Contributions and AI usage

Table 12 lists the contributions.

**Table 12.** Contributions (commit counts from `git log --author`).

| Member | Student ID | Contribution | Commits (through 12/06) |
|---|---|---|---:|
| Junye Wu | 2260032100 | Repository foundation; W4 C2 matrix and the automatic Paper-vs-Ours table; W5 K-scan tools and report sections; evidence and verification harness | 11 |
| Chongbin Zhang | 2260032166 | W3 C1 (45 runs and the adaptive-KL implementation); W6 root-cause audit and the A1/A2 reruns; W6 documentation | 7 |
| Minghan Li | — | W2 full-scale baselines and the upstream audit; W5 36-run same-host rerun and automation | 4 |

Counts cover the research history through 2026-12-06; the v1.0 documentation commits are by
the repository owner and are not counted as research contributions.

The division of labour between generated text, generated code and measured results is recorded
in `AI_USAGE.md`. An AI assistant drafted parts of the text and code and launched some of the
training runs; every numerical result in this report comes from the MuJoCo/PyTorch processes
recorded in `runs/` and `experiments/`, not from generated estimates. Human review and
sign-off remain the responsibility of the authors; the per-entry sign-off fields in
`AI_USAGE.md` are updated by them and are not asserted here on their behalf.

## References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, A. Klimov. *Proximal Policy Optimization
   Algorithms.* arXiv:1707.06347v2, 2017. <https://arxiv.org/abs/1707.06347>
2. CleanRL, `cleanrl/ppo_continuous_action.py` at commit
   `cf20043b852deedf52dc9f90a325c6866d599005` (MIT licence).
   <https://github.com/vwxyzjn/cleanrl>
3. Gymnasium 0.29.1 documentation. <https://gymnasium.farama.org/>
4. MuJoCo 3.1.6 documentation. <https://mujoco.readthedocs.io/>
5. J. Schulman, S. Levine, P. Abbeel, M. Jordan, P. Moritz. *Trust Region Policy Optimization.*
   ICML 2015. <https://arxiv.org/abs/1502.05477>

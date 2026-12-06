# MIAE01 — Research Paper Replication: PPO on MuJoCo

Course project (teamwork-PPOA). We reproduce **Proximal Policy Optimization**
(arXiv:1707.06347v2) from the paper itself — not by calling a framework's `PPO()` —
and we ask whether the paper's central claim about *which surrogate objective works*
survives our own measurements.

> **Status: v1.0 (2026-12-07), W6 complete.** The repository now holds 129 full
> 1,000,000-step runs: 66 in `runs/` (45 C1, 18 C2, 3 W2), 36 in `experiments/w5/`
> and 27 in `experiments/w6/`.
>
> **Verdict after the W6 correction: partially reproduced.** With a working
> adaptive-KL penalty, clipping and adaptive KL both beat no clipping on 3/3 tasks,
> but the paper's full ranking holds on only 1/3 tasks: adaptive KL beats clipping
> on 2/3 task means and 5/9 same-seed pairs (1945/1430/2298 vs 1790/2689/3139).
> The W3 adaptive-KL arm was invalid because the penalty was computed under
> `torch.no_grad()` and carried no gradient. W6 fixed it, re-ran the arm on the
> same host (9 runs) and added A2: with `norm_adv` off, K = 10 still wins 8/9
> same-seed pairs. K = 10 remains load-bearing: 9/9 pairs, +38% to +250%, about
> 1.4x wall clock; at K = 1 `clipfrac` is 0.000 on every seed. The 36-run W5 K
> sweep finds no universal optimum: K = 20 helps only Hopper, wins 5/9 pairs,
> and raises `clipfrac` to 10%-30% while collapsing entropy.
>
> Evidence: [C1 history](w3_c1.md), [W6 attribution](w6_attribution.md),
> [C2](w4_c2.md), the [W5 K sweep](w5_extension.md), the generated
> [Paper vs Ours](paper_vs_ours.md) tables, the [W2 baseline](w2_baseline.md),
> the [report](report.md) and [report PDF](report.pdf). A fresh-clone/fresh-venv
> reproduction check is recorded in [repro_check.md](repro_check.md).

## What the paper claims, and what we test

PPO's contribution is a family of surrogate objectives that keep a policy update inside
a trust region without solving a constrained optimisation problem. The paper compares
three of them on MuJoCo (Table 1): the **clipped objective** with epsilon = 0.2, an
**adaptive KL penalty** with a target KL, and **no clipping** at all. Its claim is an
*ordering*, not a number: clipping > KL penalty > no clipping.

That ordering is what we try to falsify, in three stages:

| # | Question | Configuration |
|---|---|---|
| C1 | Does the ordering hold? | `clip0.2` vs `adaptiveKL` vs `noclip`, 3 envs x 3 seeds |
| C2 | Does re-using each batch for several epochs actually buy anything? | `update_epochs = 1` vs `10` |
| C3 | Is the paper's untuned knob (`K`, epochs) load-bearing? | `K` scan, since the paper never ablates it |

The paper's own mechanism is the baseline of every comparison, so a failure to reproduce
shows up as a difference in *ordering*, not as "our number is lower".

## Scope: what we deliberately do not attempt

* **3 of the paper's 7 MuJoCo environments** (HalfCheetah, Hopper, Walker2d). Reduced
  scale, stated as such — the report never compares our cells with the paper's cells.
* **Absolute scores are not comparable** with the paper: the wrappers, the MuJoCo
  version and the framework all differ, and each difference is recorded in
  [deviations](deviations.md) before the experiment that needs it.
* **No bit-for-bit reproduction** is claimed. Three seeds per configuration; we report
  mean +/- std and interpret the ordering, not the digits.

## Roadmap

One week, one deliverable. Every checkpoint is a hard deadline (Sunday 23:59), and each
member pushes their own substantive commit before it.

| Week | Dates (check) | Goal | Deliverable |
|---|---|---|---|
| **W1** | 11/02 – 11/08 | Repository foundation, environment pinned, pipeline proven | `env.txt`, one smoke run's `progress.csv` + `config.json` + `stdout.log`, first curve, deviations table started |
| W2 | 11/09 – 11/15 | Baseline at full scale | 3 envs x seed 0 x 1M steps; `logs/runs.csv` index; every knob a CLI flag; gymnasium / MuJoCo versions frozen |
| W3 | 11/16 – 11/22 | **C1: the paper's main claim** | `clip0.2` / `adaptiveKL` / `noclip` x 3 envs x 3 seeds = 27 runs, each variant a flag, no source edits |
| W4 | 11/23 – 11/29 | **C2** + automated tables | `update_epochs` 1 vs 10; `scripts/make_table.py` emits the paper-vs-ours table; report writing starts |
| W5 | 11/30 – 12/06 | Extension (single factor) | `K` scan, 3 envs x 3 seeds, one figure, one sentence of conclusion |
| W6 | 12/07 – 12/13 | Attribution + draft | Done 12/07: `no_grad` root cause, 9-run same-host rerun, 18-run A2; report v1.0 |
| W7 | 12/08 – 12/12 | Final (compressed for the 12/12 presentation) | Report PDF, presentation, `v1.0` tag, an outsider walks this README end to end |

> The per-week execution checklist (what is due this week, weekly routine, milestones) is in `ROADMAP.md` (Chinese).

> Dates assume the whole plan slipped by one week, so week 1 starts 11/02; each week still runs Monday 00:00 to Sunday 23:59. If the presentation date stays fixed at 12/12, weeks 6 and 7 have to be merged into 12/07 - 12/12.

## Team

| Member | GitHub | Student ID | Primary contributions (from repository & run logs) |
|---|---|---|---|
| 伍俊晔 | `FlyCloud2` | `2260032100` | Repository owner; W1 foundation, W4 C2 matrix and table automation, W5 sweep tooling, v1.0 tables, figures and report close-out |
| Li minghan | `Emiya-ggb` | TBD | W2 full-scale baselines and upstream audit, W5 full 36-run K sweep and automation fixes |
| 张崇彬 | `3274378280zcb-dotcom` | `2260032166` | W3 C1 main comparison (45 runs and adaptive KL penalty implementation), W6 root-cause audit and A1/A2 reruns, W5 repository hygiene and documentation sync |

## Quick start

Use Python 3.10. On Windows, put the virtual environment in an ASCII-only path;
MuJoCo 3.1.6 failed to load XML assets from the Chinese environment path on the
actual test machine. Follow [setup notes](setup.md). Runtime versions are in
[requirements.txt](../requirements.txt); the full tested dependency set is in
[requirements-lock.txt](../requirements-lock.txt) and [env.txt](../env.txt).

```powershell
python -m pip install -r requirements-lock.txt
python scripts/run.py --env HalfCheetah-v4 --seed 0 --variant clip0.2 --smoke --threads 1
python scripts/plot.py --run runs/<run_id> --out figures/smoke.png

# One full experiment (about 20-40 minutes); use a separate evidence root
python scripts/run.py --env HalfCheetah-v4 --seed 0 --variant clip0.2 --threads 1 --output-root experiments/local

python -m unittest discover -s tests -v
# Re-running? add --output-root experiments/local to avoid duplicating the committed runs/
python scripts/run_baseline.py --jobs 3 --threads 1
python scripts/verify_runs.py --baseline
python scripts/plot.py --baseline --out figures/w2_baseline.png
python scripts/summarize_baseline.py
```

The C1 (W3) table and figures are regenerated from the committed runs alone:

```powershell
python scripts/summarize_c1.py   # -> logs/c1_summary.json
python scripts/plot_c1.py        # -> figures/c1_variants.png, figures/c1_curves.png
```

The C2 (W4) matrix and its tables are produced the same way:

```powershell
python scripts/run_c2.py --jobs 9 --threads 1   # 18 runs: K = 1 / 10 x 3 envs x 3 seeds
python scripts/verify_runs.py --c2              # one factor only, ids encode K
python scripts/summarize_c2.py                  # -> logs/c2_summary.json
python scripts/plot_c2.py                       # -> figures/c2_epochs.png, c2_curves.png
python scripts/make_table.py                    # -> docs/paper_vs_ours.md
```

W5 keeps its fresh same-host matrix separate from the accepted W4 evidence:

```powershell
python scripts/run_kscan.py --jobs 9 --threads 1 --output-root experiments/w5
python scripts/verify_runs.py --kscan --root experiments/w5
python scripts/make_all.py --kscan-root experiments/w5
```

`make_all.py` now requires a complete W5 matrix and regenerates its summary,
four-color figures, `docs/w5_extension.md` and report section 3.4 as well as
the historical evidence. Use `--kscan-root .` only when the sweep actually
shares its evidence root with W4; reuse guards must pass before reusing runs.

W6 fixes the KL penalty and re-runs both attribution sets on the W3 host:

```powershell
python scripts/run_w6.py --part all --jobs 9 --threads 1 --output-root experiments/w6
python scripts/summarize_w6.py    # -> logs/w6_attribution_summary.json
python scripts/plot_w6.py         # -> figures/w6_klfix_three_arm.png, w6_klfix_curves.png, ...
python scripts/build_report.py    # -> docs/report.pdf (Microsoft Edge, auto-detected)
```

Use `--jobs 1` for sequential execution. The matrix entry point defaults to one
thread per process; the single-run entry point retains its previous four-thread
default. CPU is the default device; `--cuda true` explicitly requests CUDA and
fails when unavailable. No CUDA performance comparison is claimed.

The smoke run consumes exactly 20,000 steps (10 updates); the full run consumes
exactly 1,000,000 steps (489 updates). The last full-run rollout has 576 samples
and 32 minibatches of 18 samples. This differs from the vendored floor-budget
loop; see [deviations](deviations.md). The smoke took about 30-90 seconds
including startup depending on the host; full-run durations are recorded in
their configs.

> `runs/` holds the committed C1/C2 evidence. Add `--output-root experiments/local`
> when re-running a full experiment (including the W2 matrix): a second run for the
> same cell makes `summarize_c1.py` / `make_table.py` fail with
> "expected exactly one run". Smoke runs are excluded from the C1 selection, so the
> quick-start smoke does not need this.

`python scripts/run.py --help` lists all exposed training flags, including epoch
count, rollout shape, optimizer, GAE, clipping, network widths/activation and
boolean toggles. Runner and trainer share one parser, so `config.json` records
actual child arguments instead of copied constants. `--dry-run` writes no run
artifacts. `--output-root` isolates test output.

Each run directory contains `config.json`, `progress.csv`, `stdout.log` and an
ignored `tensorboard/` directory. The config includes source SHA-256 hashes,
package versions, requested/actual counts and running/completed/failed status.
The locked index `logs/runs.csv` supports concurrent runs. The acceptance manifest
`logs/w2_baseline.json` includes only the three verified full baselines; failed
and smoke attempts remain indexed separately.

**Variant boundary:** W2 accepted only `clip0.2`; its legacy `adaptiveKL` was KL
early stopping and is now called `kl-early-stop`. W3 adds a real KL penalty as
`adaptiveKL` (literal Algorithm 2, no beta bound), plus two controls with the
bound at `1/d_target = 100` and at `1`. W3 observed three row-identical
trajectories and first blamed gradient clipping; W6 traced it to
`approx_kl` being computed inside `torch.no_grad()`, so the penalty was detached
and had no gradient. W6 recomputes the same estimator with autograd enabled in the
`kl-penalty` branch only, which makes `adaptiveKL` a valid arm; see
[w6_attribution.md](w6_attribution.md). `adaptiveKL-capped` and
`adaptiveKL-tight` remain as historical controls. Use `--variant custom` for a
non-default clipping coefficient.

W4's C2 adds no variant: the single factor is `--update-epochs`, and both arms are
`clip0.2`. So that two profiles of the same variant cannot collide in `runs/`, the
runner gained `--label` (for example `k1`), which is written into the run id and
`config.json` and is **not** forwarded to the trainer.

Raw training returns sampled at update boundaries are not evaluation scores.
Single-seed results do not establish the C1 ordering. AI assistance and the
pending human sign-off are recorded in [AI_USAGE.md](../AI_USAGE.md).

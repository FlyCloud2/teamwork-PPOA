# Fresh-environment reproduction check (v1.0)

**Date:** 2026-12-07
**Repository:** `https://github.com/FlyCloud2/teamwork-PPOA`
**Revision:** tag `v1.0` / commit `6c8d0dd`
**Purpose:** verify that the main experiment can be run from a clean clone by following the
README alone, without the development checkout or its Python environment.

## Method

- Cloned the published repository into a neutral path outside the development checkout.
- Created a **new Python 3.10.22 virtual environment** with an empty `site-packages`
  (`torch` and `gymnasium` were confirmed absent before installation).
- Installed the pinned dependency set with `python -m pip install -r requirements-lock.txt`
  from PyPI.
- Ran the README commands without consulting any local state, then ran the test suite.

A conda environment was not used because `conda create` on this machine requires accepting
the Anaconda channel Terms of Service first; the check did not accept legal terms on the
user's behalf. A fresh venv provides the same isolation (empty site-packages, separate
interpreter path) and is explicitly supported by `docs/setup.md`.

## Environment

| Component | Version |
|---|---|
| Platform | Windows-10-10.0.26300-SP0, 20 logical CPUs, CPU only |
| Python | 3.10.22, new venv |
| torch | 2.4.1+cpu (PyPI wheel) |
| gymnasium | 0.29.1 |
| mujoco | 3.1.6 |
| numpy | 1.26.4 |

## Commands (README only)

```powershell
git clone https://github.com/FlyCloud2/teamwork-PPOA.git <neutral-path>
python -m venv <neutral-path>\venv
<neutral-path>\venv\Scripts\python.exe -m pip install -r requirements-lock.txt

git config core.hooksPath .githooks
python scripts/run.py --env HalfCheetah-v4 --seed 0 --variant clip0.2 --smoke --threads 1
python scripts/verify_runs.py --run runs/<smoke-id>
python scripts/plot.py --run runs/<smoke-id> --out figures/smoke_HalfCheetah.png

python scripts/run.py --env HalfCheetah-v4 --seed 0 --variant clip0.2 --threads 1
# one full run takes about 20-40 minutes depending on the host
python scripts/verify_runs.py --run runs/<full-id>

python -m unittest discover -s tests -v
python scripts/verify_runs.py --baseline
```

## Timeline

| Step | Time | Result |
|---|---:|---|
| New venv | ~12 s | empty site-packages verified |
| `pip install -r requirements-lock.txt` | 2 min 05 s | success |
| Smoke: 20,000 steps / 10 updates | 32.2 s | rc=0, 10 rows, `verify_runs.py` PASS |
| Full run: 1,000,000 steps / 489 updates | **1,402.7 s (23 min 23 s)** | rc=0, 489 rows, PASS |
| Full test suite | 37.1 s | `Ran 44 tests ... OK` |
| `verify_runs.py --baseline` | <1 s | 3/3 PASS |
| **Total** | **~27 min 41 s** | |

The smoke took 32.2 s on this host; the README now reports a host-dependent 30-90 s rather
than the original 91 s measured on another machine.

## Results

- Full run: `status=completed`, `rc=0`, `steps=1,000,000`, `actual_steps=1,000,000`,
  `updates=489`, `wall_time_s=1402.7`, `cuda=False`, `threads=1`, `git_commit=6c8d0dd`.
- Tail-10 raw training return: **1421.16**.
- 44 tests pass; the committed W2 baseline runs pass their three-run acceptance check.

### Strongest evidence: the trajectory matches the committed baseline

The new full run's `progress.csv` was compared row by row with the committed W2 baseline
`runs/20261115-161151-400845_HalfCheetah-v4_seed0_clip0.2_full/progress.csv`:

- both have **489 rows**;
- **all 10 columns except `wall_time_s` are identical on every row** (0 differing rows);
- tail-10 is 1421.16 in both.

In other words, a fresh environment, a different install path and a different torch build
(`+cpu` here vs `+cu121` on the development machine) reproduce the committed seed-0
trajectory exactly. This is stronger than "the code starts".

## Finding: re-running into `runs/` breaks the table scripts

Running one full experiment without `--output-root` adds a second run for the same cell
(HalfCheetah-v4 / clip0.2 / seed0). The table and summary scripts then refuse to aggregate:

```text
$ python scripts/make_table.py
1 run problem(s); no table is written:
  PROBLEM HalfCheetah-v4/clip0.2/seed0: expected exactly one run, found 2
exit 1
```

```text
$ python scripts/summarize_c1.py
verified groups: 14 / 15, problems: 1
  PROBLEM HalfCheetah-v4/clip0.2/seed0: 2 runs
exit 1
```

This is the intended uniqueness check, not a bug: `runs/` holds the committed C1/C2
evidence, and a duplicated cell must not be silently averaged. The README did not tell an
external user this, so it now documents the workaround:

```powershell
python scripts/run.py ... --output-root experiments/local
python scripts/run_baseline.py ... --output-root experiments/local
```

Smoke runs are excluded from the C1 selection, so the README smoke does not need it.

## Other observations

- `config.json` records `git_dirty: true` because the newly written run directories are
  untracked. The executed source hashes match `6c8d0dd`; no source file was edited.
- `scripts/collect_env.py` rewrites `env.txt` with the new machine's snapshot, as designed.
- The clone path was completely different from the development path, and every command
  worked: no path in the code or README is hard-coded.
- The check produced no changes to the published repository apart from this document and
  the README notes that accompany it; the clone, venv, runs and logs live outside it.

## Residual item

This check covers the mechanical part of "an outsider walks the README". The human part -
a team member who did not write the code, or the teaching assistant, clicking through it -
is still recommended. The environment, commands and expected outputs are now verified, and
the one README gap found by the check is documented and patched.

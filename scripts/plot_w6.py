#!/usr/bin/env python
"""Generate W6 controlled attribution figures strictly from progress.csv files."""
import argparse
import csv
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

from evidence import ENVS, SEEDS, find_run, tail_metric  # noqa: E402
from verify_runs import verify_run  # noqa: E402

WINDOW = 20


def read_series(progress):
    steps, returns = [], []
    with Path(progress).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            steps.append(int(row["global_step"]))
            text = row["episode_return"]
            returns.append(float(text) if text not in ("", "nan", "None") else float("nan"))
    return steps, returns


def forward_fill(values):
    out, last = [], float("nan")
    for value in values:
        if value == value:
            last = value
        out.append(last)
    return out


def rolling(values, window):
    out = []
    for index in range(len(values)):
        chunk = [v for v in values[max(0, index - window + 1):index + 1] if v == v]
        out.append(statistics.fmean(chunk) if chunk else float("nan"))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "experiments" / "w6")
    args = parser.parse_args(argv)
    w6_root = args.root.resolve()

    # Validate W6 runs before plotting
    for env in ENVS:
        for seed in SEEDS:
            verify_run(find_run(w6_root, env, seed, "adaptiveKL", label="klfix"), w6_root)
            verify_run(find_run(w6_root, env, seed, "clip0.2", label="nonorm-k1"), w6_root)
            verify_run(find_run(w6_root, env, seed, "clip0.2", label="nonorm-k10"), w6_root)

    # Figure 1: W6 KL-fix vs W3 C1 (same Ryzen 7 5800H host)
    arms_a1 = [
        ("W3 clip 0.2", lambda env, seed: find_run(REPO, env, seed, "clip0.2", since="20261121"), "#1f77b4"),
        ("W6 adaptiveKL (fixed)", lambda env, seed: find_run(w6_root, env, seed, "adaptiveKL", label="klfix"), "#2ca02c"),
        ("W3 adaptiveKL (no_grad)", lambda env, seed: find_run(REPO, env, seed, "adaptiveKL", since="20261121"), "#d62728"),
        ("W3 no clip", lambda env, seed: find_run(REPO, env, seed, "noclip", since="20261121"), "#7f7f7f"),
    ]

    fig, axes = plt.subplots(1, len(ENVS), figsize=(4.8 * len(ENVS), 4.3))
    for axis, env in zip(axes, ENVS):
        width = 0.8 / len(arms_a1)
        for idx, (label, locator, color) in enumerate(arms_a1):
            per_seed = [tail_metric(locator(env, seed) / "progress.csv") for seed in SEEDS]
            centre = statistics.fmean(per_seed)
            error = statistics.stdev(per_seed)
            axis.bar(idx * width, centre, width * 0.9, yerr=error, capsize=4, color=color, label=label)
            axis.plot([idx * width] * len(per_seed), per_seed, "o", markersize=4, color="black", alpha=0.65)
        axis.set_xticks([i * width for i in range(len(arms_a1))])
        axis.set_xticklabels([a[0] for a in arms_a1], rotation=22, ha="right", fontsize=8)
        axis.set_title(env)
        axis.set_ylabel("tail-10 training return")
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5)
    fig.suptitle("W6 A1: Fixing torch.no_grad() in adaptiveKL (same host as W3, mean +- std over 3 seeds)")
    fig.tight_layout()
    out_a1 = REPO / "figures" / "w6_klfix_c1.png"
    out_a1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_a1, dpi=150)
    plt.close(fig)

    # Figure 2: W6 A2 (norm_adv=false, K=1 vs K=10) + learning curves
    arms_a2 = [
        ("norm_adv=false, K=1", lambda env, seed: find_run(w6_root, env, seed, "clip0.2", label="nonorm-k1"), "#ff7f0e"),
        ("norm_adv=false, K=10", lambda env, seed: find_run(w6_root, env, seed, "clip0.2", label="nonorm-k10"), "#1f77b4"),
        ("W3 norm_adv=true, K=10", lambda env, seed: find_run(REPO, env, seed, "clip0.2", since="20261121"), "#9467bd"),
    ]
    fig, axes = plt.subplots(2, len(ENVS), figsize=(4.8 * len(ENVS), 7.6))
    for col, env in enumerate(ENVS):
        ax_bar = axes[0][col]
        width = 0.8 / len(arms_a2)
        for idx, (label, locator, color) in enumerate(arms_a2):
            per_seed = [tail_metric(locator(env, seed) / "progress.csv") for seed in SEEDS]
            centre = statistics.fmean(per_seed)
            error = statistics.stdev(per_seed)
            ax_bar.bar(idx * width, centre, width * 0.9, yerr=error, capsize=4, color=color, label=label)
            ax_bar.plot([idx * width] * len(per_seed), per_seed, "o", markersize=4, color="black", alpha=0.65)
        ax_bar.set_xticks([i * width for i in range(len(arms_a2))])
        ax_bar.set_xticklabels(["no-norm K=1", "no-norm K=10", "W3 norm K=10"], rotation=15, ha="right", fontsize=8)
        ax_bar.set_title(env)
        ax_bar.set_ylabel("tail-10 training return")
        ax_bar.grid(axis="y", alpha=0.3)

        ax_cur = axes[1][col]
        for label, locator, color in arms_a2[:2]:
            curves, steps = [], None
            for seed in SEEDS:
                steps, returns = read_series(locator(env, seed) / "progress.csv")
                curves.append(rolling(forward_fill(returns), WINDOW))
            mean_curve = [statistics.fmean(c[i] for c in curves) for i in range(len(steps))]
            low = [min(c[i] for c in curves) for i in range(len(steps))]
            high = [max(c[i] for c in curves) for i in range(len(steps))]
            ax_cur.plot(steps, mean_curve, label=label, color=color, linewidth=1.4)
            ax_cur.fill_between(steps, low, high, alpha=0.15, color=color)
        ax_cur.set_xlabel("environment steps")
        ax_cur.set_ylabel(f"episode return (rolling {WINDOW})")
        ax_cur.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7.5)
    axes[1][0].legend(fontsize=7.5)
    fig.suptitle("W6 A2: Isolating K from per-minibatch advantage normalization (--norm-adv false)")
    fig.tight_layout()
    out_a2 = REPO / "figures" / "w6_norm_adv_c2.png"
    fig.savefig(out_a2, dpi=150)
    plt.close(fig)

    # Figure 3: corrected three-arm comparison (W3 clip, W6 fixed KL, W3 noclip)
    arms_corrected = [
        ("clip 0.2", lambda env, seed: find_run(REPO, env, seed, "clip0.2", since="20261121"), "#1f77b4"),
        ("adaptive KL (fixed)", lambda env, seed: find_run(w6_root, env, seed, "adaptiveKL", label="klfix"), "#2ca02c"),
        ("no clip", lambda env, seed: find_run(REPO, env, seed, "noclip", since="20261121"), "#7f7f7f"),
    ]
    fig, axes = plt.subplots(1, len(ENVS), figsize=(4.8 * len(ENVS), 4.3))
    for axis, env in zip(axes, ENVS):
        width = 0.8 / len(arms_corrected)
        for idx, (label, locator, color) in enumerate(arms_corrected):
            per_seed = [tail_metric(locator(env, seed) / "progress.csv") for seed in SEEDS]
            centre = statistics.fmean(per_seed)
            error = statistics.stdev(per_seed)
            axis.bar(idx * width, centre, width * 0.9, yerr=error, capsize=4,
                     color=color, label=label)
            axis.plot([idx * width] * len(per_seed), per_seed, "o", markersize=4,
                      color="black", alpha=0.65)
        axis.set_xticks([i * width for i in range(len(arms_corrected))])
        axis.set_xticklabels([a[0] for a in arms_corrected], rotation=15, ha="right", fontsize=8)
        axis.set_title(env)
        axis.set_ylabel("tail-10 training return")
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5)
    fig.suptitle("W6 A1 corrected: clipping vs a differentiable adaptive KL (3 seeds, 1M steps)")
    fig.tight_layout()
    out_three = REPO / "figures" / "w6_klfix_three_arm.png"
    fig.savefig(out_three, dpi=150)
    plt.close(fig)

    # Figure 4: learning curves for clip 0.2 vs the corrected adaptive KL
    fig, axes = plt.subplots(1, len(ENVS), figsize=(4.8 * len(ENVS), 4.3))
    for axis, env in zip(axes, ENVS):
        for label, locator, color in arms_corrected[:2]:
            curves, steps = [], None
            for seed in SEEDS:
                steps, returns = read_series(locator(env, seed) / "progress.csv")
                curves.append(rolling(forward_fill(returns), WINDOW))
            mean_curve = [statistics.fmean(c[i] for c in curves) for i in range(len(steps))]
            low = [min(c[i] for c in curves) for i in range(len(steps))]
            high = [max(c[i] for c in curves) for i in range(len(steps))]
            axis.plot(steps, mean_curve, label=label, color=color, linewidth=1.4)
            axis.fill_between(steps, low, high, alpha=0.15, color=color)
        axis.set_title(env)
        axis.set_xlabel("environment steps")
        axis.set_ylabel(f"episode return (rolling {WINDOW})")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5)
    fig.suptitle("W6 A1 corrected: learning curves, mean and seed min/max band")
    fig.tight_layout()
    out_curves = REPO / "figures" / "w6_klfix_curves.png"
    fig.savefig(out_curves, dpi=150)
    plt.close(fig)

    print(f"written: {out_a1}")
    print(f"written: {out_a2}")
    print(f"written: {out_three}")
    print(f"written: {out_curves}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

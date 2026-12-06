#!/usr/bin/env python
"""Aggregate W6 controlled attribution runs (A1 & A2) into logs/w6_attribution_summary.json."""
import argparse
import json
from pathlib import Path
import re
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

from evidence import ENVS, SEEDS, collect, mean_diagnostics  # noqa: E402
from verify_runs import verify_run  # noqa: E402

BETA_RE = re.compile(r"\[kl-penalty\] update=(\d+) measured_kl=([0-9.eE+-]+) beta ([0-9.eE+-]+) -> ([0-9.eE+-]+)")


def parse_beta_trace(stdout_path):
    """Extract adaptive beta summary from a run's stdout.log."""
    events = []
    for line in stdout_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = BETA_RE.search(line)
        if match:
            events.append((int(match.group(1)), float(match.group(2)),
                           float(match.group(3)), float(match.group(4))))
    if not events:
        return {"changes": 0, "initial_beta": 1.0, "final_beta": 1.0,
                "min_beta": 1.0, "max_beta": 1.0}
    betas = [events[0][2]] + [item[3] for item in events]
    return {
        "changes": len(events),
        "initial_beta": events[0][2],
        "final_beta": events[-1][3],
        "min_beta": min(betas),
        "max_beta": max(betas),
    }


def arm_payload(row):
    return {
        "mean": row["mean"],
        "std": row["std"],
        "wall_time_s": row["wall_time_s"],
        "seeds": row["seeds"],
        "diagnostics": mean_diagnostics(row),
    }


def verify_w6_cross_run(configs):
    if not configs:
        return
    if len({c["threads"] for c in configs}) != 1:
        raise ValueError("W6 thread counts differ across runs")
    if any(c["packages"] != configs[0]["packages"] for c in configs):
        raise ValueError("W6 package versions differ across runs")
    if len({c["host"]["platform"] for c in configs}) != 1:
        raise ValueError("W6 runs span different platforms")
    for name in ("src/ppo_args.py", "src/ppo_continuous_action.py"):
        digests = {c.get("source_sha256", {}).get(name) for c in configs}
        if None in digests or len(digests) != 1:
            raise ValueError(f"W6 source_sha256 missing or inconsistent for {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "experiments" / "w6")
    parser.add_argument("--out", type=Path, default=REPO / "logs" / "w6_attribution_summary.json")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    out = args.out.resolve()

    problems = []
    all_configs = []

    def validating(run_path, run_root):
        cfg = verify_run(run_path, run_root)
        all_configs.append(cfg)
        return cfg

    # A1: fixed adaptiveKL (9 runs)
    a1_rows, a1_probs = collect(root, variant="adaptiveKL", label="klfix", validator=validating)
    problems.extend(a1_probs)
    a1_by_env = {row["env"]: arm_payload(row) for row in a1_rows}
    for env, payload in a1_by_env.items():
        for seed_item in payload["seeds"]:
            seed_item["beta"] = parse_beta_trace(root / "runs" / seed_item["run"] / "stdout.log")
        payload["final_betas"] = [s["beta"]["final_beta"] for s in payload["seeds"]]

    # A2: norm_adv=false K=1 vs K=10 (18 runs)
    a2_k1_rows, k1_probs = collect(root, variant="clip0.2", label="nonorm-k1", validator=validating)
    a2_k10_rows, k10_probs = collect(root, variant="clip0.2", label="nonorm-k10", validator=validating)
    problems.extend(k1_probs)
    problems.extend(k10_probs)
    a2_k1_env = {row["env"]: arm_payload(row) for row in a2_k1_rows}
    a2_k10_env = {row["env"]: arm_payload(row) for row in a2_k10_rows}

    if not problems:
        try:
            verify_w6_cross_run(all_configs)
            for cfg in all_configs:
                if cfg["label"] == "klfix":
                    if cfg["hyperparameters"]["surrogate"] != "kl-penalty":
                        raise ValueError(f"{cfg['run_id']}: expected kl-penalty")
                elif cfg["label"] in ("nonorm-k1", "nonorm-k10"):
                    if cfg["hyperparameters"]["norm_adv"] is not False:
                        raise ValueError(f"{cfg['run_id']}: expected norm_adv=False")
        except (OSError, ValueError, KeyError) as exc:
            problems.append(str(exc))

    # Load W3 same-host reference from logs/c1_summary.json
    c1_data = json.loads((REPO / "logs" / "c1_summary.json").read_text(encoding="utf-8"))
    w3_by_env = {}
    for row in c1_data["rows"]:
        w3_by_env.setdefault(row["env"], {})[row["variant"]] = row

    a1_comparison = []
    for env in ENVS:
        if env not in a1_by_env or env not in w3_by_env:
            continue
        fixed = a1_by_env[env]
        w3_clip = w3_by_env[env]["clip0.2"]
        w3_broken = w3_by_env[env]["adaptiveKL"]
        w3_noclip = w3_by_env[env]["noclip"]
        # Fetch W3 diagnostics from runs/ on the same host
        w3_kl_diags = collect(REPO, envs=(env,), variant="adaptiveKL", since="20261121")[0][0]
        w3_clip_diags = collect(REPO, envs=(env,), variant="clip0.2", since="20261121")[0][0]
        a1_comparison.append({
            "env": env,
            "w3_clip0.2": {"mean": w3_clip["mean"], "std": w3_clip["std"],
                           "diagnostics": mean_diagnostics(w3_clip_diags)},
            "w3_adaptiveKL_broken": {"mean": w3_broken["mean"], "std": w3_broken["std"],
                                     "diagnostics": mean_diagnostics(w3_kl_diags)},
            "w6_adaptiveKL_fixed": fixed,
            "w3_noclip": {"mean": w3_noclip["mean"], "std": w3_noclip["std"]},
            "checks": {
                "fixed_beats_broken": fixed["mean"] > w3_broken["mean"],
                "fixed_beats_noclip": fixed["mean"] > w3_noclip["mean"],
                "clip_beats_fixed": w3_clip["mean"] > fixed["mean"],
            },
        })

    a2_comparison = []
    paired_wins_total = 0
    for env in ENVS:
        if env not in a2_k1_env or env not in a2_k10_env:
            continue
        k1 = a2_k1_env[env]
        k10 = a2_k10_env[env]
        k1_seeds = {s["seed"]: s["tail_mean"] for s in k1["seeds"]}
        k10_seeds = {s["seed"]: s["tail_mean"] for s in k10["seeds"]}
        pair_wins = sum(k10_seeds[s] > k1_seeds[s] for s in SEEDS)
        paired_wins_total += pair_wins
        w3_clip = w3_by_env[env]["clip0.2"]
        delta = k10["mean"] - k1["mean"]
        a2_comparison.append({
            "env": env,
            "nonorm_k1": k1,
            "nonorm_k10": k10,
            "delta": delta,
            "ratio": (k10["mean"] / k1["mean"]) if k1["mean"] else float("nan"),
            "paired_k10_wins": pair_wins,
            "winner": "nonorm-k10" if delta > 0 else "nonorm-k1",
            "w3_norm_k10_ref": {"mean": w3_clip["mean"], "std": w3_clip["std"]},
        })

    try:
        ev_root = root.relative_to(REPO).as_posix()
    except ValueError:
        ev_root = root.as_posix()

    summary = {
        "metric": "mean raw training return over the last 10 finite update-boundary records of a run, then mean +- std over 3 seeds",
        "evidence_root": ev_root,
        "problems": problems,
        "complete": (not problems and len(a1_comparison) == len(ENVS) and len(a2_comparison) == len(ENVS)),
        "a1_klfix": {
            "rows": a1_comparison,
            "ordering_counts": {
                "fixed_beats_broken": sum(r["checks"]["fixed_beats_broken"] for r in a1_comparison),
                "fixed_beats_noclip": sum(r["checks"]["fixed_beats_noclip"] for r in a1_comparison),
                "clip_beats_fixed": sum(r["checks"]["clip_beats_fixed"] for r in a1_comparison),
            },
        },
        "a2_norm_adv": {
            "rows": a2_comparison,
            "k10_env_wins": sum(1 for r in a2_comparison if r["winner"] == "nonorm-k10"),
            "k10_paired_wins": paired_wins_total,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")

    print(f"W6 complete={summary['complete']}, problems={len(problems)}")
    for problem in problems:
        print("  PROBLEM", problem)
    print("\n=== A1: W3 vs W6 adaptiveKL (same Ryzen 7 5800H host) ===")
    print("| Env | W3 clip0.2 | W6 adaptiveKL (fixed) | W3 adaptiveKL (no_grad) | W3 noclip |")
    print("|---|---:|---:|---:|---:|")
    for r in a1_comparison:
        print(f"| {r['env']} | {r['w3_clip0.2']['mean']:.1f} +- {r['w3_clip0.2']['std']:.1f} | "
              f"{r['w6_adaptiveKL_fixed']['mean']:.1f} +- {r['w6_adaptiveKL_fixed']['std']:.1f} | "
              f"{r['w3_adaptiveKL_broken']['mean']:.1f} +- {r['w3_adaptiveKL_broken']['std']:.1f} | "
              f"{r['w3_noclip']['mean']:.1f} +- {r['w3_noclip']['std']:.1f} |")
    print("\n=== A2: --norm-adv false (K=1 vs K=10) ===")
    print("| Env | nonorm K=1 | nonorm K=10 | Delta | Ratio | Pairs |")
    print("|---|---:|---:|---:|---:|---|")
    for r in a2_comparison:
        print(f"| {r['env']} | {r['nonorm_k1']['mean']:.1f} +- {r['nonorm_k1']['std']:.1f} | "
              f"{r['nonorm_k10']['mean']:.1f} +- {r['nonorm_k10']['std']:.1f} | "
              f"{r['delta']:+.1f} | {r['ratio']:.2f}x | {r['paired_k10_wins']}/3 |")
    print(f"written: {out}")
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())

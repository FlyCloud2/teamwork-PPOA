#!/usr/bin/env python
"""Run the W6 controlled attribution experiments in an isolated evidence root.

Two controlled sets are supported on the same host (no trainer logic beyond the
W6 autograd fix on the ``kl-penalty`` path):

- **A1** (9 runs): ``adaptiveKL`` (``--label klfix``) across 3 envs x 3 seeds,
  rerunning C1's middle tier on the W3 host after fixing ``torch.no_grad()``.
- **A2** (18 runs): ``clip0.2`` with ``--norm-adv false`` and
  ``update_epochs`` in {1, 10} (``--label nonorm-k1`` / ``nonorm-k10``),
  disentangling K from per-minibatch advantage normalization.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

from evidence import ENVS, SEEDS, run_pattern  # noqa: E402
from run import atomic_json  # noqa: E402
from verify_runs import verify_run  # noqa: E402

STEPS = 1_000_000
PACKAGES = (("gymnasium", "0.29.1"), ("mujoco", "3.1.6"),
            ("numpy", "1.26.4"), ("torch", "2.4.1"))
TRAINER_SOURCES = ("src/ppo_args.py", "src/ppo_continuous_action.py")


def build_specs(part):
    """Return ordered list of cell dicts for ``part`` in {a1, a2, all}."""
    specs = []
    if part in ("a1", "all"):
        for env in ENVS:
            for seed in SEEDS:
                specs.append({
                    "part": "a1", "env": env, "seed": seed,
                    "variant": "adaptiveKL", "label": "klfix",
                    "update_epochs": 10, "norm_adv": True,
                })
    if part in ("a2", "all"):
        for epochs in (1, 10):
            for env in ENVS:
                for seed in SEEDS:
                    specs.append({
                        "part": "a2", "env": env, "seed": seed,
                        "variant": "clip0.2", "label": f"nonorm-k{epochs}",
                        "update_epochs": epochs, "norm_adv": False,
                    })
    return specs


def build_command(spec, root, threads):
    cmd = [
        sys.executable, str(REPO / "scripts" / "run.py"),
        "--env", spec["env"],
        "--seed", str(spec["seed"]),
        "--variant", spec["variant"],
        "--update-epochs", str(spec["update_epochs"]),
        "--norm-adv", "true" if spec["norm_adv"] else "false",
        "--total-timesteps", str(STEPS),
        "--cuda", "false",
        "--threads", str(threads),
        "--label", spec["label"],
        "--output-root", str(root),
    ]
    return cmd


def current_source_hashes():
    return {
        name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()
        for name in TRAINER_SOURCES
    }


def reuse_verdict(config, threads, platform_name, expected_hashes):
    """Return None if existing run matches host, packages, threads, and source hashes."""
    if config.get("threads") != threads:
        return f"recorded {config.get('threads')} threads, wanted {threads}"
    recorded_platform = (config.get("host") or {}).get("platform")
    if recorded_platform != platform_name:
        return f"produced on {recorded_platform!r}, this host is {platform_name!r}"
    for package, _ in PACKAGES:
        installed = (config.get("packages") or {}).get(package)
        current = md.version(package)
        if installed != current:
            return f"{package} {installed!r} recorded, {current!r} installed"
    recorded_hashes = config.get("source_sha256") or {}
    for name, digest in expected_hashes.items():
        if recorded_hashes.get(name) != digest:
            return f"{name} hash differs from current working tree"
    return None


def verify_w6_subset(root, specs, run_ids_by_key, expected_hashes):
    """Verify all runs in ``specs`` share host/packages/threads/sources and exact factors."""
    configs = []
    for spec in specs:
        key = (spec["part"], spec["env"], spec["seed"], spec["label"])
        rid = run_ids_by_key[key]
        cfg = verify_run(root / "runs" / rid, root)
        hp = cfg["hyperparameters"]
        if cfg["smoke"] or cfg["steps"] != STEPS:
            raise ValueError(f"{rid}: must be non-smoke {STEPS} steps")
        if cfg["variant"] != spec["variant"]:
            raise ValueError(f"{rid}: variant mismatch")
        if cfg.get("label") != spec["label"]:
            raise ValueError(f"{rid}: label mismatch")
        if hp["update_epochs"] != spec["update_epochs"]:
            raise ValueError(f"{rid}: update_epochs mismatch")
        if hp["norm_adv"] is not spec["norm_adv"]:
            raise ValueError(f"{rid}: norm_adv mismatch")
        for name, digest in expected_hashes.items():
            if cfg.get("source_sha256", {}).get(name) != digest:
                raise ValueError(f"{rid}: source hash mismatch for {name}")
        configs.append(cfg)
    if len({c["threads"] for c in configs}) != 1:
        raise ValueError("W6 thread counts differ")
    if any(c["packages"] != configs[0]["packages"] for c in configs):
        raise ValueError("W6 package versions differ")
    if len({c["host"]["platform"] for c in configs}) != 1:
        raise ValueError("W6 runs were produced on different platforms")
    if len({(c["host"].get("python"), c["host"].get("cpu_count")) for c in configs}) != 1:
        raise ValueError("W6 host python/cpu_count differ")
    return configs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("a1", "a2", "all"), default="all")
    parser.add_argument("--jobs", type=int, default=9, help="concurrent processes")
    parser.add_argument("--threads", type=int, default=1, help="OMP/MKL threads per process")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--output-root", type=Path, default=REPO / "experiments" / "w6")
    args = parser.parse_args(argv)

    specs = build_specs(args.part)
    if not 1 <= args.jobs <= len(specs):
        parser.error(f"--jobs must be between 1 and {len(specs)}")
    if args.threads <= 0:
        parser.error("--threads must be positive")

    root = args.output_root.resolve()
    platform_name = platform.platform()
    expected_hashes = current_source_hashes()

    reused, blocked, pending = {}, [], []
    for spec in specs:
        key = (spec["part"], spec["env"], spec["seed"], spec["label"])
        pattern = run_pattern(spec["env"], spec["seed"], spec["variant"], spec["label"])
        matches = sorted(p.name for p in (root / "runs").glob(pattern)) if (root / "runs").exists() else []
        if not matches:
            pending.append((key, spec, build_command(spec, root, args.threads)))
        elif len(matches) > 1:
            blocked.append((key, f"{len(matches)} candidate directories: {matches}"))
        else:
            rid = matches[0]
            try:
                cfg = verify_run(root / "runs" / rid, root)
            except (OSError, ValueError, KeyError) as exc:
                blocked.append((key, f"{rid} does not verify: {exc}"))
                continue
            reason = reuse_verdict(cfg, args.threads, platform_name, expected_hashes)
            if reason:
                blocked.append((key, f"{rid}: {reason}"))
            else:
                reused[key] = rid

    for key, reason in blocked:
        print(f"BLOCKED {key}: {reason}", file=sys.stderr)
    if blocked:
        return 1

    if args.dry_run:
        print(json.dumps({
            "part": args.part,
            "total_cells": len(specs),
            "reused": sorted(reused.values()),
            "pending": len(pending),
            "commands": [cmd for _, _, cmd in pending],
        }, indent=2))
        return 0

    if not args.verify_existing:
        for package, version in PACKAGES:
            if md.version(package).split("+")[0] != version:
                parser.error(f"{package} must be {version}")

    before = {p.name for p in (root / "runs").iterdir()} if (root / "runs").exists() else set()
    started = time.monotonic()
    if pending and not args.verify_existing:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            codes = list(pool.map(lambda item: subprocess.call(item[2], cwd=REPO), pending))
        if any(codes):
            print(f"W6 run failed: exit codes {codes}; inspect {root / 'runs'}/*/stdout.log", file=sys.stderr)
            return 1
    elapsed = time.monotonic() - started

    run_ids_by_key = dict(reused)
    launched = []
    for key, spec, _ in pending:
        pattern = run_pattern(spec["env"], spec["seed"], spec["variant"], spec["label"])
        matches = sorted(p.name for p in (root / "runs").glob(pattern))
        if len(matches) != 1:
            print(f"Missing or ambiguous run after launch for {key}: {matches}", file=sys.stderr)
            return 1
        run_ids_by_key[key] = matches[0]
        if matches[0] not in before:
            launched.append(matches[0])

    verify_w6_subset(root, specs, run_ids_by_key, expected_hashes)

    manifest_path = root / "logs" / "w6_attribution.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_manifest = {}
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    a1_ids = sorted(rid for (part, _, _, _), rid in run_ids_by_key.items() if part == "a1")
    a2_ids = sorted(rid for (part, _, _, _), rid in run_ids_by_key.items() if part == "a2")
    if args.part == "a2" and existing_manifest.get("a1_run_ids"):
        a1_ids = existing_manifest["a1_run_ids"]
    if args.part == "a1" and existing_manifest.get("a2_run_ids"):
        a2_ids = existing_manifest["a2_run_ids"]

    payload = {
        "updated": dt.datetime.now().isoformat(timespec="seconds"),
        "a1_run_ids": a1_ids,
        "a2_run_ids": a2_ids,
        "steps_per_run": STEPS,
        "threads_per_run": args.threads,
        "jobs": args.jobs,
        "last_part": args.part,
        "reused_count": len(reused),
        "launched_count": len(launched),
        "last_wall_time_s": None if args.verify_existing else round(elapsed, 1),
        "status": "verified" if (len(a1_ids) == 9 and len(a2_ids) == 18) else "partial",
    }
    atomic_json(manifest_path, payload)
    print(f"W6 ({args.part}) verified: {len(specs)} cells ({len(reused)} reused, {len(launched)} launched), "
          f"{elapsed / 60:.1f} min -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

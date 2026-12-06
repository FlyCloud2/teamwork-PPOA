"""Regression tests for configuration, exact budgets and evidence integrity."""
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
import run
from ppo_args import parse_args
from verify_runs import verify_run


class ArgumentTests(unittest.TestCase):
    def test_shared_defaults_and_explicit_forwarding(self):
        args = run.parse_runner_args(["--env", "Hopper-v4", "--update-epochs", "3", "--gamma", "0.9",
                                      "--anneal-lr", "false", "--hidden-sizes", "32", "16", "--adam-eps", "0.0001"])
        cmd, hp = run.child_command(args, Path("output"))
        child = parse_args(cmd[3:])
        for key, value in hp.items():
            self.assertEqual(getattr(child, key), value, key)
        self.assertEqual(child.env_id, "Hopper-v4")
        self.assertFalse(child.anneal_lr)
        self.assertEqual(child.num_updates, 489)
        self.assertEqual(child.hidden_sizes, [32, 16])

    def test_invalid_parameters_fail_before_creating_artifacts(self):
        cases = [["--threads", "0"], ["--num-steps", "0"], ["--num-minibatches", "31"],
                 ["--num-envs", "3"], ["--total-timesteps", "1"], ["--gamma", "nan"],
                 ["--learning-rate", "inf"], ["--variant", "no-such-variant"],
                 ["--clip-coef", "0.1"], ["--cuda", "garbage"]]
        for case in cases:
            with self.subTest(case=case), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse_runner_args(case)

    def test_adaptive_kl_variant_switches_only_the_surrogate(self):
        # [REPRO] W3：adaptiveKL 从「一律拒绝」变成可用。它只应改动代理目标相关的三项，
        # 其他超参必须与 clip0.2 完全一致，否则 C1 的对照就不止变了一个因素。
        adaptive = run.parse_runner_args(["--variant", "adaptiveKL"])
        clipped = run.parse_runner_args(["--variant", "clip0.2"])
        self.assertEqual(adaptive.surrogate, "kl-penalty")
        self.assertEqual(adaptive.kl_coef, 1.0)
        self.assertEqual(adaptive.kl_target, 0.01)
        self.assertIsNone(adaptive.target_kl)
        self.assertEqual(adaptive.clip_coef, clipped.clip_coef)
        for key in ("num_steps", "num_minibatches", "update_epochs", "learning_rate",
                    "gamma", "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm",
                    "hidden_sizes", "activation", "adam_eps", "num_envs",
                    "total_timesteps", "clip_vloss", "norm_adv", "anneal_lr"):
            self.assertEqual(getattr(adaptive, key), getattr(clipped, key), key)

    def test_capped_adaptive_kl_bounds_beta_only(self):
        # [REPRO] W3：受控对照只改 beta 上界，其他一切与字面版一致。
        capped = run.parse_runner_args(["--variant", "adaptiveKL-capped"])
        literal = run.parse_runner_args(["--variant", "adaptiveKL"])
        self.assertEqual(capped.surrogate, "kl-penalty")
        self.assertEqual(capped.kl_coef_max, 100.0)   # 1 / d_targ
        self.assertEqual(literal.kl_coef_max, 1e300)  # effectively unbounded
        for key in ("kl_coef", "kl_target", "clip_coef", "update_epochs", "learning_rate",
                    "num_steps", "num_minibatches", "gamma", "gae_lambda", "seed",
                    "total_timesteps", "num_envs"):
            self.assertEqual(getattr(capped, key), getattr(literal, key), key)

    def test_noclip_still_uses_the_clipped_surrogate_path(self):
        args = run.parse_runner_args(["--variant", "noclip"])
        self.assertEqual(args.surrogate, "clip")

    def test_dry_run_creates_nothing(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.main(["--dry-run", "--output-root", directory]), 0)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_smoke_exact_budget(self):
        args = run.parse_runner_args(["--smoke"])
        self.assertEqual(args.total_timesteps, 20_000)
        self.assertEqual(args.num_updates, 10)


class EvidenceTests(unittest.TestCase):
    def test_git_metadata_decodes_utf8_paths_on_windows(self):
        # Git emits UTF-8 paths even when Windows' default encoding is GBK.
        command = "import sys; sys.stdout.buffer.write(bytes.fromhex('e6a18ce99da2'))"
        with patch.object(run.shutil, "which", return_value=sys.executable):
            self.assertEqual(run.git("-c", command), "桌面")

    def test_index_updates_without_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run.update_index({"run_id": "a", "status": "running"}, root)
            run.update_index({"run_id": "b", "status": "failed"}, root)
            run.update_index({"run_id": "a", "status": "completed"}, root)
            with (root / "logs/runs.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["status"], "completed")

    def test_concurrent_index_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            code = "import sys; from pathlib import Path; sys.path.insert(0, 'scripts'); from run import update_index; update_index({'run_id':sys.argv[2], 'status':'completed'}, Path(sys.argv[1]))"
            children = [subprocess.Popen([sys.executable, "-c", code, directory, str(i)], cwd=REPO) for i in range(8)]
            self.assertEqual([child.wait() for child in children], [0] * 8)
            with (Path(directory) / "logs/runs.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 8)

    def test_truncated_and_nonfinite_progress_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.csv"
            fields = ["global_step", "policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac", "learning_rate", "wall_time_s"]
            hp = {"batch_size": 64, "total_timesteps": 96}
            def write(steps, loss="1"):
                with path.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    for step in steps:
                        writer.writerow(dict.fromkeys(fields, loss) | {"global_step": step})
            write([64])
            with self.assertRaises(ValueError):
                run.inspect_progress(path, hp)
            write([64, 96], "nan")
            with self.assertRaises(ValueError):
                run.inspect_progress(path, hp)
            write([64, 96])
            self.assertEqual(run.inspect_progress(path, hp), {"actual_steps": 96, "updates": 2})

    def test_real_training_handles_partial_rollout_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(REPO / "scripts/run.py"), "--total-timesteps", "160",
                       "--num-steps", "64", "--num-minibatches", "4", "--update-epochs", "1",
                       "--threads", "1", "--output-root", directory]
            result = subprocess.run(command, cwd=REPO, capture_output=True, text=True, errors="replace")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            path = next((Path(directory) / "runs").iterdir())
            config = verify_run(path, Path(directory))
            self.assertEqual(config["actual_steps"], 160)
            self.assertEqual(config["updates"], 3)
            self.assertEqual(config["hyperparameters"]["update_epochs"], 1)
            config["hyperparameters"]["batch_size"] = 65
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch size"):
                verify_run(path, Path(directory))

    def test_real_vector_training_with_partial_rollout(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, str(REPO / "scripts/run.py"), "--env", "Hopper-v4",
                                     "--num-envs", "2", "--total-timesteps", "160", "--num-steps", "32",
                                     "--num-minibatches", "4", "--update-epochs", "1", "--threads", "1",
                                     "--output-root", directory], cwd=REPO, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            path = next((Path(directory) / "runs").iterdir())
            config = verify_run(path, Path(directory))
            self.assertEqual(config["actual_steps"], 160)
            self.assertEqual(config["updates"], 3)

    def test_failed_child_is_indexed(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, str(REPO / "scripts/run.py"), "--env", "NoSuchEnvironment-v0",
                                     "--output-root", directory], cwd=REPO, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            path = next((Path(directory) / "runs").iterdir())
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["status"], "failed")
            with (Path(directory) / "logs/runs.csv").open() as handle:
                self.assertEqual(next(csv.DictReader(handle))["status"], "failed")

    def test_kl_penalty_backpropagates_beta_gradient(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(**__import__("os").environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            kl_values = {}
            for beta in ("1.0", "100.0"):
                csv_path = root / f"beta_{beta}" / "progress.csv"
                tb_path = root / f"beta_{beta}" / "tb"
                result = subprocess.run(
                    [
                        sys.executable, str(REPO / "src/ppo_continuous_action.py"),
                        "--env-id", "HalfCheetah-v4", "--seed", "0",
                        "--total-timesteps", "128", "--num-steps", "64",
                        "--num-minibatches", "4", "--update-epochs", "3",
                        "--surrogate", "kl-penalty", "--kl-coef", beta,
                        "--kl-target", "0.01", "--csv-out", str(csv_path),
                        "--tb-out", str(tb_path),
                    ],
                    cwd=REPO, env=env, capture_output=True, text=True, errors="replace",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                with csv_path.open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                kl_values[beta] = (float(rows[-1]["policy_loss"]), float(rows[-1]["approx_kl"]))
            self.assertNotEqual(kl_values["1.0"], kl_values["100.0"])


if __name__ == "__main__":
    unittest.main()

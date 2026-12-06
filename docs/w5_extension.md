# W5：K 单因子扫描（实测结果）

**一句话结论：**在每次 100 万环境步、每档 3 个种子的本次扫描中，各环境均值最高的设置为HalfCheetah-v4 为 K=10、Hopper-v4 为 K=20、Walker2d-v4 为 K=10；K=20 在 1/3 个环境均值、5/9 个同种子对上超过 K=10，现有证据不足以确定普遍最优的 K。

本页由 `scripts/report_kscan.py` 从通过验收的运行记录生成。
原定 12/01 的执行延至 12/05；本机与 W4 不同，因此完整重跑 36 次。
机器变化、指标口径和解释限制见 [偏差表](deviations.md)。

证据：[验收清单](../experiments/w5/logs/w5_extension.json)、[运行索引](../experiments/w5/logs/runs.csv)、[环境快照](../experiments/w5/env.txt)。

平台：`Windows-10-10.0.26300-SP0`；Python `3.10.22`；每进程 `1` 线程；包版本：`{"gymnasium": "0.29.1", "mujoco": "3.1.6", "numpy": "1.26.4", "tensorboard": "2.17.1", "torch": "2.4.1"}`。

## 结果

We vary only `update_epochs` over K ∈ {1, 3, 10, 20}: three tasks ×
three seeds × four settings, 36 runs of exactly 1,000,000 steps each.
The W5 host differs from W4 in OS build and PyTorch build, so all four
arms were trained afresh in an isolated evidence root; no W4 run is
mixed into this comparison. All 36 runs share training-source hashes,
hyperparameters other than K, package versions and thread count.

**Conclusion (descriptive):** the highest mean returns in this scan are HalfCheetah-v4: K = 10; Hopper-v4: K = 20; Walker2d-v4: K = 10; K = 20 exceeds K = 10 in 1/3 task means and 5/9 paired seeds, so the sweep does not establish a universal optimal K.

**Table 6.** Mean ± sample std over seeds 0/1/2. Each seed score is the
mean of the last 10 finite update-boundary training-return records.
These records can repeat an episode return; they are not 10 independent
episodes and are not evaluation scores.

| Task | K = 1 | K = 3 | K = 10 | K = 20 | Best mean |
|---|---:|---:|---:|---:|---|
| HalfCheetah-v4 | 772.7 ± 32.2 | 1400.5 ± 552.3 | 2247.8 ± 1411.8 | 1682.0 ± 326.2 | K = 10 |
| Hopper-v4 | 1282.8 ± 156.8 | 1470.6 ± 349.2 | 1775.4 ± 389.7 | 2039.1 ± 168.7 | K = 20 |
| Walker2d-v4 | 1046.2 ± 436.0 | 2849.2 ± 33.5 | 3688.0 ± 856.6 | 2002.3 ± 1613.9 | K = 10 |

![Figure 6: W5 K sweep](../figures/w5_kscan_epochs.png)

**Figure 6.** Tail-10 training returns; error bars are one sample std,
dots are individual seeds. Comparisons use equal environment steps,
not equal compute budgets.

![Figure 7: W5 learning curves](../figures/w5_kscan_curves.png)

**Figure 7.** Rolling 20-update mean; line is the across-seed mean,
band is the seed min/max, not a confidence interval.

**Table 7.** K = 20 versus K = 10 on the W5 host.

| Task | Return change | Same-seed wins (K20) | Wall-time ratio (K20/K10) |
|---|---:|---:|---:|
| HalfCheetah-v4 | -25.2% | 2/3 | 1.69× |
| Hopper-v4 | +14.9% | 3/3 | 1.41× |
| Walker2d-v4 | -45.7% | 0/3 | 1.20× |

K20 improves the task mean over K10 on: Hopper-v4; it reduces it on: HalfCheetah-v4, Walker2d-v4.
K = 20 raises `clipfrac` to 10%–30% and collapses entropy to negative
values on all three tasks (-10.3, -2.2, -4.6).
These are observed orderings with only three seeds, not significance
claims. The configured K = 10 default (recorded from paper Table 3)
is a reference point, not an asserted optimum. More epochs also repeat
per-minibatch advantage normalization; §3.6 isolates that effect from
repeated optimizer steps, and this experiment does not isolate repeated
steps themselves. Concurrent scheduling affects wall time, and this
accepted sweep spans multiple execution windows after interruptions.
The cost ratios are descriptive, not controlled compute comparisons or
hardware benchmarks.

## 末 50 次更新诊断量

先对各 run 的末 50 次更新取均值，再对三个种子取均值。

| Environment | K | clipfrac | approx_kl | entropy | explained variance | Wall min/run |
|---|---:|---:|---:|---:|---:|---:|
| HalfCheetah-v4 | 1 | 0.000000 | 0.000068 | 7.878 | 0.601 | 26.00 |
| HalfCheetah-v4 | 3 | 0.001229 | 0.001255 | 6.604 | 0.337 | 43.94 |
| HalfCheetah-v4 | 10 | 0.056036 | 0.007246 | 2.234 | 0.270 | 49.34 |
| HalfCheetah-v4 | 20 | 0.302777 | 0.034123 | -10.269 | 0.527 | 83.16 |
| Hopper-v4 | 1 | 0.000000 | 0.000037 | 3.904 | 0.975 | 48.18 |
| Hopper-v4 | 3 | 0.001261 | 0.001173 | 2.966 | 0.969 | 58.32 |
| Hopper-v4 | 10 | 0.030398 | 0.004769 | 1.761 | 0.919 | 58.26 |
| Hopper-v4 | 20 | 0.104498 | 0.010472 | -2.157 | 0.905 | 82.10 |
| Walker2d-v4 | 1 | 0.000000 | 0.000060 | 7.890 | 0.928 | 39.24 |
| Walker2d-v4 | 3 | 0.000546 | 0.000849 | 6.692 | 0.856 | 41.93 |
| Walker2d-v4 | 10 | 0.046449 | 0.006789 | 3.156 | 0.731 | 51.13 |
| Walker2d-v4 | 20 | 0.178934 | 0.017292 | -4.640 | 0.837 | 61.43 |

## 逐种子结果与溯源

| Environment | K | Seed | Tail-10 return | Run |
|---|---:|---:|---:|---|
| HalfCheetah-v4 | 1 | 0 | 793.8444 | [20261205-003059-358848_HalfCheetah-v4_seed0_clip0.2_k1_full](../experiments/w5/runs/20261205-003059-358848_HalfCheetah-v4_seed0_clip0.2_k1_full/progress.csv) |
| HalfCheetah-v4 | 1 | 1 | 735.6729 | [20261205-003059-397805_HalfCheetah-v4_seed1_clip0.2_k1_full](../experiments/w5/runs/20261205-003059-397805_HalfCheetah-v4_seed1_clip0.2_k1_full/progress.csv) |
| HalfCheetah-v4 | 1 | 2 | 788.5356 | [20261205-003059-397805_HalfCheetah-v4_seed2_clip0.2_k1_full](../experiments/w5/runs/20261205-003059-397805_HalfCheetah-v4_seed2_clip0.2_k1_full/progress.csv) |
| HalfCheetah-v4 | 3 | 0 | 1093.7058 | [20261205-003059-496183_HalfCheetah-v4_seed0_clip0.2_k3_full](../experiments/w5/runs/20261205-003059-496183_HalfCheetah-v4_seed0_clip0.2_k3_full/progress.csv) |
| HalfCheetah-v4 | 3 | 1 | 1069.7576 | [20261205-003059-495187_HalfCheetah-v4_seed1_clip0.2_k3_full](../experiments/w5/runs/20261205-003059-495187_HalfCheetah-v4_seed1_clip0.2_k3_full/progress.csv) |
| HalfCheetah-v4 | 3 | 2 | 2038.1084 | [20261205-005653-950963_HalfCheetah-v4_seed2_clip0.2_k3_full](../experiments/w5/runs/20261205-005653-950963_HalfCheetah-v4_seed2_clip0.2_k3_full/progress.csv) |
| HalfCheetah-v4 | 10 | 0 | 1421.1636 | [20261205-003059-409807_HalfCheetah-v4_seed0_clip0.2_k10_full](../experiments/w5/runs/20261205-003059-409807_HalfCheetah-v4_seed0_clip0.2_k10_full/progress.csv) |
| HalfCheetah-v4 | 10 | 1 | 1444.2970 | [20261205-003059-478182_HalfCheetah-v4_seed1_clip0.2_k10_full](../experiments/w5/runs/20261205-003059-478182_HalfCheetah-v4_seed1_clip0.2_k10_full/progress.csv) |
| HalfCheetah-v4 | 10 | 2 | 3878.0437 | [20261205-071826-467793_HalfCheetah-v4_seed2_clip0.2_k10_full](../experiments/w5/runs/20261205-071826-467793_HalfCheetah-v4_seed2_clip0.2_k10_full/progress.csv) |
| HalfCheetah-v4 | 20 | 0 | 1870.3146 | [20261205-003059-438184_HalfCheetah-v4_seed0_clip0.2_k20_full](../experiments/w5/runs/20261205-003059-438184_HalfCheetah-v4_seed0_clip0.2_k20_full/progress.csv) |
| HalfCheetah-v4 | 20 | 1 | 1870.3743 | [20261205-003059-458181_HalfCheetah-v4_seed1_clip0.2_k20_full](../experiments/w5/runs/20261205-003059-458181_HalfCheetah-v4_seed1_clip0.2_k20_full/progress.csv) |
| HalfCheetah-v4 | 20 | 2 | 1305.2715 | [20261205-162008-245700_HalfCheetah-v4_seed2_clip0.2_k20_full](../experiments/w5/runs/20261205-162008-245700_HalfCheetah-v4_seed2_clip0.2_k20_full/progress.csv) |
| Hopper-v4 | 1 | 0 | 1455.7857 | [20261205-010029-202823_Hopper-v4_seed0_clip0.2_k1_full](../experiments/w5/runs/20261205-010029-202823_Hopper-v4_seed0_clip0.2_k1_full/progress.csv) |
| Hopper-v4 | 1 | 1 | 1242.7959 | [20261205-071826-647979_Hopper-v4_seed1_clip0.2_k1_full](../experiments/w5/runs/20261205-071826-647979_Hopper-v4_seed1_clip0.2_k1_full/progress.csv) |
| Hopper-v4 | 1 | 2 | 1149.8956 | [20261205-071826-659977_Hopper-v4_seed2_clip0.2_k1_full](../experiments/w5/runs/20261205-071826-659977_Hopper-v4_seed2_clip0.2_k1_full/progress.csv) |
| Hopper-v4 | 3 | 0 | 1067.8460 | [20261205-010052-259969_Hopper-v4_seed0_clip0.2_k3_full](../experiments/w5/runs/20261205-010052-259969_Hopper-v4_seed0_clip0.2_k3_full/progress.csv) |
| Hopper-v4 | 3 | 1 | 1653.6044 | [20261205-071826-651975_Hopper-v4_seed1_clip0.2_k3_full](../experiments/w5/runs/20261205-071826-651975_Hopper-v4_seed1_clip0.2_k3_full/progress.csv) |
| Hopper-v4 | 3 | 2 | 1690.2441 | [20261205-162008-256702_Hopper-v4_seed2_clip0.2_k3_full](../experiments/w5/runs/20261205-162008-256702_Hopper-v4_seed2_clip0.2_k3_full/progress.csv) |
| Hopper-v4 | 10 | 0 | 2159.5015 | [20261205-071826-381463_Hopper-v4_seed0_clip0.2_k10_full](../experiments/w5/runs/20261205-071826-381463_Hopper-v4_seed0_clip0.2_k10_full/progress.csv) |
| Hopper-v4 | 10 | 1 | 1380.4238 | [20261205-071826-700688_Hopper-v4_seed1_clip0.2_k10_full](../experiments/w5/runs/20261205-071826-700688_Hopper-v4_seed1_clip0.2_k10_full/progress.csv) |
| Hopper-v4 | 10 | 2 | 1786.1690 | [20261205-162008-364619_Hopper-v4_seed2_clip0.2_k10_full](../experiments/w5/runs/20261205-162008-364619_Hopper-v4_seed2_clip0.2_k10_full/progress.csv) |
| Hopper-v4 | 20 | 0 | 2170.3477 | [20261205-162008-205777_Hopper-v4_seed0_clip0.2_k20_full](../experiments/w5/runs/20261205-162008-205777_Hopper-v4_seed0_clip0.2_k20_full/progress.csv) |
| Hopper-v4 | 20 | 1 | 2098.0761 | [20261205-162008-207779_Hopper-v4_seed1_clip0.2_k20_full](../experiments/w5/runs/20261205-162008-207779_Hopper-v4_seed1_clip0.2_k20_full/progress.csv) |
| Hopper-v4 | 20 | 2 | 1848.7827 | [20261205-162008-323342_Hopper-v4_seed2_clip0.2_k20_full](../experiments/w5/runs/20261205-162008-323342_Hopper-v4_seed2_clip0.2_k20_full/progress.csv) |
| Walker2d-v4 | 1 | 0 | 575.8561 | [20261205-162008-365618_Walker2d-v4_seed0_clip0.2_k1_full](../experiments/w5/runs/20261205-162008-365618_Walker2d-v4_seed0_clip0.2_k1_full/progress.csv) |
| Walker2d-v4 | 1 | 1 | 1436.7549 | [20261205-171243-224441_Walker2d-v4_seed1_clip0.2_k1_full](../experiments/w5/runs/20261205-171243-224441_Walker2d-v4_seed1_clip0.2_k1_full/progress.csv) |
| Walker2d-v4 | 1 | 2 | 1126.0156 | [20261205-173935-235871_Walker2d-v4_seed2_clip0.2_k1_full](../experiments/w5/runs/20261205-173935-235871_Walker2d-v4_seed2_clip0.2_k1_full/progress.csv) |
| Walker2d-v4 | 3 | 0 | 2866.9180 | [20261205-162008-323342_Walker2d-v4_seed0_clip0.2_k3_full](../experiments/w5/runs/20261205-162008-323342_Walker2d-v4_seed0_clip0.2_k3_full/progress.csv) |
| Walker2d-v4 | 3 | 1 | 2810.5598 | [20261205-171245-857628_Walker2d-v4_seed1_clip0.2_k3_full](../experiments/w5/runs/20261205-171245-857628_Walker2d-v4_seed1_clip0.2_k3_full/progress.csv) |
| Walker2d-v4 | 3 | 2 | 2870.2644 | [20261205-174208-915236_Walker2d-v4_seed2_clip0.2_k3_full](../experiments/w5/runs/20261205-174208-915236_Walker2d-v4_seed2_clip0.2_k3_full/progress.csv) |
| Walker2d-v4 | 10 | 0 | 2775.8119 | [20261205-162008-376619_Walker2d-v4_seed0_clip0.2_k10_full](../experiments/w5/runs/20261205-162008-376619_Walker2d-v4_seed0_clip0.2_k10_full/progress.csv) |
| Walker2d-v4 | 10 | 1 | 3813.1350 | [20261205-172430-160445_Walker2d-v4_seed1_clip0.2_k10_full](../experiments/w5/runs/20261205-172430-160445_Walker2d-v4_seed1_clip0.2_k10_full/progress.csv) |
| Walker2d-v4 | 10 | 2 | 4475.1935 | [20261205-174217-700859_Walker2d-v4_seed2_clip0.2_k10_full](../experiments/w5/runs/20261205-174217-700859_Walker2d-v4_seed2_clip0.2_k10_full/progress.csv) |
| Walker2d-v4 | 20 | 0 | 1544.6848 | [20261205-170920-917151_Walker2d-v4_seed0_clip0.2_k20_full](../experiments/w5/runs/20261205-170920-917151_Walker2d-v4_seed0_clip0.2_k20_full/progress.csv) |
| Walker2d-v4 | 20 | 1 | 3795.5618 | [20261205-172440-369600_Walker2d-v4_seed1_clip0.2_k20_full](../experiments/w5/runs/20261205-172440-369600_Walker2d-v4_seed1_clip0.2_k20_full/progress.csv) |
| Walker2d-v4 | 20 | 2 | 666.6066 | [20261205-174220-291923_Walker2d-v4_seed2_clip0.2_k20_full](../experiments/w5/runs/20261205-174220-291923_Walker2d-v4_seed2_clip0.2_k20_full/progress.csv) |

## 重建

```powershell
python scripts/verify_runs.py --kscan --root "experiments/w5"
python scripts/make_all.py --kscan-root "experiments/w5"
```

训练器未因 W5 改动。训练由本机 MuJoCo/PyTorch 实际执行；文字与工具由 AI 辅助生成，人工复核待完成。

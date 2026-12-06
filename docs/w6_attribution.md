# W6：受控差异归因（2026-12-06）

本文件所有实测数值均由 [`scripts/summarize_w6.py`](../scripts/summarize_w6.py) 从 `experiments/w6/runs/*/progress.csv` 与 `runs/*/progress.csv` 自动聚合写入 [`logs/w6_attribution_summary.json`](../logs/w6_attribution_summary.json)，不手填数字。

**运行环境**：与 W3 同一台主机（Ryzen 7 5800H，16 逻辑核，15.9 GiB，`Windows-10-10.0.26100-SP0`，Python `3.10.21`，PyTorch `2.4.1+cpu`，Gymnasium `0.29.1`，MuJoCo `3.1.6`，每进程 1 OMP/MKL 线程，9 并发），环境快照见 [`experiments/w6/env.txt`](../experiments/w6/env.txt)，验收清单见 [`experiments/w6/logs/w6_attribution.json`](../experiments/w6/logs/w6_attribution.json)。全部 27 次（A1 9 次 + A2 18 次）1,000,000 步训练均 `completed`（489 次更新，`rc=0`）。

---

## 第一部分（A1）：定位并修复 W3 `adaptiveKL` 退化的真正根因

### 1.1 根因定位（修正 W3 的推断）

W3（[`docs/w3_c1.md`](w3_c1.md) §3）曾观察到 `adaptiveKL`、`adaptiveKL-capped`（$\beta \le 100$）、`adaptiveKL-tight`（$\beta \le 1$）三组实验跑出除 `wall_time_s` 外逐行相同的 `progress.csv`，当时推断“$\beta \cdot \text{KL}$ 梯度过大被 `clip_grad_norm_(0.5)` 压成只降 KL”。

W6 代码级复查推翻了上述推断，定位到真实的代码缺陷：
- 在 [`src/ppo_continuous_action.py`](../src/ppo_continuous_action.py) W3 版本中，`approx_kl = ((ratio - 1) - logratio).mean()` 位于 `with torch.no_grad():` 代码块内；
- 因此总损失 `loss = loss + kl_coef * approx_kl` 加入的惩罚项**没有梯度（detached）**——$\beta \cdot \text{KL}$ 对策略网络参数的梯度恒为 `0`，无论 $\beta$ 是 `1`、`100` 还是 `1e150`，优化器更新都完全相同，策略退化为近乎无约束更新（W3 实测末 50 次更新 `approx_kl` 高达 `2.97–3.60`、`clipfrac` 高达 `81.2%–82.9%`）。

W6 仅在 `args.surrogate == "kl-penalty"` 分支内重新以可微方式计算同一 k3 KL 估计 `kl_penalty = ((ratio - 1) - logratio).mean()` 并加回总损失（见 [`MODIFICATIONS.md`](../MODIFICATIONS.md)）；`clip` 分支保持零改动。新增回归测试 `test_kl_penalty_backpropagates_beta_gradient`（见 [`tests/test_pipeline.py`](../tests/test_pipeline.py)）验证 $\beta = 1.0$ 与 $\beta = 100.0$ 产生不同的优化轨迹。

### 1.2 同主机对照结果（W3 vs W6 修复版，3 环境 × 3 种子）

指标口径与 W3/W4/W5 一致：每 run 末 10 个有限更新边界训练回报记录均值，跨种子 0/1/2 报告 mean ± std（非评估分数）。

| 环境 | W3 `clip0.2` | W6 `adaptiveKL`（修复后） | W3 `adaptiveKL`（`no_grad` 缺陷） | W3 `noclip` | 修复后提升（vs W3 KL） |
|---|---:|---:|---:|---:|---:|
| HalfCheetah-v4 | **1945.0 ± 1006.1** | 1790.5 ± 875.3 | 596.2 ± 109.8 | 375.0 ± 422.4 | **3.00×**（+1194.2） |
| Hopper-v4 | 1430.7 ± 726.3 | **2689.3 ± 701.6** | 479.6 ± 327.4 | 355.4 ± 451.0 | **5.61×**（+2209.7） |
| Walker2d-v4 | 2297.5 ± 718.5 | **3139.1 ± 238.9** | 209.8 ± 181.2 | 261.9 ± 227.0 | **14.96×**（+2929.4） |

### 1.3 机制诊断证据（末 50 次更新均值与 $\beta$ 轨迹）

| 环境 | 指标 | W3 `adaptiveKL`（缺陷版） | W6 `adaptiveKL`（修复版） | W3 `clip0.2`（对照） |
|---|---|---:|---:|---:|
| HalfCheetah-v4 | `approx_kl` / `clipfrac` | 3.6027 / 0.823 | 0.0164 / 0.078 | 0.0075 / 0.060 |
| Hopper-v4 | `approx_kl` / `clipfrac` | 3.0293 / 0.812 | 0.0127 / 0.048 | 0.0052 / 0.033 |
| Walker2d-v4 | `approx_kl` / `clipfrac` | 2.9726 / 0.829 | 0.0171 / 0.064 | 0.0066 / 0.045 |

- 修复后所有 9 个 run 的末 50 次更新 `approx_kl` 从 `2.97–3.60` 降至 `0.0127–0.0171`（紧贴 $d_{\text{targ}} = 0.01$ 量级），`clipfrac` 从 ~82% 降至 `4.8%–7.8%`；
- 从 `stdout.log` 解析的 $\beta$ 轨迹：每个 run 经历 `137–212` 次自适应调整，$\beta$ 全程稳定在 `[0.0, 2.0]` 之间（随学习率线性退火到末期自然衰减至 `0.0`），彻底消除了 W3 中 $\beta$ 滚到 `1e150` 的现象。

### 1.4 对论文 Table 1 主张的更新裁决

| 子主张 | W3 裁决 | W6 修复后实测（3 环境） | 更新后的解释 |
|---|---|---|---|
| 修复后 `adaptiveKL` > W3 缺陷版 | — | **3/3 环境、9/9 种子**成立（+200%～+1396%） | **实证确认**：W3 退化的直接根因是 `torch.no_grad()`，而非梯度裁剪压制 |
| `adaptiveKL` > `noclip` | 2/3（Walker2d 反向，整体无法判定） | **3/3 环境成立**（1790.5 vs 375.0；2689.3 vs 355.4；3139.1 vs 261.9） | **支持**：只要惩罚梯度有效，自适应 KL 明显优于无约束策略梯度 |
| `clip0.2` > `adaptiveKL` | 3/3（因 KL 退化） | **1/3 环境成立**（HalfCheetah 胜出；Hopper 1430.7 vs 2689.3、Walker2d 2297.5 vs 3139.1 由 `adaptiveKL` 胜出） | 在本实现下，修复后的自适应 KL 已恢复为可与裁剪竞争的有效代理目标；论文 7 环境均值中 `clip0.2` 仅微弱领先（0.82 vs 0.74），在 3 任务 × 3 种子子集上未保持绝对单调优势 |

![Figure 8: W6 A1 KL fix comparison](../figures/w6_klfix_c1.png)

---

## 第二部分（A2）：拆解 `K` 与 per-minibatch 优势重归一化的混杂（`--norm-adv false`）

### 2.1 实验目的与设计

W4（[`docs/w4_c2.md`](w4_c2.md)）与 W5（[`docs/w5_extension.md`](w5_extension.md)）指出：在开启 `--norm-adv true` 时，每次 epoch 都会对同一批样本按当前 minibatch 重新标准化优势，因此 $K = 10$ 相对 $K = 1$ 的增益里同时包含“多走梯度步”与“重复优势归一化”。

A2 在同一台机器（Ryzen 7 5800H）上固定 `clip0.2` 与 `--norm-adv false`，仅改变 `update_epochs ∈ {1, 10}`（3 环境 × 3 种子 = 18 次 1,000,000 步训练），直接检验去掉优势归一化后 $K = 10$ 是否仍然大幅胜出。

### 2.2 实测结果（`--norm-adv false`：`K = 1` vs `K = 10`）

| 环境 | `nonorm K=1` | `nonorm K=10` | Δ (`K10 - K1`) | 比值 | 同种子胜出 | W3 `norm K=10` 参考 |
|---|---:|---:|---:|---:|---|---:|
| HalfCheetah-v4 | 805.9 ± 75.2 | **1436.3 ± 39.0** | +630.4 | 1.78× | **3/3** | 1945.0 ± 1006.1 |
| Hopper-v4 | 1450.3 ± 430.3 | **2182.2 ± 563.0** | +731.9 | 1.50× | **2/3** | 1430.7 ± 726.3 |
| Walker2d-v4 | 1206.5 ± 405.8 | **2953.7 ± 1124.3** | +1747.2 | 2.45× | **3/3** | 2297.5 ± 718.5 |

- **总体结果**：关闭 `norm_adv` 后，$K = 10$ 依然在 **3/3 环境** 与 **8/9 同种子对** 上显著胜出（+50%～+145%，仅 Hopper seed 1 为 1937.2 vs 1836.6）；墙钟平均耗时由 `17.5 min` 增至 `25.0 min`（**1.43×**）。

### 2.3 机制诊断（末 50 次更新均值）

| 环境 | `clipfrac` (`K=1` / `K=10`) | `approx_kl` (`K=1` / `K=10`) | `entropy` (`K=1` / `K=10`) | 墙钟 min (`K=1` / `K=10`) |
|---|---:|---:|---:|---:|
| HalfCheetah-v4 | 0.000 / 0.064 | 0.00009 / 0.00756 | 7.71 / 1.37 | 16.5 / 24.4 |
| Hopper-v4 | 0.000 / 0.024 | 0.00004 / 0.00438 | 3.93 / 2.86 | 17.9 / 25.3 |
| Walker2d-v4 | 0.000 / 0.046 | 0.00005 / 0.00677 | 7.90 / 3.72 | 18.2 / 25.4 |

- **归因结论**：即使彻底关闭 `norm_adv`，$K = 1$ 的 `clipfrac` 仍旧在 **3/3 环境、9/9 种子全部为 `0.000`**（`approx_kl` 仅 `4.0–8.6 × 10⁻⁵`），而 $K = 10$ 将 `approx_kl` 拉升约 100 倍（`4.4–7.6 × 10⁻³`）并触发 `2.4%–6.4%` 的裁剪比例。
- 这说明 C2 与 W5 观察到的 **$K = 10$ 性能增益主要来自重复优化 epoch 使信赖域裁剪真正介入，而不是 per-minibatch 优势重归一化的副作用**。

![Figure 9: W6 A2 norm_adv ablation](../figures/w6_norm_adv_c2.png)

---

## 第三部分：逐种子结果与文件溯源

### A1（`adaptiveKL --label klfix`，9 次）

| 环境 | Seed | Tail-10 回报 | 末 50 轮 `approx_kl` | $\beta$ 范围 / 终值 | Run 目录 |
|---|---:|---:|---:|---|---|
| HalfCheetah-v4 | 0 | 1362.6540 | 0.01584 | [0.0, 2.0] / 0.0 | [20261206-131119-755505_HalfCheetah-v4_seed0_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-755505_HalfCheetah-v4_seed0_adaptiveKL_klfix_full/progress.csv) |
| HalfCheetah-v4 | 1 | 1211.3551 | 0.01676 | [0.0, 2.0] / 0.0 | [20261206-131119-754818_HalfCheetah-v4_seed1_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-754818_HalfCheetah-v4_seed1_adaptiveKL_klfix_full/progress.csv) |
| HalfCheetah-v4 | 2 | 2797.4034 | 0.01652 | [0.0, 2.0] / 0.0 | [20261206-131119-745151_HalfCheetah-v4_seed2_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-745151_HalfCheetah-v4_seed2_adaptiveKL_klfix_full/progress.csv) |
| Hopper-v4 | 0 | 1962.8297 | 0.01382 | [0.0, 2.0] / 0.0 | [20261206-131119-782245_Hopper-v4_seed0_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-782245_Hopper-v4_seed0_adaptiveKL_klfix_full/progress.csv) |
| Hopper-v4 | 1 | 3363.0146 | 0.01126 | [0.0, 2.0] / 0.0 | [20261206-131119-755505_Hopper-v4_seed1_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-755505_Hopper-v4_seed1_adaptiveKL_klfix_full/progress.csv) |
| Hopper-v4 | 2 | 2742.1936 | 0.01302 | [0.0, 2.0] / 0.0 | [20261206-131119-771869_Hopper-v4_seed2_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-771869_Hopper-v4_seed2_adaptiveKL_klfix_full/progress.csv) |
| Walker2d-v4 | 0 | 2983.0620 | 0.01929 | [0.0, 2.0] / 0.0 | [20261206-131119-771869_Walker2d-v4_seed0_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-771869_Walker2d-v4_seed0_adaptiveKL_klfix_full/progress.csv) |
| Walker2d-v4 | 1 | 3414.1628 | 0.01692 | [0.0, 2.0] / 0.0 | [20261206-131119-771869_Walker2d-v4_seed1_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-771869_Walker2d-v4_seed1_adaptiveKL_klfix_full/progress.csv) |
| Walker2d-v4 | 2 | 3020.1844 | 0.01521 | [0.0, 2.0] / 0.0 | [20261206-131119-755505_Walker2d-v4_seed2_adaptiveKL_klfix_full](../experiments/w6/runs/20261206-131119-755505_Walker2d-v4_seed2_adaptiveKL_klfix_full/progress.csv) |

### A2（`clip0.2 --norm-adv false`，18 次）

| 环境 | K | Seed | Tail-10 回报 | Run 目录 |
|---|---:|---:|---:|---|
| HalfCheetah-v4 | 1 | 0 | 858.7896 | [20261206-133654-710072_HalfCheetah-v4_seed0_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-710072_HalfCheetah-v4_seed0_clip0.2_nonorm-k1_full/progress.csv) |
| HalfCheetah-v4 | 1 | 1 | 839.1073 | [20261206-133654-683868_HalfCheetah-v4_seed1_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-683868_HalfCheetah-v4_seed1_clip0.2_nonorm-k1_full/progress.csv) |
| HalfCheetah-v4 | 1 | 2 | 719.8350 | [20261206-133654-704113_HalfCheetah-v4_seed2_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-704113_HalfCheetah-v4_seed2_clip0.2_nonorm-k1_full/progress.csv) |
| HalfCheetah-v4 | 10 | 0 | 1481.1592 | [20261206-135317-986023_HalfCheetah-v4_seed0_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135317-986023_HalfCheetah-v4_seed0_clip0.2_nonorm-k10_full/progress.csv) |
| HalfCheetah-v4 | 10 | 1 | 1417.1322 | [20261206-135322-091847_HalfCheetah-v4_seed1_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135322-091847_HalfCheetah-v4_seed1_clip0.2_nonorm-k10_full/progress.csv) |
| HalfCheetah-v4 | 10 | 2 | 1410.4993 | [20261206-135329-555466_HalfCheetah-v4_seed2_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135329-555466_HalfCheetah-v4_seed2_clip0.2_nonorm-k10_full/progress.csv) |
| Hopper-v4 | 1 | 0 | 1121.1015 | [20261206-133654-717442_Hopper-v4_seed0_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-717442_Hopper-v4_seed0_clip0.2_nonorm-k1_full/progress.csv) |
| Hopper-v4 | 1 | 1 | 1937.2344 | [20261206-133654-716438_Hopper-v4_seed1_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-716438_Hopper-v4_seed1_clip0.2_nonorm-k1_full/progress.csv) |
| Hopper-v4 | 1 | 2 | 1292.4950 | [20261206-133654-707697_Hopper-v4_seed2_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-707697_Hopper-v4_seed2_clip0.2_nonorm-k1_full/progress.csv) |
| Hopper-v4 | 10 | 0 | 2831.8381 | [20261206-135444-729432_Hopper-v4_seed0_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135444-729432_Hopper-v4_seed0_clip0.2_nonorm-k10_full/progress.csv) |
| Hopper-v4 | 10 | 1 | 1836.5606 | [20261206-135450-408620_Hopper-v4_seed1_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135450-408620_Hopper-v4_seed1_clip0.2_nonorm-k10_full/progress.csv) |
| Hopper-v4 | 10 | 2 | 1878.1776 | [20261206-135451-979264_Hopper-v4_seed2_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135451-979264_Hopper-v4_seed2_clip0.2_nonorm-k10_full/progress.csv) |
| Walker2d-v4 | 1 | 0 | 1674.3752 | [20261206-133654-718614_Walker2d-v4_seed0_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-718614_Walker2d-v4_seed0_clip0.2_nonorm-k1_full/progress.csv) |
| Walker2d-v4 | 1 | 1 | 994.6151 | [20261206-133654-716438_Walker2d-v4_seed1_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-716438_Walker2d-v4_seed1_clip0.2_nonorm-k1_full/progress.csv) |
| Walker2d-v4 | 1 | 2 | 950.3821 | [20261206-133654-724047_Walker2d-v4_seed2_clip0.2_nonorm-k1_full](../experiments/w6/runs/20261206-133654-724047_Walker2d-v4_seed2_clip0.2_nonorm-k1_full/progress.csv) |
| Walker2d-v4 | 10 | 0 | 1940.7429 | [20261206-135503-495741_Walker2d-v4_seed0_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135503-495741_Walker2d-v4_seed0_clip0.2_nonorm-k10_full/progress.csv) |
| Walker2d-v4 | 10 | 1 | 4163.3547 | [20261206-135506-487674_Walker2d-v4_seed1_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135506-487674_Walker2d-v4_seed1_clip0.2_nonorm-k10_full/progress.csv) |
| Walker2d-v4 | 10 | 2 | 2756.9833 | [20261206-135511-757528_Walker2d-v4_seed2_clip0.2_nonorm-k10_full](../experiments/w6/runs/20261206-135511-757528_Walker2d-v4_seed2_clip0.2_nonorm-k10_full/progress.csv) |

---

## 复现命令

```powershell
python scripts/run_w6.py --part all --jobs 9 --threads 1 --output-root experiments/w6
python scripts/summarize_w6.py
python scripts/plot_w6.py
```

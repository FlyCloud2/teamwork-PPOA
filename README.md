# MIAE01 论文复现：MuJoCo 上的 PPO

课程项目（teamwork-PPOA）。我们从论文本身复现近端策略优化（Proximal Policy Optimization，arXiv:1707.06347v2），而不是调用框架里现成的 `PPO()`；并且检验论文关于"三种代理目标里哪一种真正有效"的核心主张，能否在我们自己的测量中成立。

> **状态：v1.0（2026-12-07），W6 已完成。** 仓库现有 129 次 100 万步完整训练：
> `runs/` 66 次（C1 45 + C2 18 + W2 3）、`experiments/w5/` 36 次、`experiments/w6/` 27 次。
> **主裁决（W6 修正后）：部分复现（partially reproduced）。** 修复 `adaptiveKL` 后，
> 裁剪与自适应 KL 都 3/3 优于不裁剪；但论文的完整排序只在 1/3 环境成立，
> 自适应 KL 在 2/3 环境均值、5/9 同种子对上反超裁剪（1945/1430/2298 vs 1790/2689/3139）。
> 历史：W3 的 `adaptiveKL` 因 `torch.no_grad()` 把罚项 detach 而无效；W6 定位并修复，
> 同主机重跑 9 次，并完成 A2（关闭 `norm_adv` 后 K=10 仍 8/9 胜出）。
> K = 10 仍成立：9/9 同种子对，+38%～+250%，墙钟约 1.4 倍；K=1 时 `clipfrac` 全为 0.000。
> W5 的 36 次 K 扫描未发现普遍最优 K（K=20 仅 Hopper 均值胜出，5/9 对，10%–30% 裁剪率、熵为负）。
> 衍生表与图均由脚本从原始 CSV 自动生成：C1 历史见 [`docs/w3_c1.md`](docs/w3_c1.md)，
> W6 归因见 [`docs/w6_attribution.md`](docs/w6_attribution.md)，C2 见
> [`docs/w4_c2.md`](docs/w4_c2.md)，W5 K 扫描见 [`docs/w5_extension.md`](docs/w5_extension.md)，
> 生成的对比表见 [`docs/paper_vs_ours.md`](docs/paper_vs_ours.md)，基线见
> [`docs/w2_baseline.md`](docs/w2_baseline.md)，报告见 [`docs/report.md`](docs/report.md)
> 与 [`docs/report.pdf`](docs/report.pdf)；从零复现检查见
> [`docs/repro_check.md`](docs/repro_check.md)。英文版见 [`docs/README.en.md`](docs/README.en.md)。

## 论文主张是什么，我们检验什么

PPO 的贡献是一族代理目标：它不求解带约束的优化问题，也能把每次策略更新限制在信任域附近。论文在 MuJoCo 上比较了其中三种（Table 1）——ε = 0.2 的**裁剪目标**、带目标 KL 的**自适应 KL 罚项**、以及**完全不裁剪**。它主张的是一个**排序**而不是某个具体数字：裁剪 > KL 罚项 > 不裁剪。

我们要尝试推翻的就是这个排序，分三步：

| 编号 | 问题 | 实验配置 |
|---|---|---|
| C1 | 这个排序成立吗？ | `clip0.2` vs `adaptiveKL` vs `noclip`，3 环境 × 3 种子 |
| C2 | 同一个 batch 重复训练多个 epoch，到底买到了什么？ | `update_epochs = 1` vs `10` |
| C3 | 论文从未调过的那个旋钮（K，即 epoch 数）是不是关键？ | `K` 扫描 |

所有比较都以论文自己的机制为基线，所以"复现失败"会表现为排序不同，而不是"我们的数字更低"。

## 范围：我们刻意不做的事

* **只做论文 7 个 MuJoCo 环境中的 3 个**（HalfCheetah、Hopper、Walker2d）。明确声明为 reduced scale，报告里不会把我们的格子与论文的格子逐格对比。
* **绝对分数与论文不可比**：环境 wrapper、MuJoCo 版本、框架都不同，每一处差异都写进 [`docs/deviations.md`](docs/deviations.md)，而且是在做那个实验之前就写。
* **不声称 bit-for-bit 复现**。每个配置 3 个种子，报告 mean ± std，解读的是排序，不是末位数字。

## 七周路线图

一周一个交付物。每个检查点都是硬截止（周日 23:59），且每位成员在截止前推自己的实质 commit。

| 周次 | 日期（检查点） | 目标 | 交付物 |
|---|---|---|---|
| **W1** | 11/02 – 11/08 | 仓库地基、环境钉版本、管线跑通 | `env.txt`、一次冒烟跑的 `progress.csv` + `config.json` + `stdout.log`、第一张曲线、偏差表起头 |
| W2 | 11/09 – 11/15 | baseline 打通到全尺度 | 3 环境 × seed 0 × 100 万步；`logs/runs.csv` 索引；所有参数改成命令行开关；冻结 gymnasium / MuJoCo 版本 |
| W3 | 11/16 – 11/22 | **C1：论文的主 claim** | `clip0.2` / `adaptiveKL` / `noclip` × 3 环境 × 3 种子 = 27 次；每个变体只是一个开关，不改源码 |
| W4 | 11/23 – 11/29 | **C2** + 自动出表 | `update_epochs` 1 与 10 的对照；`scripts/make_table.py` 自动生成 Paper vs Ours 表；报告开始动笔 |
| W5 | 11/30 – 12/06 | Extension（单因子） | `K` 扫描 × 3 环境 × 3 种子，一张图，一句能站住的结论 |
| W6 | 12/07 – 12/13 | 差异归因 + 初稿 | ✅ 12/07 完成：`no_grad` 根因 + 同机 9 次重跑 + A2 18 次；报告 v1.0 |
| W7 | 12/08 – 12/12 | 定稿（按 12/12 展示压缩） | 报告 PDF、展示、`v1.0` tag；由非本组同学照 README 从零走通一次 |

> 更细的按周执行清单（本周待办、每周例行、里程碑）见 [`ROADMAP.md`](ROADMAP.md)。

> 日期按"整体顺延一周"重排，第 1 周从 11/02 起算；每周窗口仍是周一 00:00 – 周日 23:59。若课程的展示日仍固定在 12/12，则最后两周（W6 / W7）需在 12/07 – 12/12 内合并完成，以课程通知为准。

## 团队与分工

| 成员 | GitHub 账号 | 学号 | 主要工作（按仓库与实验记录） |
|---|---|---|---|
| 伍俊晔 | `FlyCloud2` | `2260032100` | 仓库所有者；W1 仓库地基、W4 C2 矩阵与自动出表工具、W5 扫描工具与报告补充、v1.0 表/图与报告收口 |
| Li minghan | `Emiya-ggb` | 待本人补充 | W2 全尺度基线与上游审计、W5 36 次 K 扫描同机完整重跑与自动化收尾 |
| 张崇彬 | `3274378280zcb-dotcom` | `2260032166` | W3 C1 主对照（45 次训练与自适应 KL 罚项实现）、W6 根因定位与 A1/A2 重跑、W5 仓库收口与文档同步 |

## 快速开始

需要 Python 3.10。直接依赖钉在 [`requirements.txt`](requirements.txt)，本次实测的完整依赖冻结在 [`requirements-lock.txt`](requirements-lock.txt)，机器信息见 [`env.txt`](env.txt)。Windows 上 MuJoCo 的虚拟环境必须放在纯英文路径，真实安装过程见 [`docs/setup.md`](docs/setup.md)。
克隆后先执行一次 `git config core.hooksPath .githooks`：启用 `commit-msg` 钩子，首行缺学号或姓名会被直接拒绝（每个 clone 一次）。

```powershell
python -m pip install -r requirements-lock.txt

python scripts/run.py --env HalfCheetah-v4 --seed 0 --variant clip0.2 --smoke --threads 1
python scripts/plot.py --run runs/<run_id> --out figures/smoke_HalfCheetah.png

# 单次完整主实验（约 20–40 分钟）；用独立证据根，避免污染已提交的 runs/
python scripts/run.py --env HalfCheetah-v4 --seed 0 --variant clip0.2 --threads 1 --output-root experiments/local

# W2：三个独立进程并行；资源有限时用 --jobs 1
# 重跑时加 --output-root experiments/local，避免污染已提交的 runs/
python scripts/run_baseline.py --jobs 3 --threads 1
python scripts/verify_runs.py --baseline
python scripts/plot.py --baseline --out figures/w2_baseline.png
python scripts/summarize_baseline.py

# W4：C2 —— 同一批数据重复 1 个 vs 10 个 epoch，18 次，9 个进程并行
python scripts/run_c2.py --jobs 9 --threads 1
python scripts/verify_runs.py --c2
python scripts/summarize_c2.py
python scripts/plot_c2.py
python scripts/make_table.py            # -> docs/paper_vs_ours.md

# W5：换机器后完整重跑四档；相同证据目录可续跑尚未创建的 cell
python scripts/run_kscan.py --jobs 9 --threads 1 --output-root experiments/w5
python scripts/verify_runs.py --kscan --root experiments/w5

# W6：修复 KL 罚项（no_grad detach）并同机重跑 A1/A2，共 27 次
python scripts/run_w6.py --part all --jobs 9 --threads 1 --output-root experiments/w6
python scripts/summarize_w6.py
python scripts/plot_w6.py

# W2–W5 一条命令重跑派生证据（W6 有独立的 summarize_w6/plot_w6）
python scripts/make_all.py --kscan-root experiments/w5

# 报告 PDF（需要本机 Edge；路径自动发现）
python scripts/build_report.py

# 回归检查（含真实短训练、失败处理和并发索引）
python -m unittest discover -s tests -v
```

**预期输出与运行时长**

| 命令 | 步数 | 预期耗时 | 产出 |
|---|---|---|---|
| `run.py --smoke` | 20,000（10 次更新） | 约 30–90 秒（视机器） | `runs/<id>/progress.csv`（10 行）、`config.json`、`stdout.log` |
| `run.py`（完整） | 精确 1,000,000 | 约 20–40 分钟（视机器） | 489 次更新，末批 576 步；每次一行 |

> `runs/` 是已提交的 C1/C2 证据。重跑完整实验（包括 W2 矩阵）请加
> `--output-root experiments/local`：把所有新 run 写进 `runs/` 会让同一个 cell 出现两个 run，
> `summarize_c1.py` / `make_table.py` 会报 "expected exactly one run" 并拒绝汇总。
> 快速开始里的 smoke 不受影响（`_smoke` 不参与 C1 选择）。

`scripts/run.py --help` 展示全部训练参数，例如 `--learning-rate`、`--num-envs`、`--num-steps`、`--num-minibatches`、`--update-epochs`、`--gamma`、`--gae-lambda`、`--hidden-sizes`、`--activation`、`--adam-eps`，以及 `--anneal-lr false` 等布尔开关。参数由 runner 和训练器共享同一解析定义；`config.json` 保存实际传入值、实际步数、源码 SHA-256、依赖版本与状态。`--dry-run` 只打印配置，不创建运行证据。

默认使用 CPU；GPU 需显式 `--cuda true`。单次 runner 的线程默认值保留 4，W2 矩阵入口固定默认为 1。`--output-root` 可隔离试验目录。非法批大小、非有限超参数与不足以做优势归一化的末批会在训练前报错。

**变体边界：** `clip0.2`、`noclip`、`kl-early-stop`、`custom` 之外，W3 新增了三个 KL 罚项变体：
`adaptiveKL`（论文 Algorithm 2 的字面实现，β 无上界）、`adaptiveKL-capped`（β ≤ 1/d_targ = 100）、
`adaptiveKL-tight`（β ≤ 1）。W3 实测三者训练轨迹逐行相同，当时误归因于梯度裁剪；W6 定位到真实原因：
`approx_kl` 在 `torch.no_grad()` 内计算，罚项被 detach、对策略参数没有梯度。W6 只在
`kl-penalty` 分支重算可微 KL，`adaptiveKL` 因此成为有效臂，修复后的结果见
[`docs/w6_attribution.md`](docs/w6_attribution.md)；`adaptiveKL-capped/tight` 保留为历史受控证据。
非默认裁剪系数使用 `--variant custom --clip-coef ...`。

W4 的 C2 **不新增变体**：单因子是 `--update-epochs`，两个臂都用 `clip0.2`。为了让
"同一 variant 的两个 profile" 在 `runs/` 里不撞名，runner 增加了 `--label`（例如 `k1`），
它只写进 run_id 与 `config.json`，**不传给训练器**，所以不可能改变轨迹。

验收以 `logs/w2_baseline.json` 指定的三个完整 run 为准，不能仅看返回码或请求步数。失败与冒烟记录保留在索引中，但不会进入 W2 结果。W5 的 36 个 cell 以 `experiments/w5/logs/w5_extension.json`（`verified`）为准，W6 的 27 次以 `experiments/w6/logs/w6_attribution.json`（`complete: true`）为准。已记录的算法与测量差异见 [`docs/deviations.md`](docs/deviations.md)。

每个 run 目录都是自解释的，这正是本仓库的设计目的：

```
runs/20261030-1247_HalfCheetah-v4_seed0_clip0.2_smoke/
├─ config.json     命令行、解析后的超参、git commit、机器信息、耗时、返回码
├─ progress.csv    每次更新一行：回报、各项 loss、approx_kl、clipfrac……
├─ stdout.log      子进程的原始控制台输出
└─ tensorboard/    事件文件，已被 gitignore（二进制、diff 里不可读）
```

## 目录结构

```
src/ppo_continuous_action.py   vendored 的 CleanRL PPO + [REPRO] 日志钩子
src/ppo_args.py                runner 与训练器共享的参数、默认值与校验
scripts/run.py                 唯一跑训练的入口
scripts/run_baseline.py        W2 三环境矩阵与验收清单
scripts/run_c2.py              W4 的 C2 矩阵（K=1/10 × 3 环境 × 3 种子）与验收清单
scripts/run_kscan.py           W5 的 K=1/3/10/20 扫描，拒绝跨平台复用
scripts/summarize_kscan.py     W5 四档摘要，先校验单因子矩阵
scripts/report_kscan.py        W5 结果页、逐种子溯源与报告 §3.4 自动生成
scripts/complete_w5.ps1        W5 后台训练与 make_all 串联执行脚本
scripts/run_w6.py              W6 的 A1（KL 修复）与 A2（关闭 norm_adv）矩阵
scripts/summarize_w6.py        W6 校验与聚合 -> logs/w6_attribution_summary.json
scripts/plot_w6.py             W6 四张图（含修正后三臂柱/曲线）
scripts/build_report.py        report.md -> report.pdf（Edge headless）
scripts/verify_runs.py         检查步数、指标、配置、索引和冻结版本（--baseline / --c2 / --kscan）
scripts/evidence.py            共享的 run 选取与聚合（tail-10、末 50 次更新诊断量）
scripts/plot.py                progress.csv -> PNG（图从不手画）
scripts/plot_c1.py             C1 五变体对照：柱状图 + 学习曲线
scripts/plot_c2.py             C2 两臂与 W5 四档 K 扫描对照：柱状图 + 学习曲线
scripts/summarize_c1.py        校验 45 个 C1 run -> logs/c1_summary.json
scripts/summarize_c2.py        校验 18 个 C2 run -> logs/c2_summary.json
scripts/summarize_baseline.py  完整 W2 run -> 可追溯摘要
scripts/make_table.py          W6-aware Paper Table 1 vs Ours -> docs/paper_vs_ours.md
scripts/make_all.py            W2/W4/W5 一条命令重跑摘要、图、表与校验（W6 独立）
scripts/collect_env.py         机器与库版本快照 -> env.txt
scripts/weekly_check.ps1       推送前自查，规则与评分项一一对应
configs/base.yaml              论文 Table 3 + 实验矩阵（作为记录，不作为真源）
configs/paper_table1.json      论文 Table 1 原值（机器可读，出表脚本读取）
docs/setup.md                  装环境时真实踩过的坑
docs/deviations.md             与论文的每一处差异（含 W6）
docs/w2_baseline.md            W2 基线证据
docs/w3_c1.md                  C1 第一次结果（KL 臂已标为历史/无效）
docs/w4_c2.md                  C2 的结果、裁决与局限（数字全部来自脚本）
docs/w5_extension.md           W5 K 扫描结果、诊断量与逐种子溯源（由脚本生成）
docs/w6_attribution.md         W6 根因、修复、A1/A2 结果与逐种子溯源（由脚本生成）
docs/paper_vs_ours.md          （生成）Paper vs Ours 表，勿手改
docs/report.md                 v1.0 报告：W6 修正、Conclusion、贡献表（md）
docs/report.pdf                v1.0 报告 PDF（由 build_report.py 生成）
docs/repro_check.md            从零复现检查：干净 clone + 新 venv 的实测记录
runs/                          提交进仓库的证据，一个 run 一个目录
logs/runs.csv                  所有 run 的索引
experiments/w5/                W5 独立 36 次完整 runs/、logs/runs.csv、验收清单和环境快照
experiments/w6/                W6 独立 27 次完整 runs/、logs/runs.csv、验收清单和环境快照
experiments/w5_interrupted_*/  W5 两次中断归档（保留现场记录，不计入正式结论）
```

本仓库的代码与文字在 AI 助手辅助下起草；实验数值由本机实际 MuJoCo/PyTorch 训练产生。自动执行与人工复核的边界记录在 [`AI_USAGE.md`](AI_USAGE.md)，未获人工签名的内容不会冒称已由组员复核。

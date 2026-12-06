#!/usr/bin/env python
"""Generate the W5 note and report section from a verified four-arm sweep."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path

from evidence import REPO
from summarize_kscan import main as summarize
from verify_runs import verify_kscan


def paired_wins(row, high, low):
    left = {item["seed"]: item["tail_mean"] for item in row["arms"][str(high)]["seeds"]}
    right = {item["seed"]: item["tail_mean"] for item in row["arms"][str(low)]["seeds"]}
    return sum(left[seed] > right[seed] for seed in left)


def render_section(summary):
    """Values come only from the summary; rankings are descriptive, not tests."""
    rows = summary["rows"]
    best = "; ".join(f"{row['env']}: K = {row['best']}" for row in rows)
    better = [row["env"] for row in rows
              if row["arms"]["20"]["mean"] > row["arms"]["10"]["mean"]]
    worse = [row["env"] for row in rows
             if row["arms"]["20"]["mean"] < row["arms"]["10"]["mean"]]
    pair_wins = sum(paired_wins(row, 20, 10) for row in rows)
    lines = [
        "### 3.4 Extension: the K sweep (W5, measured)", "",
        "We vary only `update_epochs` over K ∈ {1, 3, 10, 20}: three tasks ×",
        "three seeds × four settings, 36 runs of exactly 1,000,000 steps each.",
        "The W5 host differs from W4 in OS build and PyTorch build, so all four",
        "arms were trained afresh in an isolated evidence root; no W4 run is",
        "mixed into this comparison. All 36 runs share training-source hashes,",
        "hyperparameters other than K, package versions and thread count.", "",
        "**Conclusion (descriptive):** the highest mean returns in this scan are "
        + best + f"; K = 20 exceeds K = 10 in {len(better)}/3 task means and "
        + f"{pair_wins}/9 paired seeds, so the sweep does not establish a universal optimal K.", "",
        "**Table 6.** Mean ± sample std over seeds 0/1/2. Each seed score is the",
        "mean of the last 10 finite update-boundary training-return records.",
        "These records can repeat an episode return; they are not 10 independent",
        "episodes and are not evaluation scores.", "",
        "| Task | K = 1 | K = 3 | K = 10 | K = 20 | Best mean |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        values = " | ".join(f"{row['arms'][str(k)]['mean']:.1f} ± "
                            f"{row['arms'][str(k)]['std']:.1f}" for k in summary["arms"])
        lines.append(f"| {row['env']} | {values} | K = {row['best']} |")
    lines += ["", "![Figure 6: W5 K sweep](../figures/w5_kscan_epochs.png)", "",
              "**Figure 6.** Tail-10 training returns; error bars are one sample std,",
              "dots are individual seeds. Comparisons use equal environment steps,",
              "not equal compute budgets.", "",
              "![Figure 7: W5 learning curves](../figures/w5_kscan_curves.png)", "",
              "**Figure 7.** Rolling 20-update mean; line is the across-seed mean,",
              "band is the seed min/max, not a confidence interval.", "",
              "**Table 7.** K = 20 versus K = 10 on the W5 host.", "",
              "| Task | Return change | Same-seed wins (K20) | Wall-time ratio (K20/K10) |",
              "|---|---:|---:|---:|"]
    for row in rows:
        a, b = row["arms"]["10"], row["arms"]["20"]
        delta = (b["mean"] - a["mean"]) / abs(a["mean"]) * 100 if a["mean"] else None
        change = f"{delta:+.1f}%" if delta is not None else "n/a (zero denominator)"
        ratio = b["wall_time_s"] / a["wall_time_s"] if a["wall_time_s"] else None
        cost = f"{ratio:.2f}×" if ratio is not None else "n/a"
        lines.append(f"| {row['env']} | {change} | {paired_wins(row, 20, 10)}/3 | {cost} |")
    clip = [row["arms"]["20"]["diagnostics"]["clipfrac"] for row in rows]
    entropy = [row["arms"]["20"]["diagnostics"]["entropy"] for row in rows]
    clip_text = f"{min(clip) * 100:.0f}%–{max(clip) * 100:.0f}%"
    entropy_text = ", ".join(f"{value:.1f}" for value in entropy)
    lines += ["", "K20 improves the task mean over K10 on: " + (", ".join(better) or "none")
              + "; it reduces it on: " + (", ".join(worse) or "none") + ".",
              f"K = 20 raises `clipfrac` to {clip_text} and collapses entropy to negative",
              f"values on all three tasks ({entropy_text}).",
              "These are observed orderings with only three seeds, not significance",
              "claims. The configured K = 10 default (recorded from paper Table 3)",
              "is a reference point, not an asserted optimum. More epochs also repeat",
              "per-minibatch advantage normalization; §3.6 isolates that effect from",
              "repeated optimizer steps, and this experiment does not isolate repeated",
              "steps themselves. Concurrent scheduling affects wall time, and this",
              "accepted sweep spans multiple execution windows after interruptions.",
              "The cost ratios are descriptive, not controlled compute comparisons or",
              "hardware benchmarks.", ""]
    return "\n".join(lines)


def render_note(summary, configs, root, docs_dir):
    section = render_section(summary)
    winners = "、".join(f"{row['env']} 为 K={row['best']}" for row in summary["rows"])
    improved = sum(row["arms"]["20"]["mean"] > row["arms"]["10"]["mean"]
                   for row in summary["rows"])
    wins = sum(paired_wins(row, 20, 10) for row in summary["rows"])
    conclusion = (f"**一句话结论：**在每次 100 万环境步、每档 3 个种子的本次扫描中，"
                  f"各环境均值最高的设置为{winners}；K=20 在 {improved}/3 个环境均值、"
                  f"{wins}/9 个同种子对上超过 K=10，现有证据不足以确定普遍最优的 K。")
    relative = Path(os.path.relpath(root, docs_dir)).as_posix()
    first = configs[0]
    lines = ["# W5：K 单因子扫描（实测结果）", "", conclusion, "",
             "本页由 `scripts/report_kscan.py` 从通过验收的运行记录生成。",
             "原定 12/01 的执行延至 12/05；本机与 W4 不同，因此完整重跑 36 次。",
             "机器变化、指标口径和解释限制见 [偏差表](deviations.md)。", "",
             f"证据：[验收清单]({relative}/logs/w5_extension.json)、"
             f"[运行索引]({relative}/logs/runs.csv)、[环境快照]({relative}/env.txt)。", "",
             f"平台：`{first['host']['platform']}`；Python `{first['host']['python']}`；"
             f"每进程 `{first['threads']}` 线程；包版本：`{json.dumps(first['packages'], sort_keys=True)}`。", "",
             section.replace("### 3.4 Extension: the K sweep (W5, measured)", "## 结果"),
             "## 末 50 次更新诊断量", "",
             "先对各 run 的末 50 次更新取均值，再对三个种子取均值。", "",
             "| Environment | K | clipfrac | approx_kl | entropy | explained variance | Wall min/run |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["rows"]:
        for k in summary["arms"]:
            arm = row["arms"][str(k)]
            d = arm["diagnostics"]
            lines.append(f"| {row['env']} | {k} | {d['clipfrac']:.6f} | {d['approx_kl']:.6f} | "
                         f"{d['entropy']:.3f} | {d['explained_variance']:.3f} | {arm['wall_time_s']/60:.2f} |")
    lines += ["", "## 逐种子结果与溯源", "",
              "| Environment | K | Seed | Tail-10 return | Run |",
              "|---|---:|---:|---:|---|"]
    for row in summary["rows"]:
        for k in summary["arms"]:
            for seed in row["arms"][str(k)]["seeds"]:
                rid = seed["run"]
                lines.append(f"| {row['env']} | {k} | {seed['seed']} | {seed['tail_mean']:.4f} | "
                             f"[{rid}]({relative}/runs/{rid}/progress.csv) |")
    try:
        cli_root = Path(os.path.relpath(root, REPO)).as_posix()
    except ValueError:  # Windows evidence can be on another drive.
        cli_root = root.as_posix()
    lines += ["", "## 重建", "", "```powershell",
              f'python scripts/verify_runs.py --kscan --root "{cli_root}"',
              f'python scripts/make_all.py --kscan-root "{cli_root}"', "```", "",
              "训练器未因 W5 改动。训练由本机 MuJoCo/PyTorch 实际执行；文字与工具由 AI 辅助生成，人工复核待完成。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "experiments/w5")
    parser.add_argument("--output-root", type=Path, default=REPO,
                        help="destination containing logs/ and docs/report.md")
    args = parser.parse_args(argv)
    root, destination = args.root.resolve(), args.output_root.resolve()
    configs = verify_kscan(root)
    summary_path = destination / "logs/w5_extension_summary.json"
    with contextlib.redirect_stdout(io.StringIO()):
        code = summarize(["--root", str(root), "--out", str(summary_path)])
    if code:
        raise ValueError("W5 summary did not pass matrix verification")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report_path = destination / "docs/report.md"
    report = report_path.read_text(encoding="utf-8")
    start = report.index("### 3.4 ")
    # Stop at the next section heading of any level. The report gained §3.5/§3.6
    # after W6; the old "## 4" end marker would have deleted them.
    candidates = [report.find("\n### ", start + 1), report.find("\n## ", start + 1)]
    ends = [index + 1 for index in candidates if index != -1]
    if not ends:
        raise SystemExit("cannot find the end of report section 3.4")
    end = min(ends)
    updated = report[:start] + render_section(summary) + "\n" + report[end:]
    note = render_note(summary, configs, root, report_path.parent)
    (report_path.parent / "w5_extension.md").write_text(note, encoding="utf-8", newline="\n")
    report_path.write_text(updated, encoding="utf-8", newline="\n")
    print("written: docs/w5_extension.md and docs/report.md section 3.4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

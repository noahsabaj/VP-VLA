"""Publication-grade 3-panel summary plotter for Human-Free Live Imitation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common import read_jsonl
from vpvla.config import REPO_ROOT

LINE_STYLES = {"live": "-", "batch": "--"}


def paper_anchors() -> dict[str, float]:
    """Published success rates in percent. Each averages the four T1 tasks, so none matches a single-task run."""
    ledger = json.loads((REPO_ROOT / "paper/data/verified_results.json").read_text(encoding="utf-8"))
    names = {"Small policy": "small_policy", "VLA-0": "VLA-0", "VLA-P": "VLA-P", "VLA-PL": "VLA-PL"}
    return {
        **{label: ledger["marriage_study"]["table"][key]["T1"] for label, key in names.items()},
        "Planner, harsh depth": ledger["pending_gap1"]["cells"]["T1_harsh"]["vlmplan_pct"],
    }


def _load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    curve = read_jsonl(run_dir / "live_curve.jsonl", allow_missing=True)
    if not curve:
        raise ValueError(f"No completed evaluation in {run_dir}")
    return json.loads((run_dir / "config.json").read_text(encoding="utf-8")), curve


def plot_live_summary(run_dirs: list[Path], out_prefix: Path) -> tuple[Path, Path]:
    """Render 3-panel figure: (a) success vs minutes, (b) autonomy emergence, (c) final comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [_load_run(run_dir) for run_dir in run_dirs]
    anchors = paper_anchors()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), dpi=200)

    finals: list[tuple[str, float, str]] = []
    for idx, (rdir, (cfg, curve)) in enumerate(zip(run_dirs, runs, strict=True)):
        mode, label, color = cfg["update_mode"], cfg["name"], f"C{idx}"
        mins = [float(r["active_minutes"]) for r in curve]
        succ = [100.0 * float(r["eval_success"]) for r in curve]
        if mode == "offline":
            axes[0].scatter(mins[-1:], succ[-1:], color=color, s=55, zorder=5, label=label)
        else:
            axes[0].plot(mins, succ, LINE_STYLES[mode], marker="o", linewidth=2.0, color=color, label=label)
        finals.append((label, succ[-1], color))

        train_rows = read_jsonl(rdir / "train_episodes.jsonl", allow_missing=True)
        if train_rows and mode != "offline":
            t_mins = [float(r.get("active_wall_seconds", 0.0)) / 60.0 for r in train_rows]
            auton = [100.0 * float(r.get("autonomy_frac", 0.0)) for r in train_rows]
            win = max(1, min(8, len(auton) // 3 or 1))
            smooth = np.convolve(auton, np.ones(win) / win, mode="valid")
            axes[1].plot(t_mins[win - 1 :], smooth, LINE_STYLES[mode], linewidth=2.0, color=color, label=label)

    for name in ("Small policy", "VLA-0", "VLA-P", "VLA-PL"):
        axes[0].axhline(anchors[name], color="#CBD5E1", linewidth=1.0, zorder=1)
        axes[0].text(0.5, anchors[name] + 0.4, f"{name}, T1 four-task average", fontsize=6.5, color="#64748B")

    axes[0].set_title("(a) Autonomous Success vs. Wall-Clock Time")
    axes[0].set_xlabel("Minutes from power-on")
    axes[0].set_ylabel("Held-out iid16 Success (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")

    axes[1].set_title("(b) Autonomy Emergence (1 - Planner Share)")
    axes[1].set_xlabel("Minutes from power-on")
    axes[1].set_ylabel("Policy-Controlled Steps (%)")
    axes[1].set_ylim(0, 105)
    if axes[1].lines:
        axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")

    shown = ("Planner, harsh depth", "VLA-P")
    bar_labels = [x[0] for x in finals] + [f"{name}\nT1 four-task average" for name in shown]
    bar_vals = [x[1] for x in finals] + [anchors[name] for name in shown]
    bar_colors = [x[2] for x in finals] + ["#CBD5E1"] * len(shown)
    xs = np.arange(len(bar_labels))
    axes[2].bar(xs, bar_vals, color=bar_colors, width=0.65)
    for x, v in zip(xs, bar_vals, strict=True):
        axes[2].text(x, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(bar_labels, rotation=22, ha="right", fontsize=7.5)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Success (%)")
    axes[2].set_title("(c) Final Held-out Success")

    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_prefix.with_name(out_prefix.name + ".pdf")
    png_path = out_prefix.with_name(out_prefix.name + ".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Plot Human-Free Live Imitation results")
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--out-prefix", type=Path, required=True)
    args = p.parse_args(argv)
    pdf, png = plot_live_summary(args.runs, args.out_prefix)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()

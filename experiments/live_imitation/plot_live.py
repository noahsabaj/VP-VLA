"""Publication-grade 3-panel summary plotter for Human-Free Live Imitation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_live_summary(run_dirs: list[Path], out_prefix: Path) -> tuple[Path, Path]:
    """Render 3-panel figure: (a) success vs minutes, (b) autonomy emergence, (c) final comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    palette = {"live": "#2563EB", "batch": "#475569", "offline": "#94A3B8"}

    finals: list[tuple[str, float, str]] = []
    for idx, rdir in enumerate(run_dirs):
        cfg_path = rdir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        mode = str(cfg.get("update_mode", "live"))
        label = str(cfg.get("name", rdir.name))
        color = palette.get(mode, f"C{idx}")
        curve = _load_jsonl(rdir / "live_curve.jsonl")
        if not curve:
            continue
        mins = [float(r["active_minutes"]) for r in curve]
        succ = [100.0 * float(r["eval_success"]) for r in curve]
        if mode == "offline":
            axes[0].scatter(mins[-1:], succ[-1:], color=color, s=55, zorder=5, label=label)
        else:
            axes[0].plot(mins, succ, marker="o", linewidth=2.2 if mode == "live" else 1.5, color=color, label=label)
        finals.append((label, succ[-1], color))

        train_rows = _load_jsonl(rdir / "train_episodes.jsonl")
        if train_rows and mode != "offline":
            t_mins = [float(r.get("active_wall_seconds", 0.0)) / 60.0 for r in train_rows]
            auton = [100.0 * float(r.get("autonomy_frac", 0.0)) for r in train_rows]
            win = max(1, min(8, len(auton) // 3 or 1))
            smooth = np.convolve(auton, np.ones(win) / win, mode="valid")
            axes[1].plot(t_mins[win - 1 :], smooth, linewidth=2.0 if mode == "live" else 1.4, color=color, label=label)

    # Paper reference baselines on T_1 (iid16)
    for y, name, ls in (
        (50.7, "Small policy (offline)", ":"),
        (55.5, "VLA-0 (released)", "--"),
        (77.2, "VLA-P (offline)", "-."),
        (81.0, "VLA-PL (offline)", ":"),
    ):
        axes[0].axhline(y, color="#CBD5E1", linestyle=ls, linewidth=1.0, zorder=1)
        axes[0].text(0.5, y + 1.5, name, fontsize=7, color="#64748B")

    axes[0].set_title("(a) Autonomous Success vs. Wall-Clock Time")
    axes[0].set_xlabel("Minutes from power-on")
    axes[0].set_ylabel("Held-out iid16 Success (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")

    axes[1].set_title("(b) Autonomy Emergence (1 - Planner Share)")
    axes[1].set_xlabel("Minutes from power-on")
    axes[1].set_ylabel("Policy-Controlled Steps (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")

    bar_labels = [x[0] for x in finals] + ["Planner (harsh)", "VLA-P (offline)"]
    bar_vals = [x[1] for x in finals] + [49.2, 77.2]
    bar_colors = [x[2] for x in finals] + ["#F97316", "#059669"]
    xs = np.arange(len(bar_labels))
    axes[2].bar(xs, bar_vals, color=bar_colors, width=0.65)
    for x, v in zip(xs, bar_vals, strict=True):
        axes[2].text(x, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(bar_labels, rotation=22, ha="right", fontsize=7.5)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Success (%)")
    axes[2].set_title("(c) Final Autonomy vs. Paper Anchors")

    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_prefix.with_suffix(".pdf")
    png_path = out_prefix.with_suffix(".png")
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

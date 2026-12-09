"""Plot Ark-Routed Live Imitation curves, causal rerouting ablations, and routing timelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_ark_summary(
    run_dirs: list[Path],
    out_path: Path,
    *,
    ark_run_dir: Path | None = None,
) -> Path:
    """Generate a 3-panel figure:
    (A) Held-out autonomous success vs. active wall-clock minutes across runs
    (B) Zero-retraining Ark causal rerouting ablation bar chart
    (C) Episode timestep routing-retention heatmap (`r_{l,g}(t)`) with event markers.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=160)
    colors = ["#2563EB", "#059669", "#D97706", "#DC2626", "#7C3AED", "#0891B2"]

    # Panel A: Held-out success curves
    ax_a = axes[0]
    for idx, rdir in enumerate(run_dirs):
        curve = _read_jsonl(rdir / "live_curve.jsonl")
        if not curve:
            continue
        xs = [row["active_wall_seconds"] / 60.0 for row in curve]
        ys = [row["eval_success"] * 100.0 for row in curve]
        ax_a.plot(xs, ys, marker="o", linewidth=2.0, label=rdir.name, color=colors[idx % len(colors)])
    ax_a.set_title("Held-Out Autonomous Success")
    ax_a.set_xlabel("Active Wall-Clock Time (min)")
    ax_a.set_ylabel("Success (%)")
    ax_a.set_ylim(-5, 105)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(frameon=False, fontsize=8)

    # Locate primary Ark run for panels B & C
    primary = ark_run_dir
    if primary is None:
        for rdir in run_dirs:
            if (rdir / "causal_rerouting.json").is_file():
                primary = rdir
                break

    # Panel B: Zero-retraining causal rerouting interventions
    ax_b = axes[1]
    if primary is not None and (primary / "causal_rerouting.json").is_file():
        causal = json.loads((primary / "causal_rerouting.json").read_text(encoding="utf-8"))
        labels = list(causal.keys())
        vals = [causal[k]["eval_success"] * 100.0 for k in labels]
        kvs = [
            f"{causal[k]['mean_kv_retained_frac'] * 100:.0f}% KV"
            if causal[k].get("mean_kv_retained_frac") is not None
            else ""
            for k in labels
        ]
        bar_colors = ["#2563EB", "#059669", "#94A3B8", "#DC2626", "#D97706"][: len(labels)]
        bars = ax_b.bar(range(len(labels)), vals, color=bar_colors, edgecolor="black", linewidth=0.6)
        ax_b.set_xticks(range(len(labels)))
        ax_b.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
        for bar, val, kv_txt in zip(bars, vals, kvs, strict=True):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.0,
                f"{val:.0f}%\n{kv_txt}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax_b.set_ylim(0, 115)
        ax_b.set_title(f"Causal Rerouting ({primary.name})")
        ax_b.set_ylabel("Frozen-Weight Success (%)")
        ax_b.grid(True, axis="y", alpha=0.3)
    else:
        ax_b.text(0.5, 0.5, "No causal_rerouting.json found", ha="center", va="center")
        ax_b.set_axis_off()

    # Panel C: Per-layer KV retention timeline on a held-out episode
    ax_c = axes[2]
    tl_file: Path | None = None
    if primary is not None:
        candidates = sorted(primary.glob("timelines_*_learned.json"))
        if candidates:
            tl_file = candidates[-1]
    if tl_file is not None:
        episodes = json.loads(tl_file.read_text(encoding="utf-8"))
        ep = next((e for e in episodes if e.get("success")), episodes[0])
        tl = ep["router_timeline"]
        steps = [row["step"] for row in tl]
        layer_mat = np.array([row["per_layer_kv_frac"] for row in tl], dtype=np.float32).T  # (L, T)
        im = ax_c.imshow(layer_mat, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax_c.set_yticks(range(layer_mat.shape[0]))
        ax_c.set_yticklabels([f"L{i}" for i in range(layer_mat.shape[0])])
        ax_c.set_xlabel("Episode Timestep t")
        ax_c.set_title(f"Ark KV Retention ({ep['task']}, ok={ep['success']})")
        for g_step in ep.get("grasp_contact_steps", []):
            ax_c.axvline(g_step, color="#DC2626", linestyle="--", linewidth=1.2, label="grasp")
        if steps:
            ax_c.set_xlim(-0.5, len(steps) - 0.5)
        fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04, label="KV frac")
    else:
        ax_c.text(0.5, 0.5, "No timelines_*_learned.json found", ha="center", va="center")
        ax_c.set_axis_off()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Plot Ark-Routed Live Imitation results")
    p.add_argument("--runs", nargs="+", required=True, help="Run directories to compare")
    p.add_argument("--ark-run", default=None, help="Primary Ark run directory for causal & timeline panels")
    p.add_argument("--out", required=True, help="Output PNG/PDF path")
    args = p.parse_args(argv)
    out = plot_ark_summary(
        [Path(r) for r in args.runs],
        Path(args.out),
        ark_run_dir=Path(args.ark_run) if args.ark_run else None,
    )
    print(f"Saved Ark summary figure to {out}")


if __name__ == "__main__":
    main()

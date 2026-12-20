"""Plot camera validity and the upper bound on supported returns in the same frame."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .cleargrasp import OUT, SPLITS, check, rates

INK = "#163048"
GREEN = "#007565"
RUST = "#ad401f"
SLATE = "#718393"


def draw(path: Path):
    check(OUT)
    with (OUT / "support.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["region"] == "foreground"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.52), sharey=True)
    fig.subplots_adjust(left=0.075, bottom=0.21, right=0.985, top=0.80, wspace=0.085)
    for ax, (split, camera) in zip(axes, SPLITS, strict=True):
        rows = [
            {k: int(v) for k, v in r.items() if k not in ("split", "camera", "frame", "region")}
            for r in data
            if (r["split"], r["camera"]) == (split, camera)
        ]
        count = rates(rows)
        x = np.array([100 * r["returned"] / r["pixels"] for r in rows])
        y = np.array([100 * (r["within_20"] + r["unknown"]) / r["pixels"] for r in rows])
        heading = "validation" if split.endswith("val") else "test"
        ax.set_title(
            f"{camera.upper()}  ·  {heading}  ·  {len(rows)} frames",
            loc="left",
            fontsize=11,
            color=INK,
            weight="semibold",
            pad=11,
        )
        ax.set(xlim=(-1, 101), ylim=(-1, 101), xticks=[0, 30, 60, 100], yticks=[0, 30, 60, 100])
        ax.add_patch(Rectangle((30, 0), 70, 30, color="#fbeee7", zorder=0))
        ax.plot([0, 100], [0, 100], color="#b4c3cf", lw=0.8, zorder=1)
        guide = dict(lw=1, ls=(0, (3, 3)), color="#657c91", zorder=1)
        ax.axhline(30, **guide)
        ax.axvline(30, ymax=0.65, **guide)
        for color, which, marker in (
            (SLATE, x < 30, "o"),
            (GREEN, (x >= 30) & (y >= 30), "o"),
            (RUST, (x >= 30) & (y < 30), "^"),
        ):
            ax.scatter(
                x[which], y[which], s=20, c=color, marker=marker, alpha=0.84, linewidth=0.3, edgecolors="white", zorder=2
            )
        ax.tick_params(colors=INK, labelsize=9, length=3)
        for e in ("top", "right"):
            ax.spines[e].set_visible(False)
        for e in ("left", "bottom"):
            ax.spines[e].set_color("#8095a6")
        ax.text(
            0.04,
            0.95,
            f"{count['unsupported_20mm'][0]} of {count['accepted']}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=14,
            color=RUST,
            weight="bold",
        )
        ax.text(
            0.04,
            0.84,
            "accepted frames fall short\neven in the best case",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.2,
            color=INK,
        )
    axes[0].set_ylabel("Best-case agreement within 20 mm (%)", color=INK, fontsize=10, labelpad=7)
    fig.text(0.53, 0.106, "Foreground pixels returning valid depth (%)", color=INK, fontsize=10, ha="center")
    handles = [
        Line2D([], [], marker=mark, linestyle="", color=c, markersize=6, label=label)
        for c, mark, label in [
            (SLATE, "o", "Below 30% valid"),
            (GREEN, "o", "Accepted, possibly sufficient"),
            (RUST, "^", "Accepted, insufficient even at upper bound"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.005),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=9.7,
        handletextpad=0.3,
    )
    if path.suffix == ".pdf":
        fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.025, metadata={"CreationDate": None})
    else:
        fig.text(
            0.075,
            0.944,
            "When does the depth check accept misleading measurements?",
            color=INK,
            weight="bold",
            fontsize=15,
        )
        fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("support.png"))
    draw(parser.parse_args().out)

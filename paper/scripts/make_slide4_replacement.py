"""Generate a 16:9 replacement Slide 4 matching the Nov 13 deck palette.

Clearly separates Offline Training Time ("Planning Teaches") from Online Inference Time
("Routing Protects") to directly answer Dr. Yi Zhu's Nov 20 question about Slide 4.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch

PAPER_DIR = Path(__file__).resolve().parents[1]
SLIDES_DIR = PAPER_DIR / "slides"

# Exact Nov 13 deck palette
BG_CREAM = "#F7F4EE"
PANEL_TRAIN = "#EFEBE2"
PANEL_INFER = "#ECEFF3"
NAVY = "#0E223D"
RUST = "#C04810"
BLUE = "#14569E"
SAND = "#EAE4D8"
MUTED = "#5A6572"
LIGHT_BORDER = "#B6BFC9"
WHITE = "#FFFFFF"


def _rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str = "none",
    lw: float = 1.2,
    ls: str = "-",
    r: float = 0.012,
    z: int = 2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=z,
    )
    ax.add_patch(patch)


def _badge(ax, cx: float, cy: float, label: str, *, fc: str = NAVY, r: float = 0.017) -> None:
    # Apply 9/16 horizontal scale in axes coordinates so badge renders round on 16:9 canvas
    el = Ellipse((cx, cy), width=2 * r * (9.0 / 16.0), height=2 * r, facecolor=fc, edgecolor=WHITE, lw=1.2, zorder=8)
    ax.add_patch(el)
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        color=WHITE,
        fontsize=9.5,
        fontweight="bold",
        family="sans-serif",
        zorder=9,
    )


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, *, color: str = NAVY, lw: float = 1.9, ls: str = "-") -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "->,head_width=0.30,head_length=0.36",
            "color": color,
            "lw": lw,
            "linestyle": ls,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=6,
    )


def build_slide() -> None:
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13.333, 7.5), facecolor=BG_CREAM)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_facecolor(BG_CREAM)

    # ---- Header ----
    ax.text(
        0.045,
        0.935,
        "THE METHOD  \u00b7  TRAINING TIME VS. INFERENCE TIME",
        fontsize=10.5,
        fontweight="bold",
        color=RUST,
        family="sans-serif",
    )
    ax.text(
        0.045,
        0.865,
        "Marrying them: what runs at training vs. inference",
        fontsize=26.5,
        fontweight="bold",
        color=NAVY,
        family="serif",
    )

    # =========================================================================
    # LEFT PANEL: OFFLINE TRAINING TIME
    # =========================================================================
    lx, ly, lw_p, lh = 0.045, 0.145, 0.44, 0.685
    _rbox(ax, lx, ly, lw_p, lh, fc=PANEL_TRAIN, ec="#DCD5C7", lw=1.0, r=0.014, z=1)
    # Top accent bar
    _rbox(ax, lx, ly + lh - 0.010, lw_p, 0.010, fc=RUST, r=0.004, z=2)

    # Panel title pill & subtitle
    _rbox(ax, lx + 0.022, ly + lh - 0.068, 0.185, 0.040, fc=RUST, r=0.008, z=3)
    ax.text(
        lx + 0.022 + 0.0925,
        ly + lh - 0.048,
        "OFFLINE TRAINING TIME",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=9.5,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        lx + 0.220,
        ly + lh - 0.048,
        "Done once in sim  \u00b7  yields frozen weights",
        ha="left",
        va="center",
        color=MUTED,
        fontsize=9.8,
        family="sans-serif",
        zorder=4,
    )

    # Active training row: Planner -> VLA-PL
    _rbox(ax, lx + 0.022, 0.575, 0.155, 0.140, fc=RUST, r=0.012, z=3)
    ax.text(
        lx + 0.022 + 0.0775,
        0.670,
        "Planner Teacher",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=12.0,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        lx + 0.022 + 0.0775,
        0.620,
        "SAM 3.1 + MPlib\n2,006 successful eps\n\u00d7 5 text phrasings",
        ha="center",
        va="center",
        color="#FDECE2",
        fontsize=8.8,
        linespacing=1.28,
        family="sans-serif",
        zorder=4,
    )

    _rbox(ax, lx + 0.263, 0.575, 0.155, 0.140, fc=BLUE, r=0.012, z=3)
    ax.text(
        lx + 0.263 + 0.0775,
        0.670,
        "Fine-Tuned VLA-PL",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=11.5,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        lx + 0.263 + 0.0775,
        0.620,
        "Starts from VLA-0\n20k steps (~10 GPU-h)\n(or mimic-P decoder)",
        ha="center",
        va="center",
        color="#DCEBFF",
        fontsize=8.8,
        linespacing=1.28,
        family="sans-serif",
        zorder=4,
    )

    # Arrow 1: Planner -> VLA-PL
    _arrow(ax, lx + 0.181, 0.645, lx + 0.259, 0.645, color=NAVY, lw=2.3)
    _badge(ax, lx + 0.220, 0.684, "1", fc=NAVY)
    ax.text(
        lx + 0.220,
        0.618,
        "demos +\nrewordings",
        ha="center",
        va="top",
        color=NAVY,
        fontsize=8.3,
        fontweight="bold",
        linespacing=1.15,
        family="sans-serif",
        zorder=5,
    )

    # Offline ASM calibration box
    _rbox(ax, lx + 0.022, 0.415, 0.396, 0.115, fc=SAND, ec=NAVY, lw=1.4, r=0.012, z=3)
    _badge(ax, lx + 0.048, 0.495, "4a", fc=NAVY, r=0.017)
    ax.text(
        lx + 0.072,
        0.496,
        "Fit TwoModelASM offline (10 s on CPU)",
        ha="left",
        va="center",
        color=NAVY,
        fontsize=10.8,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        lx + 0.072,
        0.448,
        "Two logistic regressions fit on paired clean, harsh & missing-depth\n"
        "rollouts (plan_ok, path_ratio, valid_depth_frac).  VLM stays frozen.",
        ha="left",
        va="center",
        color="#2F3B4A",
        fontsize=8.2,
        linespacing=1.32,
        family="sans-serif",
        zorder=4,
    )

    # Thin dotted arrows feeding ASM fit from Planner & VLA-PL rollouts
    _arrow(ax, lx + 0.100, 0.573, lx + 0.100, 0.533, color=MUTED, lw=1.3, ls=":")
    _arrow(ax, lx + 0.340, 0.573, lx + 0.340, 0.533, color=MUTED, lw=1.3, ls=":")

    # Tested Offline & Cut Ablations Box
    _rbox(ax, lx + 0.022, 0.172, 0.396, 0.205, fc=BG_CREAM, ec=LIGHT_BORDER, lw=1.3, ls="--", r=0.012, z=3)
    ax.text(
        lx + 0.038,
        0.352,
        "TESTED OFFLINE \u2014 DROPPED FROM FINAL SYSTEM  (NEVER RUN AT INFERENCE)",
        ha="left",
        va="center",
        color=MUTED,
        fontsize=8.0,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )

    _badge(ax, lx + 0.048, 0.296, "3", fc="#8A94A0", r=0.015)
    ax.text(
        lx + 0.072,
        0.296,
        "Planner corrects VLA (DAgger takeovers, VLA-PLTD)\n"
        "1,000 offline recoveries did not beat simple VLA-PL (80.7% vs. 82.0% T2).",
        ha="left",
        va="center",
        color=MUTED,
        fontsize=8.5,
        linespacing=1.30,
        family="sans-serif",
        zorder=4,
    )

    _badge(ax, lx + 0.048, 0.215, "4b", fc="#8A94A0", r=0.015)
    ax.text(
        lx + 0.072,
        0.215,
        "ASM picks training lessons (active selection, VLA-PLT / H6)\n"
        "Filtering training episodes hurt performance (\u22123.6 pp, p = 0.026) \u2192 cut.",
        ha="left",
        va="center",
        color=MUTED,
        fontsize=8.5,
        linespacing=1.30,
        family="sans-serif",
        zorder=4,
    )

    # =========================================================================
    # RIGHT PANEL: ONLINE INFERENCE TIME
    # =========================================================================
    rx, ry, rw_p, rh = 0.515, 0.145, 0.44, 0.685
    _rbox(ax, rx, ry, rw_p, rh, fc=PANEL_INFER, ec="#CFD7E1", lw=1.0, r=0.014, z=1)
    _rbox(ax, rx, ry + rh - 0.010, rw_p, 0.010, fc=NAVY, r=0.004, z=2)

    _rbox(ax, rx + 0.022, ry + rh - 0.068, 0.185, 0.040, fc=NAVY, r=0.008, z=3)
    ax.text(
        rx + 0.022 + 0.0925,
        ry + rh - 0.048,
        "ONLINE INFERENCE TIME",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=9.5,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        rx + 0.220,
        ry + rh - 0.048,
        "Live per episode  \u00b7  all models frozen",
        ha="left",
        va="center",
        color=MUTED,
        fontsize=9.8,
        family="sans-serif",
        zorder=4,
    )

    rcx = rx + rw_p / 2.0

    # Step 1 at t=0: Frozen VLM
    _rbox(ax, rcx - 0.175, 0.635, 0.350, 0.088, fc=SAND, ec=NAVY, lw=1.5, r=0.012, z=3)
    ax.text(
        rcx,
        0.692,
        "Frozen Qwen3-VL-4B  (t = 0)",
        ha="center",
        va="center",
        color=NAVY,
        fontsize=11.0,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        rcx,
        0.657,
        "Reads instruction + frame 0 once  \u2192  object & target points",
        ha="center",
        va="center",
        color="#2F3B4A",
        fontsize=8.6,
        family="sans-serif",
        zorder=4,
    )

    # Arrow 2: VLM -> First Look
    _arrow(ax, rcx, 0.633, rcx, 0.583, color=NAVY, lw=2.2)
    _badge(ax, rcx - 0.032, 0.608, "2", fc=NAVY, r=0.016)
    ax.text(
        rcx + 0.012,
        0.608,
        "VLM guides planner",
        ha="left",
        va="center",
        color=NAVY,
        fontsize=8.6,
        fontweight="bold",
        family="sans-serif",
        zorder=5,
    )

    # Step 2 at t=0: Planner First Look
    _rbox(ax, rcx - 0.175, 0.488, 0.350, 0.092, fc=WHITE, ec=RUST, lw=1.6, r=0.012, z=3)
    ax.text(
        rcx,
        0.548,
        "Planner First Look  (< 3 s, before moving)",
        ha="center",
        va="center",
        color=RUST,
        fontsize=10.8,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        rcx,
        0.511,
        "SAM 3.1 masks  +  MPlib pregrasp check  +  valid_depth_frac",
        ha="center",
        va="center",
        color="#2F3B4A",
        fontsize=8.6,
        family="sans-serif",
        zorder=4,
    )

    # Arrow -> Frozen ASM
    _arrow(ax, rcx, 0.486, rcx, 0.436, color=NAVY, lw=2.2)
    ax.text(
        rcx + 0.012,
        0.461,
        "frame-0 geometry & depth features",
        ha="left",
        va="center",
        color=MUTED,
        fontsize=8.3,
        family="sans-serif",
        zorder=5,
    )

    # Step 3 at t=0: Frozen ASM Router
    _rbox(ax, rcx - 0.175, 0.345, 0.350, 0.088, fc=SAND, ec=NAVY, lw=1.6, r=0.012, z=3)
    _badge(ax, rcx - 0.148, 0.389, "4a", fc=NAVY, r=0.017)
    ax.text(
        rcx + 0.014,
        0.402,
        "Frozen TwoModelASM  (< 1 ms)",
        ha="center",
        va="center",
        color=NAVY,
        fontsize=10.8,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        rcx + 0.014,
        0.368,
        "Commits full episode to ONE controller (no mid-episode switch)",
        ha="center",
        va="center",
        color="#2F3B4A",
        fontsize=8.1,
        family="sans-serif",
        zorder=4,
    )

    # Two diverging routes
    left_cx = rx + 0.112
    right_cx = rx + 0.328
    _arrow(ax, rcx - 0.055, 0.343, left_cx, 0.295, color=RUST, lw=2.2)
    _arrow(ax, rcx + 0.055, 0.343, right_cx, 0.295, color=BLUE, lw=2.2)

    ax.text(
        rcx - 0.100,
        0.320,
        "P(plan) \u2265 P(VLA)",
        ha="right",
        va="center",
        color=RUST,
        fontsize=8.3,
        fontweight="bold",
        family="sans-serif",
        zorder=5,
    )
    ax.text(
        rcx + 0.100,
        0.320,
        "else (bad depth)",
        ha="left",
        va="center",
        color=BLUE,
        fontsize=8.3,
        fontweight="bold",
        family="sans-serif",
        zorder=5,
    )

    # Bottom Left Box: Planner Executes
    _rbox(ax, rx + 0.020, 0.170, 0.186, 0.122, fc=RUST, r=0.012, z=3)
    ax.text(
        left_cx,
        0.264,
        "Planner Executes",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=11.0,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        left_cx,
        0.214,
        "Clean depth & unseen T5\n0.58 kJ/ep \u00b7 4.5 s (planner)\nMarried: 94.2% T1 \u00b7 81.0% T5",
        ha="center",
        va="center",
        color="#FDECE2",
        fontsize=8.2,
        linespacing=1.28,
        family="sans-serif",
        zorder=4,
    )

    # Bottom Right Box: VLA-PL Executes
    _rbox(ax, rx + 0.234, 0.170, 0.186, 0.122, fc=BLUE, r=0.012, z=3)
    ax.text(
        right_cx,
        0.264,
        "Frozen VLA-PL Executes",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=10.5,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )
    ax.text(
        right_cx,
        0.214,
        "RGB-only \u00b7 depth-immune\nMarried: 83.2% harsh T1\n85.8% missing target depth",
        ha="center",
        va="center",
        color="#DCEBFF",
        fontsize=8.2,
        linespacing=1.28,
        family="sans-serif",
        zorder=4,
    )

    # ---- Bottom Takeaway Bar (matching Slide 2 & Slide 8) ----
    _rbox(ax, 0.045, 0.045, 0.910, 0.070, fc=NAVY, r=0.010, z=3)
    ax.text(
        0.500,
        0.080,
        "Summary:  Training = Arrow 1 (offline demos) + 10 s ASM fit   |   "
        "Inference = Arrow 2 (frozen VLM) + Arrow 4a (1 ms routing)   |   "
        "Zero online training or takeovers.",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=8.5,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )

    # Slide number
    ax.text(0.955, 0.018, "4", ha="right", va="center", color=MUTED, fontsize=10.5, family="sans-serif")

    png_path = SLIDES_DIR / "slide4_training_vs_inference.png"
    pdf_path = SLIDES_DIR / "slide4_training_vs_inference.pdf"
    fig.savefig(png_path, dpi=300, facecolor=BG_CREAM)
    fig.savefig(pdf_path, facecolor=BG_CREAM)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    build_slide()

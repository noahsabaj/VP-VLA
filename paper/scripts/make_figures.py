"""Generate the paper's four vector PDF figures from verified_results.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch
from matplotlib.path import Path as MplPath

PAPER_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PAPER_DIR / "data" / "verified_results.json"
FIG_DIR = PAPER_DIR / "figures"

# Editorial, colorblind-safe palette (muted slate baselines, vibrant hero accents)
C_ORANGE = "#F97316"  # planner
C_BLUE = "#2563EB"  # fine-tuned policy (VLA-PL)
C_GREEN = "#059669"  # unified system / depth-aware ASM (hero)
C_PURPLE = "#7C3AED"  # unified energy highlight
C_SLATE = "#64748B"  # secondary labels / baseline accent
C_LIGHT = "#CBD5E1"  # receding baseline bars
C_INK = "#111827"  # primary text / oracle
C_MUTED = "#475569"  # axis labels / ticks
C_GRID = "#E5E7EB"  # hairline solid grid
C_CARD_BG = "#F8FAFC"  # subtle panel tint
C_CARD_EDGE = "#E2E8F0"

# Pill badge palettes (FlashRobo-inspired)
PILL_UP = ("#047857", "#ECFDF5", "#A7F3D0")  # emerald: higher is better / gain
PILL_DOWN = ("#1D4ED8", "#EFF6FF", "#BFDBFE")  # sky: lower is better / info
PILL_WARN = ("#B91C1C", "#FEF2F2", "#FECACA")  # rose: loss / degradation
PILL_PURP = ("#6D28D9", "#F5F3FF", "#DDD6FE")  # violet: unified energy saving
PILL_AMBER = ("#C2410C", "#FFF7ED", "#FED7AA")  # amber: offline planner section

FONT_SANS = ["Arial", "DejaVu Sans"]
FONT_MONO = ["Menlo", "DejaVu Sans Mono"]

TEXT_WIDTH_IN = 7.16  # IEEE two-column text width
COLUMN_WIDTH_IN = 3.50


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_SANS,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,  # TrueType CID: IEEE PDF eXpress rejects Type 3 fonts
            "ps.fonttype": 42,
            "font.size": 7.5,
            "axes.titlesize": 7.8,
            "axes.labelsize": 6.8,
            "axes.labelcolor": C_MUTED,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "xtick.color": C_MUTED,
            "ytick.color": C_MUTED,
            "legend.fontsize": 6.2,
            "text.color": C_INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.7,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": C_GRID,
            "grid.alpha": 0.9,
            "grid.linestyle": "-",
            "grid.linewidth": 0.55,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def _clean_axes(ax, *, grid_axis: str = "y", show_left: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(show_left)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["bottom"].set_linewidth(0.75)
    if show_left:
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["left"].set_linewidth(0.75)
    ax.tick_params(axis="both", length=0, pad=3)
    ax.grid(False)
    if grid_axis == "both":
        ax.grid(True, axis="both", color=C_GRID, lw=0.55, alpha=0.85)
    elif grid_axis in ("x", "y"):
        ax.grid(True, axis=grid_axis, color=C_GRID, lw=0.55, alpha=0.85)


def _pill(
    ax,
    x: float,
    y: float,
    text: str,
    palette: tuple[str, str, str],
    *,
    fs: float = 5.4,
    mono: bool = True,
    ha: str = "center",
    va: str = "center",
    transform=None,
    zorder: int = 6,
    bold: bool = False,
) -> None:
    fg, bg, ec = palette
    kwargs = {"transform": transform} if transform is not None else {}
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=fs,
        fontfamily=FONT_MONO if mono else FONT_SANS,
        fontweight="bold" if bold else "normal",
        color=fg,
        bbox={"boxstyle": "round,pad=0.22,rounding_size=0.45", "facecolor": bg, "edgecolor": ec, "linewidth": 0.65},
        zorder=zorder,
        **kwargs,
    )


def _panel_header(ax, title: str, badge: str | None = None, palette: tuple[str, str, str] = PILL_UP) -> None:
    ax.text(
        0.0,
        1.045,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_INK,
    )
    if badge:
        _pill(ax, 1.0, 1.055, badge, palette, fs=5.1, ha="right", va="bottom", transform=ax.transAxes)


def _rounded_top_bars(
    ax,
    xs: np.ndarray,
    vals: list[float],
    width: float,
    color: str,
    *,
    r_frac: float = 0.20,
    zorder: int = 3,
) -> list[tuple[float, float]]:
    """Draw vertical bars with subtly rounded top corners and flat bottoms."""
    ymin, ymax = ax.get_ylim()
    xmin, xmax = ax.get_xlim()
    pos = ax.get_position()
    fig_w, fig_h = ax.figure.get_size_inches()
    px_per_x = (pos.width * fig_w) / max(xmax - xmin, 1e-6)
    px_per_y = (pos.height * fig_h) / max(ymax - ymin, 1e-6)
    rx = min(width * r_frac, width * 0.45)
    ry_max = rx * (px_per_x / max(px_per_y, 1e-6))

    centers: list[tuple[float, float]] = []
    for xc, h in zip(xs, vals, strict=True):
        x0, x1 = xc - width / 2, xc + width / 2
        ry = min(ry_max, max(h * 0.35, 0.0))
        if h <= 0 or ry <= 1e-6:
            verts = [(x0, 0.0), (x0, h), (x1, h), (x1, 0.0), (x0, 0.0)]
            codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
        else:
            verts = [
                (x0, 0.0),
                (x0, h - ry),
                (x0, h),
                (x0 + rx, h),
                (x1 - rx, h),
                (x1, h),
                (x1, h - ry),
                (x1, 0.0),
                (x0, 0.0),
            ]
            codes = [
                MplPath.MOVETO,
                MplPath.LINETO,
                MplPath.CURVE3,
                MplPath.CURVE3,
                MplPath.LINETO,
                MplPath.CURVE3,
                MplPath.CURVE3,
                MplPath.LINETO,
                MplPath.CLOSEPOLY,
            ]
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder))
        centers.append((float(xc), float(h)))
    return centers


def _draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    *,
    fc: str,
    ec: str,
    accent: str,
    fs_title: float = 5.6,
    fs_sub: float = 5.1,
    sub_mono: bool = False,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        facecolor=fc,
        edgecolor=ec,
        linewidth=0.9,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=fs_title,
        fontweight="bold",
        color=accent,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=fs_sub,
        fontfamily=FONT_MONO if sub_mono else FONT_SANS,
        color=C_MUTED,
        zorder=4,
    )


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, label: str = "", dx: float = 0.0, dy: float = 0.0) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "->,head_width=0.17,head_length=0.22", "color": C_SLATE, "lw": 0.95},
        zorder=4,
    )
    if label:
        ax.text(
            0.5 * (x0 + x1) + dx,
            0.5 * (y0 + y1) + dy,
            label,
            ha="center",
            va="center",
            fontsize=5.2,
            fontfamily=FONT_MONO,
            color=C_MUTED,
            zorder=5,
        )


def make_fig1(data: dict) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.94), gridspec_kw={"width_ratios": [1.02, 1.20]})
    fig.subplots_adjust(wspace=0.19)

    # Panel (a): Two-zone architecture card diagram
    ax_l.set_xlim(-0.02, 1.02)
    ax_l.set_ylim(-0.02, 1.02)
    ax_l.axis("off")
    ax_l.grid(False)
    _panel_header(ax_l, "(a) Co-adaptive couplings")

    en = data["pending_gap1"]["energy"]
    plan_e, vla_e = en["g1_energy_vlmplan_t1_clean"], en["g1_energy_vlapl_t1_clean"]

    # Two light background cards separating Offline vs Online couplings
    ax_l.add_patch(
        FancyBboxPatch(
            (-0.01, 0.67),
            1.02,
            0.33,
            boxstyle="round,pad=0.008,rounding_size=0.028",
            facecolor="#FFFBF5",
            edgecolor="#FED7AA",
            linewidth=0.7,
            zorder=1,
        )
    )
    ax_l.add_patch(
        FancyBboxPatch(
            (-0.01, -0.01),
            1.02,
            0.62,
            boxstyle="round,pad=0.008,rounding_size=0.028",
            facecolor=C_CARD_BG,
            edgecolor=C_CARD_EDGE,
            linewidth=0.7,
            zorder=1,
        )
    )

    _pill(ax_l, 0.015, 0.945, "OFFLINE: PLANNER TEACHES POLICY", PILL_AMBER, fs=4.7, ha="left", va="center", bold=True)
    _draw_card(
        ax_l,
        0.015,
        0.70,
        0.505,
        0.185,
        "Planner (rule/VP, SAM 3.1, MPlib)",
        "2,006 rollouts \u00d7 5 wordings",
        fc="white",
        ec="#FDBA74",
        accent="#C2410C",
        fs_title=5.0,
        fs_sub=4.7,
        sub_mono=True,
    )
    _draw_card(
        ax_l,
        0.675,
        0.70,
        0.31,
        0.185,
        "Policy VLA-PL",
        "fine-tuned VP-VLA",
        fc="white",
        ec="#93C5FD",
        accent="#1D4ED8",
        fs_title=5.3,
        fs_sub=4.8,
    )
    _arrow(ax_l, 0.532, 0.792, 0.662, 0.792, "train", dy=0.052)

    _pill(ax_l, 0.015, 0.555, "ONLINE: FRAME-0 ASM ROUTES EPISODE", PILL_UP, fs=4.7, ha="left", va="center", bold=True)
    _draw_card(
        ax_l,
        0.015,
        0.305,
        0.465,
        0.185,
        "First look at frame 0",
        "plan found, path, valid depth",
        fc="white",
        ec="#CBD5E1",
        accent=C_INK,
        fs_title=5.3,
        fs_sub=4.7,
    )
    _draw_card(
        ax_l,
        0.655,
        0.305,
        0.33,
        0.185,
        "ASM: gate + score",
        "P(plan) \u2265 P(policy)?",
        fc="#FAF5FF",
        ec="#C4B5FD",
        accent="#6D28D9",
        fs_title=5.2,
        fs_sub=4.6,
        sub_mono=True,
    )
    _arrow(ax_l, 0.492, 0.397, 0.642, 0.397, "features", dy=0.052)

    _draw_card(
        ax_l,
        0.015,
        0.025,
        0.455,
        0.185,
        "Planner runs episode",
        f"{plan_e['controller_gpu_kj']:.2f} kJ \u00b7 {plan_e['mean_seconds']:.1f} s",
        fc="#FFF7ED",
        ec="#FDBA74",
        accent="#C2410C",
        fs_title=5.5,
        fs_sub=5.0,
        sub_mono=True,
    )
    _draw_card(
        ax_l,
        0.555,
        0.025,
        0.43,
        0.185,
        "VLA-PL runs episode",
        f"{vla_e['controller_gpu_kj']:.2f} kJ \u00b7 {vla_e['mean_seconds']:.1f} s",
        fc="#EFF6FF",
        ec="#93C5FD",
        accent="#1D4ED8",
        fs_title=5.5,
        fs_sub=5.0,
        sub_mono=True,
    )
    _arrow(ax_l, 0.70, 0.292, 0.36, 0.222, "yes", dx=-0.10, dy=0.012)
    _arrow(ax_l, 0.84, 0.292, 0.84, 0.222, "no", dx=0.045)

    # Panel (b): Unified system across regimes
    cells = data["pending_gap1"]["cells"]
    regimes = ["$T_1$\nclean", "$T_1$\nharsh", "$T_1$\nmiss.", "$T_2$\nreword.", "$T_3$\nharsh", "$T_5$\nunseen"]
    keys = ["T1_clean", "T1_harsh", "T1_miss", "T2", "T3_harsh", "T5_clean"]
    series = [
        ("vlmplan_pct", "VLM-plan planner", C_ORANGE),
        ("vlapl_pct", "VLA-PL", C_BLUE),
        ("married_asm_pct", "Unified system", C_GREEN),
    ]
    x = np.arange(len(regimes))
    w = 0.265
    ax_r.set_xlim(-0.52, len(regimes) - 0.48)
    ax_r.set_ylim(0, 118)
    _clean_axes(ax_r, grid_axis="y")
    _panel_header(ax_r, "(b) Controllers vs. unified system", "\u2191 higher is better", PILL_UP)

    for i, (field, _label, color) in enumerate(series):
        vals = [cells[k][field] for k in keys]
        centers = _rounded_top_bars(ax_r, x + (i - 1) * w, vals, w, color)
        for xc, v in centers:
            ax_r.text(
                xc,
                v - 2.6,
                f"{v:.1f}",
                ha="center",
                va="top",
                rotation=90,
                fontsize=5.2,
                fontfamily=FONT_MONO,
                fontweight="bold",
                color="white",
                zorder=4,
            )

    for xi, k in zip(x, keys, strict=True):
        o = cells[k]["oracle_pct"]
        ax_r.plot([xi + 0.52 * w, xi + 1.48 * w], [o, o], color=C_INK, lw=1.15, solid_capstyle="round", zorder=5)
    ax_r.plot(x + w, [cells[k]["oracle_pct"] + 3.2 for k in keys], "*", ms=4.6, color=C_INK, zorder=5)

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(regimes, fontsize=6.0, color=C_INK)
    ax_r.set_yticks([0, 20, 40, 60, 80, 100])
    ax_r.set_yticklabels([f"{t}" for t in [0, 20, 40, 60, 80, 100]], fontfamily=FONT_MONO, fontsize=5.8)
    ax_r.set_ylabel("Success (%)")

    legend_handles = [
        Patch(facecolor=C_ORANGE, label="Planner"),
        Patch(facecolor=C_BLUE, label="VLA-PL"),
        Patch(facecolor=C_GREEN, label="Unified (ours)"),
        Line2D([0], [0], color=C_INK, marker="*", ms=4.8, lw=0, label="Oracle"),
    ]
    ax_r.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=5.9,
        columnspacing=1.0,
        handlelength=1.0,
        handletextpad=0.35,
    )

    fig.savefig(FIG_DIR / "fig1_overview.pdf")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.88), gridspec_kw={"width_ratios": [1.03, 1.0]})
    fig.subplots_adjust(wspace=0.17)

    # Panel (a): Planner-to-policy distillation
    tab = data["marriage_study"]["table"]
    names = ["VLA-0", "VLA-S", "VLA-P", "VLA-PL", "VLA-PLT", "VLA-PLTD"]
    x = np.arange(len(names))
    w = 0.36
    ax_a.set_xlim(-0.55, len(names) - 0.45)
    ax_a.set_ylim(0, 126)
    _clean_axes(ax_a, grid_axis="y")
    _panel_header(ax_a, "(a) Planner-to-policy distillation", "\u2191 higher is better", PILL_UP)

    # Subtle vertical card highlighting our primary distilled policy (VLA-PL)
    ax_a.axvspan(2.55, 3.45, ymin=0.0, ymax=0.84, facecolor="#EFF6FF", alpha=0.65, zorder=1)

    t1_vals = [tab[m]["T1"] for m in names]
    t2_vals = [tab[m]["T2"] for m in names]
    c1 = _rounded_top_bars(ax_a, x - w / 2, t1_vals, w, C_BLUE, zorder=3)
    c2 = _rounded_top_bars(ax_a, x + w / 2, t2_vals, w, C_GREEN, zorder=3)

    for xc, h in c1:
        ax_a.text(
            xc,
            h - 2.6,
            f"{h:.1f}",
            ha="center",
            va="top",
            rotation=90,
            fontsize=5.2,
            fontfamily=FONT_MONO,
            fontweight="bold",
            color="white",
            zorder=4,
        )
    for xc, h in c2:
        ax_a.text(
            xc,
            h - 2.6,
            f"{h:.1f}",
            ha="center",
            va="top",
            rotation=90,
            fontsize=5.2,
            fontfamily=FONT_MONO,
            fontweight="bold",
            color="white",
            zorder=4,
        )

    ax_a.axhline(tab["planner_vp_clean"]["T2"], linestyle=":", color=C_ORANGE, lw=1.1, zorder=2)
    ax_a.axhline(tab["small_policy"]["T1"], linestyle="--", color=C_SLATE, lw=0.95, zorder=2)
    _pill(ax_a, 3.0, 91.5, "+23.1 pp vs VLA-S", PILL_UP, fs=4.9, bold=True)

    sublabels = ["released", "self", "planner", "+lang.", "+target.", "+DAgger"]
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(names, fontsize=5.8, color=C_INK)
    for xi, sub in zip(x, sublabels, strict=True):
        ax_a.text(
            xi,
            -0.125,
            sub,
            transform=ax_a.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=4.9,
            color=C_SLATE,
        )
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_yticklabels([f"{t}" for t in [0, 20, 40, 60, 80, 100]], fontfamily=FONT_MONO, fontsize=5.8)
    ax_a.set_ylabel("Success (%)")

    h_a = [
        Patch(facecolor=C_BLUE, label="$T_1$ standard"),
        Patch(facecolor=C_GREEN, label="$T_2$ reworded"),
        Line2D([0], [0], color=C_ORANGE, ls=":", lw=1.1, label=f"VP-marks $T_2$ ({tab['planner_vp_clean']['T2']:.1f})"),
        Line2D([0], [0], color=C_SLATE, ls="--", lw=0.95, label=f"Small policy $T_1$ ({tab['small_policy']['T1']:.1f})"),
    ]
    ax_a.legend(
        handles=h_a,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=5.6,
        columnspacing=0.9,
        handlelength=1.1,
        handletextpad=0.35,
        labelspacing=0.25,
    )

    # Panel (b): Instruction controls
    ic = data["marriage_study"]["instruction_controls_t1_96"]
    rates = data["instruction_study"]["rates"]
    conds = ["Own\ninstr.", "Blank\ninstr.", "Wrong\ninstr.", "Trained\npairings", "New\npairings", "Following\nscore"]
    choice = ["trained", "new", "following_score"]
    v0 = [ic["vla0_own"], ic["vla0_blank"], ic["vla0_wrong"], *[rates["VLA-0"][f] for f in choice]]
    vpl = [ic["vlapl_own"], ic["vlapl_blank"], ic["vlapl_wrong"], *[rates["VLA-PL"][f] for f in choice]]
    xc = np.arange(len(conds))
    ax_b.set_xlim(-0.55, len(conds) - 0.45)
    ax_b.set_ylim(0, 126)
    _clean_axes(ax_b, grid_axis="y")
    _panel_header(ax_b, "(b) Instruction controls", "\u2191 higher is better", PILL_UP)

    # Shaded panel region distinguishing single-task T1 vs choice scenes
    ax_b.axvspan(2.5, 5.55, ymin=0.0, ymax=0.89, facecolor=C_CARD_BG, zorder=0)
    ax_b.axvline(2.5, color="#CBD5E1", lw=0.8, ls="--", zorder=2)

    b0 = _rounded_top_bars(ax_b, xc - w / 2, v0, w, C_LIGHT, zorder=3)
    b1 = _rounded_top_bars(ax_b, xc + w / 2, vpl, w, C_BLUE, zorder=3)
    for xbar, h in b0:
        if h >= 20.0:
            ax_b.text(
                xbar,
                h - 2.6,
                f"{h:.1f}",
                ha="center",
                va="top",
                rotation=90,
                fontsize=5.1,
                fontfamily=FONT_MONO,
                fontweight="bold",
                color=C_INK,
                zorder=4,
            )
        else:
            ax_b.text(
                xbar, h + 1.6, f"{h:.1f}", ha="center", va="bottom", fontsize=5.0, fontfamily=FONT_MONO, color=C_INK
            )
    for xbar, h in b1:
        ax_b.text(
            xbar,
            h - 2.6,
            f"{h:.1f}",
            ha="center",
            va="top",
            rotation=90,
            fontsize=5.1,
            fontfamily=FONT_MONO,
            fontweight="bold",
            color="white",
            zorder=4,
        )

    ax_b.text(1.0, 102.5, "$T_1$ scenes (one task/scene)", fontsize=5.5, ha="center", color=C_SLATE, fontweight="bold")
    ax_b.text(4.0, 102.5, "Choice scenes (2 targets)", fontsize=5.5, ha="center", color=C_BLUE, fontweight="bold")

    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(conds, fontsize=5.8, color=C_INK)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_yticklabels([f"{t}" for t in [0, 20, 40, 60, 80, 100]], fontfamily=FONT_MONO, fontsize=5.8)
    ax_b.set_ylabel("Success or score (%)")

    h_b = [Patch(facecolor=C_LIGHT, label="VLA-0 (released)"), Patch(facecolor=C_BLUE, label="VLA-PL (ours)")]
    ax_b.legend(
        handles=h_b,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=5.8,
        columnspacing=1.2,
        handlelength=1.0,
        handletextpad=0.35,
    )

    fig.savefig(FIG_DIR / "fig2_distillation_and_instructions.pdf")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.88), gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.subplots_adjust(wspace=0.19)

    # Panel (a): Depth-noise sweep
    levels = data["depth_sweep"]["levels"]
    scales = [lv["scale"] for lv in levels]
    asm_y = [lv["asm"] for lv in levels]
    plan_y = [lv["vlmplan"] for lv in levels]
    vla_y = [lv["vla0"] for lv in levels]
    best_single = [max(p, v) for p, v in zip(plan_y, vla_y, strict=True)]

    ax_a.set_xlim(-0.08, 2.08)
    ax_a.set_ylim(8, 100)
    _clean_axes(ax_a, grid_axis="y")
    _panel_header(ax_a, "(a) Depth-noise sweep", "\u2191 higher is better", PILL_UP)

    # Subtle green fill where ASM beats the better single controller
    ax_a.fill_between(
        scales,
        best_single,
        asm_y,
        where=[a >= b for a, b in zip(asm_y, best_single, strict=True)],
        interpolate=True,
        facecolor="#D1FAE5",
        alpha=0.55,
        zorder=2,
    )

    ax_a.plot(
        scales,
        [lv["oracle"] for lv in levels],
        color=C_INK,
        ls="--",
        marker="^",
        ms=3.8,
        mec="white",
        mew=0.6,
        lw=1.0,
        label="Oracle",
        zorder=4,
    )
    ax_a.plot(
        scales,
        asm_y,
        color=C_GREEN,
        marker="o",
        ms=4.6,
        mec="white",
        mew=0.75,
        lw=1.8,
        label="ASM (ours)",
        zorder=5,
    )
    ax_a.plot(
        scales,
        plan_y,
        color=C_ORANGE,
        marker="s",
        ms=3.9,
        mec="white",
        mew=0.6,
        lw=1.35,
        label="Planner alone",
        zorder=4,
    )
    ax_a.plot(
        scales,
        vla_y,
        color=C_BLUE,
        marker="D",
        ms=3.7,
        mec="white",
        mew=0.6,
        lw=1.3,
        label="VLA-0 alone",
        zorder=4,
    )

    by_scale = {lv["scale"]: lv for lv in levels}
    harsh, double = by_scale[1.0], by_scale[2.0]
    ax_a.annotate(
        "",
        xy=(1.0, harsh["asm"] + 1.5),
        xytext=(1.22, 82.0),
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
        zorder=5,
    )
    _pill(ax_a, 1.48, 86.0, f"{harsh['gain_pp']:+.1f} pp vs best", PILL_UP, fs=5.0, bold=True)

    ax_a.annotate(
        "",
        xy=(2.0, double["asm"] - 1.5),
        xytext=(1.78, 35.0),
        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 0.85},
        zorder=5,
    )
    _pill(
        ax_a,
        1.64,
        30.5,
        f"{double['gain_pp']:+.1f} pp".replace("-", "\N{MINUS SIGN}"),
        PILL_WARN,
        fs=5.0,
        bold=True,
    )

    ax_a.set_xlabel("Depth-noise level (1 = harsh)")
    ax_a.set_ylabel("Success (%)")
    ax_a.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_xticklabels(["0.0", "0.5", "1.0", "1.5", "2.0"], fontfamily=FONT_MONO, fontsize=5.8)
    ax_a.set_yticks([20, 40, 60, 80, 100])
    ax_a.set_yticklabels(["20", "40", "60", "80", "100"], fontfamily=FONT_MONO, fontsize=5.8)
    ax_a.legend(loc="lower left", frameon=False, fontsize=5.7, handlelength=1.4, labelspacing=0.25)

    # Panel (b): Missing target depth
    bd = data["missing_depth"]["breakdown"]
    ov = data["missing_depth"]["overall"]
    with_d, without_d = bd["target_with_depth"], bd["target_without_depth"]
    cats = [
        f"Target has depth\n({with_d['n']} eps.)",
        f"Target has no depth\n({without_d['n']} eps.)",
        "All\n(400 eps.)",
    ]
    xc = np.arange(len(cats))
    wm = 0.195
    ax_b.set_xlim(-0.52, len(cats) - 0.48)
    ax_b.set_ylim(0, 134)
    _clean_axes(ax_b, grid_axis="y")
    _panel_header(ax_b, "(b) Missing target depth", "\u2191 higher is better", PILL_UP)

    rows = [
        ("Planner alone", C_ORANGE, [with_d["vlmplan"], without_d["vlmplan"], ov["vlmplan"]["all"]]),
        ("VLA-0 alone", C_BLUE, [with_d["vla0"], without_d["vla0"], ov["vla0"]["all"]]),
        (
            "ASM (no depth feat.)",
            C_LIGHT,
            [with_d["clean_asm"], without_d["clean_asm"], ov["clean_asm_no_depth_feat"]["all"]],
        ),
        (
            "Depth-aware ASM",
            C_GREEN,
            [with_d["depth_aware_asm"], without_d["depth_aware_asm"], ov["depth_aware_asm"]["all"]],
        ),
    ]
    for i, (_label, color, vals) in enumerate(rows):
        centers = _rounded_top_bars(ax_b, xc + (i - 1.5) * wm, vals, wm, color)
        for xbar, v in centers:
            if v >= 20.0:
                ax_b.text(
                    xbar,
                    v - 2.6,
                    f"{v:.1f}",
                    ha="center",
                    va="top",
                    rotation=90,
                    fontsize=5.2,
                    fontfamily=FONT_MONO,
                    fontweight="bold",
                    color="white" if color != C_LIGHT else C_INK,
                    zorder=4,
                )
            else:
                ax_b.text(
                    xbar,
                    v + 1.6,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.1,
                    fontfamily=FONT_MONO,
                    color=C_INK,
                    zorder=4,
                )

    oracle = [with_d["oracle"], without_d["oracle"], ov["oracle"]["all"]]
    for xi, o in zip(xc, oracle, strict=True):
        ax_b.plot([xi + wm, xi + 2 * wm], [o, o], color=C_INK, lw=1.15, solid_capstyle="round", zorder=5)
    ax_b.plot(xc + 1.5 * wm, [o + 3.2 for o in oracle], "*", ms=4.6, color=C_INK, zorder=5)

    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(cats, fontsize=6.0, color=C_INK)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_yticklabels(["0", "20", "40", "60", "80", "100"], fontfamily=FONT_MONO, fontsize=5.8)
    ax_b.set_ylabel("Success (%)")

    h_b = [
        Patch(facecolor=C_ORANGE, label="Planner alone"),
        Patch(facecolor=C_BLUE, label="VLA-0 alone"),
        Patch(facecolor=C_LIGHT, label="ASM (no depth feat.)"),
        Patch(facecolor=C_GREEN, label="Depth-aware ASM"),
        Line2D([0], [0], color=C_INK, marker="*", ms=4.8, lw=0, label="Oracle"),
    ]
    ax_b.legend(
        handles=h_b,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=5.4,
        columnspacing=0.8,
        handlelength=0.95,
        handletextpad=0.3,
        labelspacing=0.25,
    )

    fig.savefig(FIG_DIR / "fig3_depth_and_missing.pdf")
    plt.close(fig)


def make_fig4(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.00))
    en = data["energy_study"]
    g1 = data["pending_gap1"]["energy"]

    ax.set_xlim(-0.5, 10.6)
    ax.set_ylim(10, 111)
    _clean_axes(ax, grid_axis="both")
    _panel_header(ax, "Success vs. GPU energy", "\u2196 better", PILL_UP)

    def point(x: float, y: float, ci: list[float], marker: str, color: str, label: str, *, hollow: bool = False) -> None:
        ax.errorbar(
            x,
            y,
            xerr=[[x - ci[0]], [ci[1] - x]],
            fmt=marker,
            color=color,
            mfc="white" if hollow else color,
            mec=color if hollow else "white",
            ms=8.0 if marker == "*" else 5.2,
            mew=1.15 if hollow else 0.75,
            ecolor=color,
            elinewidth=1.0,
            capsize=2.0,
            zorder=4,
            label=label,
        )

    first = [
        ("clean", "planner", "s", C_ORANGE, "Rule planner"),
        ("harsh", "planner", "s", C_ORANGE, "Rule planner, harsh"),
        ("clean", "asm", "o", C_GREEN, "ASM with VLA-0"),
        ("harsh", "asm", "o", C_GREEN, "ASM with VLA-0, harsh"),
        ("clean", "vla0", "D", C_BLUE, "VLA-0 alone"),
    ]
    legend_items: list[Line2D] = []
    for cond, key, marker, color, label in first:
        p = en[cond][key]
        hollow = cond == "harsh"
        point(p["ctrl_kj"], p["success"], p["ci"], marker, color, label, hollow=hollow)
        legend_items.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                mfc="white" if hollow else color,
                mec=color,
                mew=1.0 if hollow else 0.6,
                ms=4.5,
                label=label,
            )
        )

    unified = [
        ("g1_energy_vlmplan_t1_clean", "P", C_ORANGE, False, "VLM-plan planner"),
        ("g1_energy_married_t1_clean", "*", C_PURPLE, False, "Unified system"),
        ("g1_energy_married_t1_harsh", "*", C_PURPLE, True, "Unified, harsh"),
        ("g1_energy_vlapl_t1_clean", "X", C_BLUE, False, "VLA-PL alone"),
    ]
    for key, marker, color, hollow, label in unified:
        p = g1[key]
        point(p["controller_gpu_kj"], p["success_pct"], p["controller_gpu_kj_ci"], marker, color, label, hollow=hollow)
        legend_items.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                mfc="white" if hollow else color,
                mec=color,
                mew=1.0 if hollow else 0.6,
                ms=6.5 if marker == "*" else 4.8,
                label=label,
            )
        )

    vla_pl, uni = g1["g1_energy_vlapl_t1_clean"], g1["g1_energy_married_t1_clean"]
    saving = 100.0 * (1.0 - uni["controller_gpu_kj"] / vla_pl["controller_gpu_kj"])
    vla0, asm = en["clean"]["vla0"], en["clean"]["asm"]

    arrows = [
        (
            vla_pl["controller_gpu_kj"],
            vla_pl["success_pct"],
            uni["controller_gpu_kj"],
            uni["success_pct"],
            saving,
            C_PURPLE,
            PILL_PURP,
            (5.75, 104.2),
            "arc3,rad=0.14",
        ),
        (
            vla0["ctrl_kj"],
            vla0["success"],
            asm["ctrl_kj"],
            asm["success"],
            asm["saving_vs_vla_pct"],
            C_GREEN,
            PILL_UP,
            (4.85, 67.2),
            "arc3,rad=0.0",
        ),
    ]
    for x0, y0, x1, y1, pct, color, pill_pal, (tx, ty), conn in arrows:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "lw": 0.85,
                "ls": (0, (3.5, 2.5)),
                "shrinkA": 5.5,
                "shrinkB": 6.5,
                "connectionstyle": conn,
            },
            zorder=3,
        )
        _pill(ax, tx, ty, f"\N{MINUS SIGN}{pct:.1f}% energy", pill_pal, fs=5.1, bold=True)

    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xticklabels(["0", "2", "4", "6", "8", "10"], fontfamily=FONT_MONO, fontsize=5.8)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_yticklabels(["40", "60", "80", "100"], fontfamily=FONT_MONO, fontsize=5.8)
    ax.set_xlabel("Controller GPU energy per episode (kJ)")
    ax.set_ylabel("Success (%)")
    ax.legend(
        handles=legend_items,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=C_CARD_EDGE,
        framealpha=0.95,
        fontsize=5.5,
        columnspacing=0.9,
        handlelength=1.0,
        handletextpad=0.35,
        borderpad=0.35,
        borderaxespad=0.25,
    )

    fig.savefig(FIG_DIR / "fig4_energy_pareto.pdf")
    plt.close(fig)


def main() -> None:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    print(f"Generated 4 vector PDF figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

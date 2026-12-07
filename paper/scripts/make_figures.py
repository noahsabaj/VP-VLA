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
DATA_PATH, FIG_DIR = PAPER_DIR / "data" / "verified_results.json", PAPER_DIR / "figures"

C_ORANGE, C_BLUE, C_GREEN, C_PURPLE = "#F97316", "#2563EB", "#059669", "#7C3AED"
C_SLATE, C_LIGHT, C_INK, C_MUTED = "#64748B", "#CBD5E1", "#111827", "#475569"
C_GRID, C_CARD_BG, C_CARD_EDGE = "#E5E7EB", "#F8FAFC", "#E2E8F0"
PILL_UP, PILL_WARN = ("#047857", "#ECFDF5", "#A7F3D0"), ("#B91C1C", "#FEF2F2", "#FECACA")
PILL_PURP, PILL_AMBER = ("#6D28D9", "#F5F3FF", "#DDD6FE"), ("#C2410C", "#FFF7ED", "#FED7AA")
FONT_SANS, FONT_MONO = ["Arial", "DejaVu Sans"], ["Menlo", "DejaVu Sans Mono"]
TEXT_WIDTH_IN, COLUMN_WIDTH_IN = 7.16, 3.50

_RC = {
    "font.family": "sans-serif", "font.sans-serif": FONT_SANS, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5, "axes.titlesize": 7.8,
    "axes.labelsize": 6.8, "axes.labelcolor": C_MUTED, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "xtick.color": C_MUTED, "ytick.color": C_MUTED, "legend.fontsize": 6.2, "text.color": C_INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.7, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": C_GRID, "grid.alpha": 0.9, "grid.linestyle": "-", "grid.linewidth": 0.55,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
_LEG_TOP = {"loc": "upper center", "bbox_to_anchor": (0.5, 1.01), "frameon": False, "handletextpad": 0.35}
_CARD_BOX = "round,pad=0.008,rounding_size=0.022"
_ZONE_BOX = "round,pad=0.008,rounding_size=0.028"
_PILL_BOX = "round,pad=0.22,rounding_size=0.45"
_ARROW_KW = {"arrowstyle": "->,head_width=0.17,head_length=0.22", "color": C_SLATE, "lw": 0.95}
_BAR_CURVE = [
    MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
    MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY,
]
_BAR_RECT = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]


def _clean_axes(ax, grid_axis: str = "y") -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="both", length=0, pad=3)
    ax.grid(False)
    ax.grid(True, axis=grid_axis, color=C_GRID, lw=0.55, alpha=0.85)


def _pill(ax, x: float, y: float, text: str, pal: tuple[str, str, str], *, fs: float = 5.4, **kw) -> None:
    fg, bg, ec = pal
    mono, bold = kw.pop("mono", True), kw.pop("bold", False)
    box = {"boxstyle": _PILL_BOX, "facecolor": bg, "edgecolor": ec, "linewidth": 0.65}
    ax.text(
        x, y, text, fontsize=fs, fontfamily=FONT_MONO if mono else FONT_SANS,
        fontweight="bold" if bold else "normal", color=fg, bbox=box,
        zorder=kw.pop("zorder", 6), ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw,
    )


def _panel_header(ax, title: str, badge: str | None = None, pal: tuple[str, str, str] = PILL_UP) -> None:
    ax.text(0.0, 1.045, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, fontweight="bold", color=C_INK)
    if badge:
        _pill(ax, 1.0, 1.055, badge, pal, fs=5.1, ha="right", va="bottom", transform=ax.transAxes)


def _rounded_bars(ax, xs, vals, w: float, color: str, *, label_color: str | None = "white", fs: float = 5.2) -> None:
    """Draw vertical bars with subtly rounded top corners and optional tabular value labels."""
    ymin, ymax = ax.get_ylim()
    xmin, xmax = ax.get_xlim()
    pos, (fw, fh) = ax.get_position(), ax.figure.get_size_inches()
    rx = min(w * 0.20, w * 0.45)
    ry_max = rx * ((pos.width * fw) / max(xmax - xmin, 1e-6)) / max((pos.height * fh) / max(ymax - ymin, 1e-6), 1e-6)
    for xc, h in zip(xs, vals, strict=True):
        x0, x1, ry = xc - w / 2, xc + w / 2, min(ry_max, max(h * 0.35, 0.0))
        if h <= 0 or ry <= 1e-6:
            path = MplPath([(x0, 0.0), (x0, h), (x1, h), (x1, 0.0), (x0, 0.0)], _BAR_RECT)
        else:
            verts = [(x0, 0), (x0, h - ry), (x0, h), (x0 + rx, h), (x1 - rx, h), (x1, h), (x1, h - ry), (x1, 0), (x0, 0)]
            path = MplPath(verts, _BAR_CURVE)
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", zorder=3))
        if label_color is None:
            continue
        if h >= 20.0:
            kw = {"va": "top", "rotation": 90, "fontsize": fs, "fontweight": "bold", "color": label_color}
            ax.text(xc, h - 2.6, f"{h:.1f}", ha="center", fontfamily=FONT_MONO, zorder=4, **kw)
        else:
            ax.text(xc, h + 1.6, f"{h:.1f}", ha="center", va="bottom", fontsize=fs - 0.1, fontfamily=FONT_MONO, color=C_INK, zorder=4)


def _set_mono_ticks(ax, xticks, xlabels, yticks, *, x_fs: float = 6.0, x_mono: bool = False) -> None:
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=x_fs, color=C_MUTED if x_mono else C_INK, fontfamily=FONT_MONO if x_mono else FONT_SANS)
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(t) for t in yticks], fontfamily=FONT_MONO, fontsize=5.8)


def _card(ax, x, y, w, h, title, sub, fc, ec, accent, *, fs_t=5.3, fs_s=4.8, mono=False) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=_CARD_BOX, facecolor=fc, edgecolor=ec, lw=0.9, zorder=3))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=accent, zorder=4)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs_s, fontfamily=FONT_MONO if mono else FONT_SANS, color=C_MUTED, zorder=4)


def _arrow(ax, x0, y0, x1, y1, label="", dx=0.0, dy=0.0) -> None:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=_ARROW_KW, zorder=4)
    if label:
        ax.text(0.5 * (x0 + x1) + dx, 0.5 * (y0 + y1) + dy, label, ha="center", va="center", fontsize=5.2, fontfamily=FONT_MONO, color=C_MUTED, zorder=5)


def make_fig1(data: dict) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.94), gridspec_kw={"width_ratios": [1.02, 1.20]})
    fig.subplots_adjust(wspace=0.19)
    ax_l.set_xlim(-0.02, 1.02)
    ax_l.set_ylim(-0.02, 1.02)
    ax_l.axis("off")
    _panel_header(ax_l, "(a) Co-adaptive couplings")

    en = data["pending_gap1"]["energy"]
    pe, ve = en["g1_energy_vlmplan_t1_clean"], en["g1_energy_vlapl_t1_clean"]
    for y, h, fc, ec in ((0.67, 0.33, "#FFFBF5", "#FED7AA"), (-0.01, 0.62, C_CARD_BG, C_CARD_EDGE)):
        ax_l.add_patch(FancyBboxPatch((-0.01, y), 1.02, h, boxstyle=_ZONE_BOX, facecolor=fc, edgecolor=ec, lw=0.7, zorder=1))

    _pill(ax_l, 0.015, 0.945, "OFFLINE: PLANNER TEACHES POLICY", PILL_AMBER, fs=4.7, ha="left", bold=True)
    _card(ax_l, 0.015, 0.70, 0.505, 0.185, "Planner (rule/VP, SAM 3.1, MPlib)", "2,006 rollouts \u00d7 5 wordings", "white", "#FDBA74", "#C2410C", fs_t=5.0, fs_s=4.7, mono=True)
    _card(ax_l, 0.675, 0.70, 0.31, 0.185, "Policy VLA-PL", "fine-tuned VP-VLA", "white", "#93C5FD", "#1D4ED8")
    _arrow(ax_l, 0.532, 0.792, 0.662, 0.792, "train", dy=0.052)

    _pill(ax_l, 0.015, 0.555, "ONLINE: FRAME-0 ASM ROUTES EPISODE", PILL_UP, fs=4.7, ha="left", bold=True)
    _card(ax_l, 0.015, 0.305, 0.465, 0.185, "First look at frame 0", "plan found, path, valid depth", "white", "#CBD5E1", C_INK, fs_s=4.7)
    _card(ax_l, 0.655, 0.305, 0.33, 0.185, "ASM: gate + score", "P(plan) \u2265 P(policy)?", "#FAF5FF", "#C4B5FD", "#6D28D9", fs_t=5.2, fs_s=4.6, mono=True)
    _arrow(ax_l, 0.492, 0.397, 0.642, 0.397, "features", dy=0.052)

    _card(ax_l, 0.015, 0.025, 0.455, 0.185, "Planner runs episode", f"{pe['controller_gpu_kj']:.2f} kJ \u00b7 {pe['mean_seconds']:.1f} s", "#FFF7ED", "#FDBA74", "#C2410C", fs_t=5.5, fs_s=5.0, mono=True)
    _card(ax_l, 0.555, 0.025, 0.43, 0.185, "VLA-PL runs episode", f"{ve['controller_gpu_kj']:.2f} kJ \u00b7 {ve['mean_seconds']:.1f} s", "#EFF6FF", "#93C5FD", "#1D4ED8", fs_t=5.5, fs_s=5.0, mono=True)
    _arrow(ax_l, 0.70, 0.292, 0.36, 0.222, "yes", dx=-0.10, dy=0.012)
    _arrow(ax_l, 0.84, 0.292, 0.84, 0.222, "no", dx=0.045)

    cells = data["pending_gap1"]["cells"]
    regimes = ["$T_1$\nclean", "$T_1$\nharsh", "$T_1$\nmiss.", "$T_2$\nreword.", "$T_3$\nharsh", "$T_5$\nunseen"]
    keys = ["T1_clean", "T1_harsh", "T1_miss", "T2", "T3_harsh", "T5_clean"]
    x, w = np.arange(len(regimes)), 0.265
    ax_r.set_xlim(-0.52, len(regimes) - 0.48)
    ax_r.set_ylim(0, 118)
    _clean_axes(ax_r)
    _panel_header(ax_r, "(b) Controllers vs. unified system", "\u2191 higher is better")

    for i, (field, color) in enumerate((("vlmplan_pct", C_ORANGE), ("vlapl_pct", C_BLUE), ("married_asm_pct", C_GREEN))):
        _rounded_bars(ax_r, x + (i - 1) * w, [cells[k][field] for k in keys], w, color)
    for xi, k in zip(x, keys, strict=True):
        ax_r.plot([xi + 0.52 * w, xi + 1.48 * w], [cells[k]["oracle_pct"]] * 2, color=C_INK, lw=1.15, solid_capstyle="round", zorder=5)
    ax_r.plot(x + w, [cells[k]["oracle_pct"] + 3.2 for k in keys], "*", ms=4.6, color=C_INK, zorder=5)

    _set_mono_ticks(ax_r, x, regimes, [0, 20, 40, 60, 80, 100])
    ax_r.set_ylabel("Success (%)")
    handles = [
        Patch(facecolor=C_ORANGE, label="Planner"), Patch(facecolor=C_BLUE, label="VLA-PL"),
        Patch(facecolor=C_GREEN, label="Unified (ours)"), Line2D([0], [0], color=C_INK, marker="*", ms=4.8, lw=0, label="Oracle"),
    ]
    ax_r.legend(handles=handles, ncol=4, fontsize=5.9, columnspacing=1.0, handlelength=1.0, **_LEG_TOP)
    fig.savefig(FIG_DIR / "fig1_overview.pdf")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.88), gridspec_kw={"width_ratios": [1.03, 1.0]})
    fig.subplots_adjust(wspace=0.17)

    tab = data["marriage_study"]["table"]
    names = ["VLA-0", "VLA-S", "VLA-P", "VLA-PL", "VLA-PLT", "VLA-PLTD"]
    sublabels = ["released", "self", "planner", "+lang.", "+target.", "+DAgger"]
    x, w = np.arange(len(names)), 0.36
    ax_a.set_xlim(-0.55, len(names) - 0.45)
    ax_a.set_ylim(0, 126)
    _clean_axes(ax_a)
    _panel_header(ax_a, "(a) Planner-to-policy distillation", "\u2191 higher is better")
    ax_a.axvspan(2.55, 3.45, ymin=0.0, ymax=0.84, facecolor="#EFF6FF", alpha=0.65, zorder=1)

    _rounded_bars(ax_a, x - w / 2, [tab[m]["T1"] for m in names], w, C_BLUE)
    _rounded_bars(ax_a, x + w / 2, [tab[m]["T2"] for m in names], w, C_GREEN)
    ax_a.axhline(tab["planner_vp_clean"]["T2"], ls=":", color=C_ORANGE, lw=1.1, zorder=2)
    ax_a.axhline(tab["small_policy"]["T1"], ls="--", color=C_SLATE, lw=0.95, zorder=2)
    _pill(ax_a, 3.0, 91.5, "+23.1 pp vs VLA-S", PILL_UP, fs=4.9, bold=True)

    _set_mono_ticks(ax_a, x, names, [0, 20, 40, 60, 80, 100], x_fs=5.8)
    for xi, sub in zip(x, sublabels, strict=True):
        ax_a.text(xi, -0.125, sub, transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=4.9, color=C_SLATE)
    ax_a.set_ylabel("Success (%)")
    h_a = [
        Patch(facecolor=C_BLUE, label="$T_1$ standard"), Patch(facecolor=C_GREEN, label="$T_2$ reworded"),
        Line2D([0], [0], color=C_ORANGE, ls=":", lw=1.1, label=f"VP-marks $T_2$ ({tab['planner_vp_clean']['T2']:.1f})"),
        Line2D([0], [0], color=C_SLATE, ls="--", lw=0.95, label=f"Small policy $T_1$ ({tab['small_policy']['T1']:.1f})"),
    ]
    ax_a.legend(handles=h_a, ncol=2, fontsize=5.6, columnspacing=0.9, handlelength=1.1, labelspacing=0.25, **_LEG_TOP)

    ic, rates = data["marriage_study"]["instruction_controls_t1_96"], data["instruction_study"]["rates"]
    conds = ["Own\ninstr.", "Blank\ninstr.", "Wrong\ninstr.", "Trained\npairings", "New\npairings", "Following\nscore"]
    choice = ("trained", "new", "following_score")
    v0 = [ic["vla0_own"], ic["vla0_blank"], ic["vla0_wrong"], *[rates["VLA-0"][f] for f in choice]]
    vpl = [ic["vlapl_own"], ic["vlapl_blank"], ic["vlapl_wrong"], *[rates["VLA-PL"][f] for f in choice]]
    xc = np.arange(len(conds))
    ax_b.set_xlim(-0.55, len(conds) - 0.45)
    ax_b.set_ylim(0, 126)
    _clean_axes(ax_b)
    _panel_header(ax_b, "(b) Instruction controls", "\u2191 higher is better")
    ax_b.axvspan(2.5, 5.55, ymin=0.0, ymax=0.89, facecolor=C_CARD_BG, zorder=0)
    ax_b.axvline(2.5, color="#CBD5E1", lw=0.8, ls="--", zorder=2)

    _rounded_bars(ax_b, xc - w / 2, v0, w, C_LIGHT, label_color=C_INK, fs=5.1)
    _rounded_bars(ax_b, xc + w / 2, vpl, w, C_BLUE, fs=5.1)
    ax_b.text(1.0, 102.5, "$T_1$ scenes (one task/scene)", fontsize=5.5, ha="center", color=C_SLATE, fontweight="bold")
    ax_b.text(4.0, 102.5, "Choice scenes (2 targets)", fontsize=5.5, ha="center", color=C_BLUE, fontweight="bold")

    _set_mono_ticks(ax_b, xc, conds, [0, 20, 40, 60, 80, 100], x_fs=5.8)
    ax_b.set_ylabel("Success or score (%)")
    h_b = [Patch(facecolor=C_LIGHT, label="VLA-0 (released)"), Patch(facecolor=C_BLUE, label="VLA-PL (ours)")]
    ax_b.legend(handles=h_b, ncol=2, fontsize=5.8, columnspacing=1.2, handlelength=1.0, **_LEG_TOP)
    fig.savefig(FIG_DIR / "fig2_distillation_and_instructions.pdf")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.88), gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.subplots_adjust(wspace=0.19)

    levels = data["depth_sweep"]["levels"]
    scales = [lv["scale"] for lv in levels]
    asm_y, plan_y, vla_y = [lv["asm"] for lv in levels], [lv["vlmplan"] for lv in levels], [lv["vla0"] for lv in levels]
    best_single = [max(p, v) for p, v in zip(plan_y, vla_y, strict=True)]

    ax_a.set_xlim(-0.08, 2.08)
    ax_a.set_ylim(8, 100)
    _clean_axes(ax_a)
    _panel_header(ax_a, "(a) Depth-noise sweep", "\u2191 higher is better")
    ax_a.fill_between(
        scales, best_single, asm_y, where=[a >= b for a, b in zip(asm_y, best_single, strict=True)],
        interpolate=True, facecolor="#D1FAE5", alpha=0.55, zorder=2,
    )
    for ys, color, mk, ms, lw, ls, label, zo in (
        ([lv["oracle"] for lv in levels], C_INK, "^", 3.8, 1.0, "--", "Oracle", 4),
        (asm_y, C_GREEN, "o", 4.6, 1.8, "-", "ASM (ours)", 5),
        (plan_y, C_ORANGE, "s", 3.9, 1.35, "-", "Planner alone", 4),
        (vla_y, C_BLUE, "D", 3.7, 1.3, "-", "VLA-0 alone", 4),
    ):
        ax_a.plot(scales, ys, color=color, ls=ls, marker=mk, ms=ms, mec="white", mew=0.75 if zo == 5 else 0.6, lw=lw, label=label, zorder=zo)

    by_scale = {lv["scale"]: lv for lv in levels}
    harsh, double = by_scale[1.0], by_scale[2.0]
    ax_a.annotate("", xy=(1.0, harsh["asm"] + 1.5), xytext=(1.22, 82.0), arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9}, zorder=5)
    _pill(ax_a, 1.48, 86.0, f"{harsh['gain_pp']:+.1f} pp vs best", PILL_UP, fs=5.0, bold=True)
    ax_a.annotate("", xy=(2.0, double["asm"] - 1.5), xytext=(1.78, 35.0), arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 0.85}, zorder=5)
    _pill(ax_a, 1.64, 30.5, f"{double['gain_pp']:+.1f} pp".replace("-", "\N{MINUS SIGN}"), PILL_WARN, fs=5.0, bold=True)

    ax_a.set_xlabel("Depth-noise level (1 = harsh)")
    ax_a.set_ylabel("Success (%)")
    _set_mono_ticks(ax_a, [0.0, 0.5, 1.0, 1.5, 2.0], ["0.0", "0.5", "1.0", "1.5", "2.0"], [20, 40, 60, 80, 100], x_fs=5.8, x_mono=True)
    ax_a.legend(loc="lower left", frameon=False, fontsize=5.7, handlelength=1.4, labelspacing=0.25)

    bd, ov = data["missing_depth"]["breakdown"], data["missing_depth"]["overall"]
    with_d, without_d = bd["target_with_depth"], bd["target_without_depth"]
    cats = [f"Target has depth\n({with_d['n']} eps.)", f"Target has no depth\n({without_d['n']} eps.)", "All\n(400 eps.)"]
    xc, wm = np.arange(len(cats)), 0.195
    ax_b.set_xlim(-0.52, len(cats) - 0.48)
    ax_b.set_ylim(0, 134)
    _clean_axes(ax_b)
    _panel_header(ax_b, "(b) Missing target depth", "\u2191 higher is better")

    rows = [
        ("Planner alone", C_ORANGE, [with_d["vlmplan"], without_d["vlmplan"], ov["vlmplan"]["all"]]),
        ("VLA-0 alone", C_BLUE, [with_d["vla0"], without_d["vla0"], ov["vla0"]["all"]]),
        ("ASM (no depth feat.)", C_LIGHT, [with_d["clean_asm"], without_d["clean_asm"], ov["clean_asm_no_depth_feat"]["all"]]),
        ("Depth-aware ASM", C_GREEN, [with_d["depth_aware_asm"], without_d["depth_aware_asm"], ov["depth_aware_asm"]["all"]]),
    ]
    for i, (_lbl, color, vals) in enumerate(rows):
        _rounded_bars(ax_b, xc + (i - 1.5) * wm, vals, wm, color, label_color=C_INK if color == C_LIGHT else "white")
    oracle = [with_d["oracle"], without_d["oracle"], ov["oracle"]["all"]]
    for xi, o in zip(xc, oracle, strict=True):
        ax_b.plot([xi + wm, xi + 2 * wm], [o, o], color=C_INK, lw=1.15, solid_capstyle="round", zorder=5)
    ax_b.plot(xc + 1.5 * wm, [o + 3.2 for o in oracle], "*", ms=4.6, color=C_INK, zorder=5)

    _set_mono_ticks(ax_b, xc, cats, [0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Success (%)")
    h_b = [Patch(facecolor=c, label=lbl) for lbl, c, _ in rows] + [Line2D([0], [0], color=C_INK, marker="*", ms=4.8, lw=0, label="Oracle")]
    ax_b.legend(handles=h_b, ncol=3, fontsize=5.4, columnspacing=0.8, handlelength=0.95, labelspacing=0.25, **{**_LEG_TOP, "handletextpad": 0.3})
    fig.savefig(FIG_DIR / "fig3_depth_and_missing.pdf")
    plt.close(fig)


def make_fig4(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.00))
    en, g1 = data["energy_study"], data["pending_gap1"]["energy"]
    ax.set_xlim(-0.5, 10.6)
    ax.set_ylim(10, 111)
    _clean_axes(ax, grid_axis="both")
    _panel_header(ax, "Success vs. GPU energy", "\u2196 better")

    legend_items: list[Line2D] = []

    def add_pt(x: float, y: float, ci: list[float], mk: str, color: str, label: str, *, hollow: bool = False, lms: float = 4.5) -> None:
        fc = "white" if hollow else color
        ec = color if hollow else "white"
        ax.errorbar(
            x, y, xerr=[[x - ci[0]], [ci[1] - x]], fmt=mk, color=color, mfc=fc, mec=ec,
            ms=8.0 if mk == "*" else 5.2, mew=1.15 if hollow else 0.75, ecolor=color, elinewidth=1.0, capsize=2.0, zorder=4,
        )
        legend_items.append(Line2D([0], [0], marker=mk, color="none", mfc=fc, mec=color, mew=1.0 if hollow else 0.6, ms=lms, label=label))

    for cond, key, mk, color, label in (
        ("clean", "planner", "s", C_ORANGE, "Rule planner"),
        ("harsh", "planner", "s", C_ORANGE, "Rule planner, harsh"),
        ("clean", "asm", "o", C_GREEN, "ASM with VLA-0"),
        ("harsh", "asm", "o", C_GREEN, "ASM with VLA-0, harsh"),
        ("clean", "vla0", "D", C_BLUE, "VLA-0 alone"),
    ):
        p = en[cond][key]
        add_pt(p["ctrl_kj"], p["success"], p["ci"], mk, color, label, hollow=cond == "harsh", lms=4.5)

    for key, mk, color, hollow, label in (
        ("g1_energy_vlmplan_t1_clean", "P", C_ORANGE, False, "VLM-plan planner"),
        ("g1_energy_married_t1_clean", "*", C_PURPLE, False, "Unified system"),
        ("g1_energy_married_t1_harsh", "*", C_PURPLE, True, "Unified, harsh"),
        ("g1_energy_vlapl_t1_clean", "X", C_BLUE, False, "VLA-PL alone"),
    ):
        p = g1[key]
        add_pt(p["controller_gpu_kj"], p["success_pct"], p["controller_gpu_kj_ci"], mk, color, label, hollow=hollow, lms=6.5 if mk == "*" else 4.8)

    vla_pl, uni = g1["g1_energy_vlapl_t1_clean"], g1["g1_energy_married_t1_clean"]
    vla0, asm = en["clean"]["vla0"], en["clean"]["asm"]
    saving = 100.0 * (1.0 - uni["controller_gpu_kj"] / vla_pl["controller_gpu_kj"])
    for x0, y0, x1, y1, pct, color, pal, (tx, ty), conn in (
        (vla_pl["controller_gpu_kj"], vla_pl["success_pct"], uni["controller_gpu_kj"], uni["success_pct"], saving, C_PURPLE, PILL_PURP, (5.75, 104.2), "arc3,rad=0.14"),
        (vla0["ctrl_kj"], vla0["success"], asm["ctrl_kj"], asm["success"], asm["saving_vs_vla_pct"], C_GREEN, PILL_UP, (4.85, 67.2), "arc3,rad=0.0"),
    ):
        ap = {"arrowstyle": "->", "color": color, "lw": 0.85, "ls": (0, (3.5, 2.5)), "shrinkA": 5.5, "shrinkB": 6.5, "connectionstyle": conn}
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=ap, zorder=3)
        _pill(ax, tx, ty, f"\N{MINUS SIGN}{pct:.1f}% energy", pal, fs=5.1, bold=True)

    _set_mono_ticks(ax, [0, 2, 4, 6, 8, 10], ["0", "2", "4", "6", "8", "10"], [40, 60, 80, 100], x_fs=5.8, x_mono=True)
    ax.set_xlabel("Controller GPU energy per episode (kJ)")
    ax.set_ylabel("Success (%)")
    leg_kw = {"loc": "lower center", "ncol": 2, "frameon": True, "facecolor": "white", "edgecolor": C_CARD_EDGE, "framealpha": 0.95, "fontsize": 5.5, "columnspacing": 0.9, "handlelength": 1.0, "handletextpad": 0.35, "borderpad": 0.35, "borderaxespad": 0.25}
    ax.legend(handles=legend_items, **leg_kw)
    fig.savefig(FIG_DIR / "fig4_energy_pareto.pdf")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(_RC)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4):
        fn(data)
    print(f"Generated 4 vector PDF figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

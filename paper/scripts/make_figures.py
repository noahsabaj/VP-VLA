"""Generate the paper's four vector PDF figures from verified_results.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

PAPER_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PAPER_DIR / "data" / "verified_results.json"
FIG_DIR = PAPER_DIR / "figures"

# Colorblind-safe Okabe-Ito-inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#7A5195"
C_GRAY = "#5C646C"
C_LIGHT = "#9CA3AF"
C_DARK = "#1F2933"

TEXT_WIDTH_IN = 7.16  # IEEE two-column text width: figures are drawn at their printed size
COLUMN_WIDTH_IN = 3.5


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,  # TrueType: IEEE PDF checks reject Type 3 fonts
            "ps.fonttype": 42,
            "font.size": 8.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def _draw_box(ax, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = C_DARK, fs: float = 6.4) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.0,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=C_DARK, linespacing=1.25)


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, label: str = "", dx: float = 0.0, dy: float = 0.0) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "->,head_width=0.18,head_length=0.22", "color": C_DARK, "lw": 1.0},
    )
    if label:
        ax.text(0.5 * (x0 + x1) + dx, 0.5 * (y0 + y1) + dy, label, ha="center", va="center", fontsize=6.2, color=C_DARK)


def _label_bars(ax, bars, fs: float = 5.8, dy: float = 1.0, dx: float = 0.0) -> None:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + dy, f"{h:.1f}", ha="center", va="bottom", fontsize=fs)


def _legend_on_top(ax, ncol: int, fs: float = 6.4) -> None:
    """A legend in the empty band above the bars (the y-limit leaves room for it)."""
    ax.legend(loc="upper center", ncol=ncol, frameon=False, fontsize=fs, columnspacing=1.2, handlelength=1.5)


def make_fig1(data: dict) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.92), gridspec_kw={"width_ratios": [1.0, 1.22]})
    fig.subplots_adjust(wspace=0.2)

    ax_l.set_xlim(-0.01, 1.01)
    ax_l.set_ylim(-0.03, 1.0)
    ax_l.axis("off")
    ax_l.grid(False)
    ax_l.set_title("(a) The two couplings", fontweight="bold", pad=4)

    en = data["pending_gap1"]["energy"]
    plan_e, vla_e = en["g1_energy_vlmplan_t1_clean"], en["g1_energy_vlapl_t1_clean"]
    head = {"fontsize": 6.4, "style": "italic", "color": C_GRAY, "va": "center"}

    ax_l.text(0.0, 0.96, "Offline: the planner teaches the policy", **head)
    _draw_box(
        ax_l,
        0.00,
        0.70,
        0.54,
        0.19,
        "Planner (rule/VP, SAM 3.1, MPlib)\n2,006 rollouts \u00d7 5 wordings",
        "#FFF1E5",
        C_ORANGE,
        fs=5.4,
    )
    _draw_box(ax_l, 0.66, 0.70, 0.34, 0.19, "Policy VLA-PL\n(fine-tuned VP-VLA)", "#E6F2FA", C_BLUE, fs=6.0)
    _arrow(ax_l, 0.555, 0.795, 0.645, 0.795, "train", dy=0.055)

    ax_l.text(0.0, 0.60, "Online: the ASM gives each episode to one controller", **head)
    _draw_box(
        ax_l,
        0.00,
        0.34,
        0.50,
        0.19,
        "Planner's first look at frame 0:\nplan found, path, valid depth",
        "#F3F4F6",
        C_GRAY,
        fs=6.0,
    )
    _draw_box(ax_l, 0.66, 0.34, 0.34, 0.19, "ASM: gate, then\nP(plan) \u2265 P(policy)?", "#EFE8F6", C_PURPLE, fs=6.0)
    _arrow(ax_l, 0.515, 0.435, 0.645, 0.435, "features", dy=0.055)

    _draw_box(
        ax_l,
        0.00,
        0.00,
        0.44,
        0.19,
        f"Planner runs the episode\n{plan_e['controller_gpu_kj']:.2f} kJ, {plan_e['mean_seconds']:.1f} s",
        "#FFF1E5",
        C_ORANGE,
        fs=6.0,
    )
    _draw_box(
        ax_l,
        0.58,
        0.00,
        0.42,
        0.19,
        f"VLA-PL runs the episode\n{vla_e['controller_gpu_kj']:.2f} kJ, {vla_e['mean_seconds']:.1f} s",
        "#E6F2FA",
        C_BLUE,
        fs=6.0,
    )
    _arrow(ax_l, 0.72, 0.325, 0.38, 0.205, "yes", dx=-0.10, dy=0.012)
    _arrow(ax_l, 0.86, 0.325, 0.86, 0.205, "no", dx=0.045)

    cells = data["pending_gap1"]["cells"]
    regimes = ["$T_1$ clean", "$T_1$ harsh", "$T_1$ missing\ndepth", "$T_2$\nreworded", "$T_3$ harsh", "$T_5$ unseen"]
    keys = ["T1_clean", "T1_harsh", "T1_miss", "T2", "T3_harsh", "T5_clean"]
    series = [
        ("vlmplan_pct", "VLM-plan planner", C_ORANGE),
        ("vlapl_pct", "VLA-PL", C_BLUE),
        ("married_asm_pct", "Unified system", C_GREEN),
    ]
    x = np.arange(len(regimes))
    w = 0.27
    for i, (field, label, color) in enumerate(series):
        vals = [cells[k][field] for k in keys]
        bars = ax_r.bar(x + (i - 1) * w, vals, w, label=label, color=color)
        for bar, v in zip(bars, vals, strict=True):
            ax_r.text(
                bar.get_x() + bar.get_width() / 2,
                v - 2.5,
                f"{v:.1f}",
                ha="center",
                va="top",
                rotation=90,
                fontsize=5.8,
                fontweight="bold",
                color="white",
            )
    for xi, k in zip(x, keys, strict=True):
        ax_r.plot([xi + 0.5 * w, xi + 1.5 * w], [cells[k]["oracle_pct"]] * 2, color=C_DARK, lw=1.1, zorder=5)
    ax_r.plot(x + w, [cells[k]["oracle_pct"] + 3.4 for k in keys], "*", ms=5.0, color=C_DARK, zorder=5, label="Oracle")

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(regimes, fontsize=6.6)
    ax_r.set_ylim(0, 121)
    ax_r.set_yticks([0, 20, 40, 60, 80, 100])
    ax_r.set_ylabel("Success (%)")
    ax_r.grid(axis="x", visible=False)
    ax_r.set_title("(b) Each controller alone and the unified system", fontweight="bold", pad=4)
    handles, names = ax_r.get_legend_handles_labels()
    order = [*range(1, len(handles)), 0]  # the oracle's marker last
    ax_r.legend(
        [handles[i] for i in order],
        [names[i] for i in order],
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=6.2,
        columnspacing=1.2,
        handlelength=1.5,
    )

    fig.savefig(FIG_DIR / "fig1_overview.pdf")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.82), gridspec_kw={"width_ratios": [1.0, 1.0]})
    fig.subplots_adjust(wspace=0.18)

    tab = data["marriage_study"]["table"]
    names = ["VLA-0", "VLA-S", "VLA-P", "VLA-PL", "VLA-PLT", "VLA-PLTD"]
    x = np.arange(len(names))
    w = 0.37
    bars1 = ax_a.bar(x - w / 2, [tab[m]["T1"] for m in names], w, label="$T_1$ standard", color=C_BLUE)
    bars2 = ax_a.bar(x + w / 2, [tab[m]["T2"] for m in names], w, label="$T_2$ reworded", color=C_GREEN)
    _label_bars(ax_a, bars1, fs=5.1, dy=1.2, dx=-0.025)
    _label_bars(ax_a, bars2, fs=5.1, dy=1.2, dx=0.025)
    ax_a.axhline(
        tab["planner_vp_clean"]["T2"],
        linestyle=":",
        color=C_ORANGE,
        lw=1.1,
        label=f"VP-marks planner, $T_2$ ({tab['planner_vp_clean']['T2']:.1f})",
    )
    ax_a.axhline(
        tab["small_policy"]["T1"],
        linestyle="--",
        color=C_GRAY,
        lw=1.0,
        label=f"Small policy, $T_1$ ({tab['small_policy']['T1']:.1f})",
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(names, fontsize=6.0)
    ax_a.set_ylim(0, 128)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Success (%)")
    ax_a.grid(axis="x", visible=False)
    ax_a.set_title("(a) Planner-to-policy distillation", fontweight="bold", pad=4)
    _legend_on_top(ax_a, ncol=2, fs=6.2)

    ic = data["marriage_study"]["instruction_controls_t1_96"]
    rates = data["instruction_study"]["rates"]
    conds = ["Own\ninstr.", "Blank\ninstr.", "Wrong\ninstr.", "Trained\npairings", "New\npairings", "Following\nscore"]
    choice = ["trained", "new", "following_score"]
    v0 = [ic["vla0_own"], ic["vla0_blank"], ic["vla0_wrong"], *[rates["VLA-0"][f] for f in choice]]
    vpl = [ic["vlapl_own"], ic["vlapl_blank"], ic["vlapl_wrong"], *[rates["VLA-PL"][f] for f in choice]]
    xc = np.arange(len(conds))
    _label_bars(ax_b, ax_b.bar(xc - w / 2, v0, w, label="VLA-0", color=C_LIGHT), fs=5.6)
    _label_bars(ax_b, ax_b.bar(xc + w / 2, vpl, w, label="VLA-PL", color=C_BLUE), fs=5.6)
    ax_b.axvline(2.5, color=C_GRAY, lw=0.7, ls=":")
    ax_b.text(1.0, 104, "$T_1$ scenes (one task per scene)", fontsize=6.2, ha="center", color=C_GRAY)
    ax_b.text(4.0, 104, "Choice scenes", fontsize=6.2, ha="center", color=C_GRAY)
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(conds, fontsize=6.4)
    ax_b.set_ylim(0, 128)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Success or score (%)")
    ax_b.grid(axis="x", visible=False)
    ax_b.set_title("(b) Instruction controls", fontweight="bold", pad=4)
    _legend_on_top(ax_b, ncol=2, fs=6.2)

    fig.savefig(FIG_DIR / "fig2_distillation_and_instructions.pdf")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.82), gridspec_kw={"width_ratios": [1.0, 1.1]})
    fig.subplots_adjust(wspace=0.2)

    levels = data["depth_sweep"]["levels"]
    scales = [lv["scale"] for lv in levels]
    ax_a.plot(scales, [lv["oracle"] for lv in levels], color=C_DARK, ls="--", marker="^", ms=3.6, lw=1.0, label="Oracle")
    ax_a.plot(scales, [lv["asm"] for lv in levels], color=C_GREEN, marker="o", ms=4.2, lw=1.6, label="ASM")
    ax_a.plot(
        scales,
        [lv["vlmplan"] for lv in levels],
        color=C_ORANGE,
        marker="s",
        ms=3.8,
        lw=1.3,
        label="VLM-plan planner alone",
    )
    ax_a.plot(scales, [lv["vla0"] for lv in levels], color=C_BLUE, marker="d", ms=3.8, lw=1.3, label="VLA-0 alone")

    by_scale = {lv["scale"]: lv for lv in levels}
    harsh, double = by_scale[1.0], by_scale[2.0]
    ax_a.annotate(
        f"{harsh['gain_pp']:+.1f} pp on the\nbetter controller",
        xy=(1.0, harsh["asm"]),
        xytext=(1.12, 76),
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
        fontsize=6.2,
        color=C_DARK,
    )
    ax_a.annotate(
        f"{double['gain_pp']:+.1f} pp".replace("-", "\N{MINUS SIGN}"),
        xy=(2.0, double["asm"]),
        xytext=(1.72, 33),
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.8},
        fontsize=6.2,
        color=C_DARK,
    )
    ax_a.set_xlabel("Depth-noise level (1 = harsh)")
    ax_a.set_ylabel("Success (%)")
    ax_a.set_ylim(8, 98)
    ax_a.set_title("(a) Depth-noise sweep", fontweight="bold", pad=4)
    ax_a.legend(loc="lower left", frameon=False, fontsize=6.4)

    bd = data["missing_depth"]["breakdown"]
    ov = data["missing_depth"]["overall"]
    with_d, without_d = bd["target_with_depth"], bd["target_without_depth"]
    cats = [
        f"Target has depth\n({with_d['n']} episodes)",
        f"Target has no depth\n({without_d['n']} episodes)",
        "All\n(400 episodes)",
    ]
    xc = np.arange(len(cats))
    wm = 0.2
    rows = [
        ("VLM-plan planner alone", C_ORANGE, [with_d["vlmplan"], without_d["vlmplan"], ov["vlmplan"]["all"]]),
        ("VLA-0 alone", C_BLUE, [with_d["vla0"], without_d["vla0"], ov["vla0"]["all"]]),
        (
            "ASM without depth features",
            C_LIGHT,
            [with_d["clean_asm"], without_d["clean_asm"], ov["clean_asm_no_depth_feat"]["all"]],
        ),
        (
            "Depth-aware ASM",
            C_GREEN,
            [with_d["depth_aware_asm"], without_d["depth_aware_asm"], ov["depth_aware_asm"]["all"]],
        ),
    ]
    for i, (label, color, vals) in enumerate(rows):
        bars = ax_b.bar(xc + (i - 1.5) * wm, vals, wm, label=label, color=color)
        for bar, v in zip(bars, vals, strict=True):
            if v >= 20.0:
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2,
                    v - 2.5,
                    f"{v:.1f}",
                    ha="center",
                    va="top",
                    rotation=90,
                    fontsize=5.6,
                    fontweight="bold",
                    color="white" if color != C_LIGHT else C_DARK,
                )
            else:
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 1.5,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.4,
                    color=C_DARK,
                )
    oracle = [with_d["oracle"], without_d["oracle"], ov["oracle"]["all"]]
    for xi, o in zip(xc, oracle, strict=True):
        ax_b.plot([xi + wm, xi + 2 * wm], [o, o], color=C_DARK, lw=1.2, zorder=5)
    ax_b.plot(xc + 1.5 * wm, [o + 3.2 for o in oracle], "*", ms=4.6, color=C_DARK, zorder=5, label="Oracle")

    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(cats)
    ax_b.set_ylim(0, 144)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Success (%)")
    ax_b.grid(axis="x", visible=False)
    ax_b.set_title("(b) Missing target depth", fontweight="bold", pad=4)
    ax_b.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=6.3,
        columnspacing=1.1,
        handlelength=1.4,
        labelspacing=0.25,
        borderaxespad=0.15,
    )

    fig.savefig(FIG_DIR / "fig3_depth_and_missing.pdf")
    plt.close(fig)


def make_fig4(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.02))
    en = data["energy_study"]
    g1 = data["pending_gap1"]["energy"]

    def point(x: float, y: float, ci: list[float], marker: str, color: str, label: str, *, hollow: bool = False) -> None:
        ax.errorbar(
            x,
            y,
            xerr=[[x - ci[0]], [ci[1] - x]],
            fmt=marker,
            color=color,
            mfc="white" if hollow else color,
            ms=7.5 if marker == "*" else 4.8,
            mew=1.1,
            capsize=1.8,
            lw=0.9,
            zorder=4,
            label=label,
        )

    # First study: the rule planner and VLA-0. Filled markers: clean depth; hollow: harsh depth.
    first = [
        ("clean", "planner", "s", C_ORANGE, "Rule planner"),
        ("harsh", "planner", "s", C_ORANGE, "Rule planner, harsh"),
        ("clean", "asm", "o", C_GREEN, "ASM with VLA-0"),
        ("harsh", "asm", "o", C_GREEN, "ASM with VLA-0, harsh"),
        ("clean", "vla0", "D", C_BLUE, "VLA-0 alone"),
    ]
    for cond, key, marker, color, label in first:
        p = en[cond][key]
        point(p["ctrl_kj"], p["success"], p["ci"], marker, color, label, hollow=cond == "harsh")

    # Unified system: the VLM-plan planner and VLA-PL
    unified = [
        ("g1_energy_vlmplan_t1_clean", "P", C_ORANGE, False, "VLM-plan planner"),
        ("g1_energy_married_t1_clean", "*", C_PURPLE, False, "Unified system"),
        ("g1_energy_married_t1_harsh", "*", C_PURPLE, True, "Unified system, harsh"),
        ("g1_energy_vlapl_t1_clean", "X", C_BLUE, False, "VLA-PL alone"),
    ]
    for key, marker, color, hollow, label in unified:
        p = g1[key]
        point(p["controller_gpu_kj"], p["success_pct"], p["controller_gpu_kj_ci"], marker, color, label, hollow=hollow)

    # The saving of each routed system against its policy alone, with clean depth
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
            10.6,
            "arc3,rad=0.14",
        ),
        (
            vla0["ctrl_kj"],
            vla0["success"],
            asm["ctrl_kj"],
            asm["success"],
            asm["saving_vs_vla_pct"],
            C_GREEN,
            -6.5,
            "arc3,rad=0.0",
        ),
    ]
    for x0, y0, x1, y1, pct, color, dy, conn in arrows:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "lw": 0.75,
                "ls": (0, (4, 3)),
                "shrinkA": 5,
                "shrinkB": 6,
                "connectionstyle": conn,
            },
            zorder=2,
        )
        ax.text(
            0.5 * (x0 + x1),
            0.5 * (y0 + y1) + dy,
            f"\N{MINUS SIGN}{pct:.1f}% energy",
            fontsize=6.0,
            color=color,
            ha="center",
        )

    ax.set_xlim(-0.5, 10.7)
    ax.set_ylim(12, 109)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xlabel("Controller GPU energy per episode (kJ)")
    ax.set_ylabel("Success (%)")
    ax.legend(
        loc="lower center", ncol=2, frameon=False, fontsize=5.9, columnspacing=1.0, handletextpad=0.3, borderaxespad=0.1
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

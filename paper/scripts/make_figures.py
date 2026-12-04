"""Generate all 5 publication-quality vector PDF figures for the paper from verified_results.json."""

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
C_GOLD = "#E69F00"
C_GRAY = "#5C646C"
C_DARK = "#1F2933"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 6.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def _draw_box(ax, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = C_DARK, fs: float = 6.6) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.0,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=C_DARK)


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, label: str = "", dx: float = 0.0, dy: float = 0.0) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "->,head_width=0.18,head_length=0.22", "color": C_DARK, "lw": 1.0},
    )
    if label:
        ax.text(0.5 * (x0 + x1) + dx, 0.5 * (y0 + y1) + dy, label, ha="center", va="center", fontsize=6.0, color=C_DARK)


def make_fig1(data: dict) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.2, 2.52), gridspec_kw={"width_ratios": [1.0, 1.22]})
    fig.subplots_adjust(wspace=0.20)

    ax_l.set_xlim(0, 1)
    ax_l.set_ylim(0, 1)
    ax_l.axis("off")
    ax_l.grid(False)
    ax_l.set_title("(a) Bidirectional Planner-VLA Marriage & ASM", fontweight="bold", pad=4)

    _draw_box(
        ax_l,
        0.02,
        0.72,
        0.41,
        0.21,
        "1. Offline Teacher\nVLM + SAM 3.1 + MPlib\n(2,006 demos x 5 text)",
        "#FFF1E5",
        C_ORANGE,
        fs=6.0,
    )
    _draw_box(
        ax_l,
        0.57,
        0.72,
        0.41,
        0.21,
        "2. Policy Distillation\nVLA-PL\nFrozen at test time",
        "#E6F2FA",
        C_BLUE,
        fs=6.0,
    )
    _arrow(ax_l, 0.455, 0.825, 0.545, 0.825, "train", dy=0.065)

    _draw_box(
        ax_l,
        0.02,
        0.37,
        0.33,
        0.21,
        "Live Frame 0 + Text\nVLM + SAM + MPlib\ngeom. & depth feats",
        "#F3F4F6",
        C_GRAY,
        fs=5.9,
    )
    _draw_box(
        ax_l,
        0.45,
        0.37,
        0.36,
        0.21,
        "TwoModelASM\nGate + P(plan) vs P(VLA)\n(<1 ms, calibrated)",
        "#EFE8F6",
        C_PURPLE,
        fs=5.9,
    )
    _arrow(ax_l, 0.375, 0.475, 0.425, 0.475)

    _draw_box(
        ax_l,
        0.33,
        0.04,
        0.30,
        0.20,
        "Planner Route\n0.58 kJ, 4.5 s\nClean / unseen T5",
        "#FFF1E5",
        C_ORANGE,
        fs=5.9,
    )
    _draw_box(
        ax_l,
        0.69,
        0.04,
        0.29,
        0.20,
        "VLA-PL Route\nRGB-only policy\nNoise / miss. depth",
        "#E6F2FA",
        C_BLUE,
        fs=5.9,
    )
    _arrow(ax_l, 0.54, 0.35, 0.49, 0.26, "P>=VLA", dx=-0.10, dy=0.01)
    _arrow(ax_l, 0.69, 0.35, 0.81, 0.26, "else", dx=0.06, dy=0.02)

    ax_l.plot([0.16, 0.16, 0.31], [0.70, 0.14, 0.14], linestyle=":", color=C_ORANGE, lw=0.9)
    ax_l.plot([0.85, 0.85], [0.70, 0.26], linestyle=":", color=C_BLUE, lw=0.9)

    g1 = data["pending_gap1"]["cells"]
    regimes = [
        "T1 Clean\n(400)",
        "T1 Harsh\n(400)",
        "T1 Miss.\n(400)",
        "T2 Rew.\n(384)",
        "T3 Harsh\n(240)",
        "T5 New\n(384)",
    ]
    keys = ["T1_clean", "T1_harsh", "T1_miss", "T2", "T3_harsh", "T5_clean"]
    vlm_vals = [g1[k]["vlmplan_pct"] for k in keys]
    vla_vals = [g1[k]["vlapl_pct"] for k in keys]
    mar_vals = [g1[k]["married_asm_pct"] for k in keys]
    orc_vals = [g1[k]["oracle_pct"] for k in keys]

    x = np.arange(len(regimes))
    w = 0.25
    ax_r.bar(x - w, vlm_vals, w, label="Qwen3-VL vlmplan", color=C_ORANGE)
    ax_r.bar(x, vla_vals, w, label="Distilled VLA-PL", color=C_BLUE)
    b_mar = ax_r.bar(x + w, mar_vals, w, label="Unified Married (Ours)", color=C_GREEN)
    ax_r.scatter(x + w, orc_vals, marker="*", s=34, color=C_DARK, zorder=5, label="Oracle Bound")

    for bar, orc in zip(b_mar, orc_vals, strict=True):
        h = bar.get_height()
        if orc - h < 6.5:
            ax_r.text(
                bar.get_x() + bar.get_width() / 2,
                h - 3.0,
                f"{h:.1f}",
                ha="center",
                va="top",
                fontsize=5.6,
                fontweight="bold",
                color="white",
            )
        else:
            ax_r.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.6,
                fontweight="bold",
                color=C_DARK,
            )

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(regimes, fontsize=6.7)
    ax_r.set_ylim(0, 118)
    ax_r.set_yticks([0, 20, 40, 60, 80, 100])
    ax_r.set_ylabel("Success Rate (%)")
    ax_r.set_title("(b) Unified Married System Covers All Regimes", fontweight="bold", pad=4)
    ax_r.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=5.9)

    fig.savefig(FIG_DIR / "fig1_overview.pdf")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.48), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.25)

    tab = data["marriage_study"]["table"]
    models = ["VLA-0", "VLA-S\n(Control)", "VLA-P", "VLA-PL", "VLA-PLTD"]
    t1_vals = [tab["VLA-0"]["T1"], tab["VLA-S"]["T1"], tab["VLA-P"]["T1"], tab["VLA-PL"]["T1"], tab["VLA-PLTD"]["T1"]]
    t2_vals = [tab["VLA-0"]["T2"], tab["VLA-S"]["T2"], tab["VLA-P"]["T2"], tab["VLA-PL"]["T2"], tab["VLA-PLTD"]["T2"]]
    x = np.arange(len(models))
    w = 0.34
    bars1 = ax_a.bar(x - w / 2, t1_vals, w, label="T1 Standard (400 eps)", color=C_BLUE)
    bars2 = ax_a.bar(x + w / 2, t2_vals, w, label="T2 Reworded (384 eps)", color=C_GREEN)
    ax_a.axhline(
        tab["small_policy"]["T1"],
        linestyle="--",
        color=C_GRAY,
        lw=1.0,
        label=f"Small Policy on T1 ({tab['small_policy']['T1']:.1f}%)",
    )
    ax_a.axhline(
        tab["planner_vp_clean"]["T2"],
        linestyle=":",
        color=C_ORANGE,
        lw=1.1,
        label=f"VP-Marks Planner T2 ({tab['planner_vp_clean']['T2']:.1f}%)",
    )

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=5.9)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(models)
    ax_a.set_ylim(0, 102)
    ax_a.set_ylabel("Success Rate (%)")
    ax_a.set_title("(a) Planner Distillation & Rewording (H1-H3)", fontweight="bold", pad=4)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.92)

    rates = data["instruction_study"]["rates"]
    groups = ["Trained\nPairings", "Never-Trained\nPairings", "Both-Target\nFollow Score"]
    xg = np.arange(len(groups))
    wc = 0.25
    c_v0 = [rates["VLA-0"]["trained"], rates["VLA-0"]["new"], rates["VLA-0"]["following_score"]]
    c_vpl = [rates["VLA-PL"]["trained"], rates["VLA-PL"]["new"], rates["VLA-PL"]["following_score"]]
    c_pln = [rates["planner_vp"]["trained"], rates["planner_vp"]["new"], rates["planner_vp"]["following_score"]]

    b_v0 = ax_b.bar(xg - wc, c_v0, wc, label="VLA-0 (released)", color="#9CA3AF")
    b_vpl = ax_b.bar(xg, c_vpl, wc, label="VLA-PL (ours)", color=C_BLUE)
    b_pln = ax_b.bar(xg + wc, c_pln, wc, label="Planner (rule / VLM)", color=C_ORANGE)

    for bars in (b_v0, b_vpl, b_pln):
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=5.8)

    ax_b.annotate(
        "0.0% wrong-target\ndrop = -2.1 pp\n(p = 0.82)",
        xy=(1.0, 89.6),
        xytext=(0.42, 22),
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.8},
        fontsize=6.1,
        bbox={"boxstyle": "round,pad=0.2", "fc": "#EEF6FB", "ec": C_BLUE, "lw": 0.7},
    )

    ax_b.set_xticks(xg)
    ax_b.set_xticklabels(groups)
    ax_b.set_ylim(0, 108)
    ax_b.set_ylabel("Success / Following (%)")
    ax_b.set_title("(b) Novel Object-Target Pairings (choice_scenes)", fontweight="bold", pad=4)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.savefig(FIG_DIR / "fig2_marriage_and_choice.pdf")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.40), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.subplots_adjust(wspace=0.25)

    levels = data["depth_sweep"]["levels"]
    scales = [lv["scale"] for lv in levels]
    ax_a.plot(scales, [lv["oracle"] for lv in levels], "k--", marker="^", ms=4, lw=1.1, label="Oracle (upper bound)")
    ax_a.plot(
        scales, [lv["asm"] for lv in levels], color=C_GREEN, marker="o", ms=4.5, lw=1.6, label="Two-Model ASM (ours)"
    )
    ax_a.plot(scales, [lv["vlmplan"] for lv in levels], color=C_ORANGE, marker="s", ms=4, lw=1.3, label="VLM -> Planner")
    ax_a.plot(scales, [lv["vla0"] for lv in levels], color=C_BLUE, marker="d", ms=4, lw=1.3, label="VLA-0 alone")

    ax_a.annotate(
        "+10.0 pp vs better single\n(60.5% vs 50.5%)",
        xy=(1.0, 60.5),
        xytext=(1.03, 74),
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
        fontsize=6.2,
        color=C_DARK,
    )
    ax_a.annotate(
        "Limit: -4.0 pp\nat 2x noise",
        xy=(2.0, 46.5),
        xytext=(1.40, 31),
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.8},
        fontsize=6.1,
        color=C_DARK,
    )

    ax_a.set_xlabel("Depth-Noise Multiplier (vs. Harsh Calibration = 1.0)")
    ax_a.set_ylabel("Success Rate (%)")
    ax_a.set_ylim(10, 98)
    ax_a.set_title("(a) 7-Level Depth-Noise Sweep (2,800 eps)", fontweight="bold", pad=4)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.92)

    bd = data["missing_depth"]["breakdown"]
    ov = data["missing_depth"]["overall"]
    cats = ["Target WITH\nDepth (n=258)", "Target WITHOUT\nDepth (n=142)", "All Episodes\n(n=400)"]
    xc = np.arange(len(cats))
    wm = 0.20

    s_plan = [bd["target_with_depth"]["vlmplan"], bd["target_without_depth"]["vlmplan"], ov["vlmplan"]["all"]]
    s_vla = [bd["target_with_depth"]["vla0"], bd["target_without_depth"]["vla0"], ov["vla0"]["all"]]
    s_clean_asm = [
        bd["target_with_depth"]["clean_asm"],
        bd["target_without_depth"]["clean_asm"],
        ov["clean_asm_no_depth_feat"]["all"],
    ]
    s_depth_asm = [
        bd["target_with_depth"]["depth_aware_asm"],
        bd["target_without_depth"]["depth_aware_asm"],
        ov["depth_aware_asm"]["all"],
    ]
    s_oracle = [bd["target_with_depth"]["oracle"], bd["target_without_depth"]["oracle"], ov["oracle"]["all"]]

    bp = ax_b.bar(xc - 1.5 * wm, s_plan, wm, label="VLM -> Planner", color=C_ORANGE)
    ax_b.bar(xc - 0.5 * wm, s_vla, wm, label="VLA-0 alone", color=C_BLUE)
    ax_b.bar(xc + 0.5 * wm, s_clean_asm, wm, label="ASM (no depth feat.)", color="#A0AEC0")
    bd_bar = ax_b.bar(xc + 1.5 * wm, s_depth_asm, wm, label="Depth-Aware ASM (ours)", color=C_GREEN)
    ax_b.scatter(xc + 1.5 * wm, s_oracle, marker="*", s=34, color=C_DARK, zorder=5, label="Oracle")

    for b in (bp, bd_bar):
        for bar in b:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=5.8)

    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(cats)
    ax_b.set_ylim(0, 104)
    ax_b.set_ylabel("Success Rate (%)")
    ax_b.set_title("(b) Missing Target Depth Recovery (+16.5 pp)", fontweight="bold", pad=4)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.1)

    fig.savefig(FIG_DIR / "fig3_depth_and_missing.pdf")
    plt.close(fig)


def make_fig4(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.48), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    en = data["energy_study"]
    g1_en = data["pending_gap1"]["energy"]

    configs = [
        ("clean", "(a) Clean Depth (VLA-0 ASM & Unified)"),
        ("harsh", "(b) Harsh Depth (VLA-0 ASM & Unified)"),
    ]
    styles = [
        ("planner", "Planner Alone (rule)", C_ORANGE, "s"),
        ("asm", "ASM + VLA-0 (iid15)", C_GREEN, "o"),
        ("oracle", "VLA-0 Oracle", C_DARK, "^"),
        ("vla0", "VLA-0 Alone", C_BLUE, "D"),
    ]

    for ax, (key, title) in zip(axes, configs, strict=True):
        blk = en[key]
        for mod, label, col, mk in styles:
            pt = blk[mod]
            xerr = [[pt["ctrl_kj"] - pt["ci"][0]], [pt["ci"][1] - pt["ctrl_kj"]]]
            ax.errorbar(
                pt["ctrl_kj"],
                pt["success"],
                xerr=xerr,
                fmt=mk,
                color=col,
                ms=5.2,
                capsize=2.2,
                lw=1.1,
                label=label if key == "clean" else "",
            )
            if key == "clean":
                if mod == "planner":
                    ax.text(pt["ctrl_kj"] + 0.15, pt["success"] - 10.5, "87.5%\n(0.22)", fontsize=5.4, color=col)
                elif mod == "asm":
                    ax.text(pt["ctrl_kj"] + 0.35, pt["success"] + 1.2, "89.1% (0.97)", fontsize=5.5, color=col)
                elif mod == "vla0":
                    ax.text(
                        pt["ctrl_kj"] - 0.1, pt["success"] + 3.5, "57.8%\n(9.60)", fontsize=5.5, color=col, ha="center"
                    )
            else:
                if mod == "planner":
                    ax.text(pt["ctrl_kj"] + 0.30, pt["success"] - 2.5, "39.1% (0.20)", fontsize=5.5, color=col)
                elif mod == "asm":
                    ax.text(
                        pt["ctrl_kj"] - 0.25, pt["success"] - 10.5, "60.9% (6.85)", fontsize=5.5, color=col, ha="center"
                    )
                elif mod == "oracle":
                    ax.text(pt["ctrl_kj"] + 0.25, pt["success"] + 3.0, "75.0%", fontsize=5.4, color=col)
                elif mod == "vla0":
                    ax.text(
                        pt["ctrl_kj"] - 0.1, pt["success"] + 3.5, "57.8%\n(9.60)", fontsize=5.5, color=col, ha="center"
                    )

        # Overlay solo-verified Unified Married System (vlmplan + VLA-PL, iid16[0:16])
        um_key = "g1_energy_married_t1_clean" if key == "clean" else "g1_energy_married_t1_harsh"
        um = g1_en.get(um_key)
        if um is not None:
            ux = um["controller_gpu_kj"]
            uy = um["success_pct"]
            uxerr = [[ux - um["controller_gpu_kj_ci"][0]], [um["controller_gpu_kj_ci"][1] - ux]]
            ax.errorbar(
                ux,
                uy,
                xerr=uxerr,
                fmt="*",
                color=C_PURPLE,
                ms=8.2,
                capsize=2.4,
                lw=1.3,
                zorder=6,
                label="Unified Married (Ours)" if key == "clean" else "",
            )
            ax.text(
                ux + (0.40 if key == "clean" else -0.45),
                uy + (-2.0 if key == "clean" else 3.2),
                f"Unified {uy:.1f}% ({ux:.2f} kJ)",
                fontsize=5.8,
                fontweight="bold",
                color=C_PURPLE,
                ha="left" if key == "clean" else "right",
            )

        # VLA-PL alone (iid16[0:16], measured alone on the GPU). It has no depth input, so the two panels show one run.
        vl = g1_en.get("g1_energy_vlapl_t1_clean")
        if vl is not None:
            vx, vy = vl["controller_gpu_kj"], vl["success_pct"]
            ax.errorbar(
                vx,
                vy,
                xerr=[[vx - vl["controller_gpu_kj_ci"][0]], [vl["controller_gpu_kj_ci"][1] - vx]],
                fmt="X",
                color=C_GOLD,
                ms=5.6,
                capsize=2.2,
                lw=1.1,
                zorder=5,
                label=f"VLA-PL Alone ({vx:.2f} kJ)" if key == "clean" else "",
            )

        if key == "clean":
            vp = g1_en.get("g1_energy_vlmplan_t1_clean")
            if vp is not None:
                ax.scatter(
                    vp["controller_gpu_kj"],
                    vp["success_pct"],
                    marker="P",
                    s=30,
                    color="#B45309",
                    zorder=5,
                    label="vlmplan Alone (0.58 kJ)",
                )
            ax.annotate(
                "-89.9% GPU energy\n(VLA-0 ASM vs. VLA-0)",
                xy=(0.97, 89.1),
                xytext=(4.2, 72),
                arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.85},
                fontsize=5.8,
                bbox={"boxstyle": "round,pad=0.22", "fc": "#ECFDF5", "ec": C_GREEN, "lw": 0.75},
            )
        else:
            ax.annotate(
                "-28.6% GPU energy\n(p = 0.00024)",
                xy=(6.85, 60.9),
                xytext=(1.1, 61),
                arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.85},
                fontsize=5.8,
                bbox={"boxstyle": "round,pad=0.22", "fc": "#ECFDF5", "ec": C_GREEN, "lw": 0.75},
            )

        ax.set_xlim(-0.6, 11.4)
        ax.set_ylim(28, 108)
        ax.set_xlabel("Controller GPU Energy per Episode (kJ)")
        ax.set_title(title, fontweight="bold", pad=4)

    axes[0].set_ylabel("Task Success Rate (%)")
    axes[0].legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=5.3)

    fig.savefig(FIG_DIR / "fig4_energy_pareto.pdf")
    plt.close(fig)


def make_fig5(data: dict) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.38))
    fig.subplots_adjust(wspace=0.26)

    tab = data["marriage_study"]["table"]
    labels = [
        "VLA-P\n(450)",
        "VLA-P\n(1,125)",
        "VLA-P\n(2,006)",
        "VLA-PL\n(2,006x5)",
        "VLA-PLT\n(H6 neg.)",
        "Small\nPolicy",
    ]
    vals = [
        tab["VLA-P_450"]["T1"],
        tab["VLA-P_1125"]["T1"],
        tab["VLA-P"]["T1"],
        tab["VLA-PL"]["T1"],
        tab["VLA-PLT"]["T1"],
        tab["small_policy"]["T1"],
    ]
    colors = ["#5DADE2", "#3498DB", C_BLUE, C_GREEN, C_GOLD, C_GRAY]
    x = np.arange(len(labels))
    bars = ax_a.bar(x, vals, width=0.58, color=colors)
    for bar, v in zip(bars, vals, strict=True):
        ax_a.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2)

    ax_a.annotate(
        "Plateau past 1.1k\n& H6 -3.6 pp (p=0.026)",
        xy=(4, 78.5),
        xytext=(1.7, 91),
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.8},
        fontsize=6.2,
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels)
    ax_a.set_ylim(40, 102)
    ax_a.set_ylabel("T1 Success Rate (%)")
    ax_a.set_title("(a) Scaling Plateau, H6 Selection & Capacity", fontweight="bold", pad=4)

    ic = data["marriage_study"]["instruction_controls_t1_96"]
    conds = ["Own Text\n(T1)", "Blank Text\n(T1)", "Wrong Text\n(T1)", "New Pair\n(choice)"]
    xc = np.arange(len(conds))
    w = 0.32
    v0 = [ic["vla0_own"], ic["vla0_blank"], ic["vla0_wrong"], data["instruction_study"]["rates"]["VLA-0"]["new"]]
    vpl = [ic["vlapl_own"], ic["vlapl_blank"], ic["vlapl_wrong"], data["instruction_study"]["rates"]["VLA-PL"]["new"]]

    b1 = ax_b.bar(xc - w / 2, v0, w, label="VLA-0", color="#9CA3AF")
    b2 = ax_b.bar(xc + w / 2, vpl, w, label="VLA-PL", color=C_BLUE)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0)

    ax_b.annotate(
        "Single-task scenes mask\ntext dependence (76-78%);\nchoice_scenes proves grounding",
        xy=(1.5, 77),
        xytext=(0.3, 91),
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.8},
        fontsize=6.0,
    )
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(conds)
    ax_b.set_ylim(0, 110)
    ax_b.set_ylabel("Success Rate (%)")
    ax_b.set_title("(b) Single-Task Shortcut vs. Choice Grounding", fontweight="bold", pad=4)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.savefig(FIG_DIR / "fig5_boundaries.pdf")
    plt.close(fig)


def main() -> None:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    make_fig5(data)
    print(f"Generated 5 vector PDF figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

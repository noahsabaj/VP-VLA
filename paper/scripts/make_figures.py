"""Draw publication figures from trial-derived summaries and verified SimplerEnv observations."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

PAPER = Path(__file__).resolve().parents[1]
DATA, FIG = PAPER / "data", PAPER / "figures"
INK, MUTED, GRID = "#162e44", "#485f73", "#ced9df"
BLUE, TEAL, RUST, PURPLE = "#2456a8", "#007362", "#b44625", "#704398"
WIDTH = 7.16


def finish(fig, filename: str):
    fig.savefig(FIG / filename, bbox_inches="tight", pad_inches=0.025, metadata={"CreationDate": None})
    plt.close(fig)


def title(ax, text: str):
    ax.set_title(text, loc="left", color=INK, fontsize=7.6, weight="bold", pad=6)


def signed(x: float) -> str:
    return f"{x:+.1f}".replace("-", "\N{MINUS SIGN}")


def overview():
    cases = json.loads((DATA / "scenes/cases.json").read_text())
    comparisons = json.loads((DATA / "standalone_comparisons.json").read_text())
    fig = plt.figure(figsize=(WIDTH, 2.05))
    heading = dict(fontsize=7.7, weight="bold", va="top")
    fig.text(0, 1, "(a) Two policy selections under noisy depth", **heading)
    fig.text(0.525, 1, "(b) Outcomes changed by routing", **heading)
    for i, (case, label) in enumerate(zip(cases, ["Carrot nearer the towel", "Eggplant onto plate"], strict=True)):
        x = i * 0.253
        frame = np.asarray(Image.open(DATA / "scenes" / case["frame"]).convert("RGB"))
        digest = hashlib.sha256(repr(frame.shape).encode() + frame.tobytes()).hexdigest()
        if digest != case["rgb_shape_sha256"] or case["decision"]["choice"] != "vla":
            raise ValueError(f"Unverified illustration {case['episode']}")
        ax = fig.add_axes((x, 0.26, 0.241, 0.64))
        ax.imshow(frame, interpolation="none")
        ax.axis("off")
        for key, marker in [("object_point", "o"), ("target_point", "s")]:
            for color, lw in [(INK, 2.0), ("white", 0.9)]:
                ax.plot(
                    *case["points"][key],
                    marker,
                    markeredgecolor=color,
                    markerfacecolor="none",
                    markersize=9,
                    markeredgewidth=lw,
                )
        fig.text(x + 0.121, 0.204, label, ha="center", weight="bold", fontsize=6.9)
        for j, (name, arm, prob) in enumerate([("Planner", "planner", "p_planner"), ("Policy", "policy", "p_vla")]):
            y = 0.108 - j * 0.086
            color = TEAL if case[arm] else RUST
            fig.text(x + 0.005, y, name, fontsize=6.7)
            fig.text(x + 0.123, y, f"{case['decision'][prob]:.2f}", ha="right", fontsize=6.7)
            fig.text(
                x + 0.233, y, "Success" if case[arm] else "Failure", ha="right", weight="bold", fontsize=6.7, color=color
            )

    ax = fig.add_axes((0.525, 0.01, 0.47, 0.9))
    ax.set(xlim=(-106, 87), ylim=(-0.5, 7.8))
    ax.axis("off")
    for x, txt, color in (
        (-106, "Task / depth", MUTED),
        (-9, "Lost", RUST),
        (12, "Rescued", TEAL),
        (86, "Net (pp)", MUTED),
    ):
        ax.text(x, 7.24, txt, ha="left" if x in (-106, 12) else "right", fontsize=6.6, weight="bold", color=color)
    ax.axhline(7.0, lw=0.65, color=GRID)
    ax.vlines(0, -0.16, 7, color=MUTED, lw=0.65)
    ax.axhline(3.54, lw=0.6, color=GRID)
    for j, (suite, group) in enumerate([("T1", "Standard"), ("T5", "Unseen")]):
        for i, (condition, label) in enumerate([("clean", "clean"), ("harsh", "noisy"), ("miss", "missing")]):
            y = 6.38 - 3.55 * j - 1.07 * i
            c = comparisons[f"{suite}_{condition}"]["planner"]
            gain, loss = c["rescues"], c["losses"]
            ax.text(-106, y, f"{group}, {label}", va="center", fontsize=6.65)
            # Bar widths are percentages. Labels are paired trial counts.
            for n, d, color in ((loss, -1, RUST), (gain, 1, TEAL)):
                end = 1.25 * d * 100 * n / c["episodes"]
                ax.barh(y, end, height=0.57, color=color)
                ax.text(
                    end + 3.5 * d, y, str(n), ha="left" if d == 1 else "right", va="center", fontsize=6.7, color=color
                )
            ax.text(86, y, signed(c["diff_pp"]), ha="right", va="center", fontsize=6.7, weight="bold")
    finish(fig, "fig1_overview.pdf")


def dots(ax, labels, left, right, legend):
    y = np.arange(len(labels))[::-1]
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.55, len(labels) + 0.46)
    ax.set_yticks(y, labels)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", color=GRID, lw=0.55)
    for x1, x2, i in zip(left, right, y, strict=True):
        offset = 0.15 if abs(x1 - x2) < 4 else 0.0
        ax.plot([x1, x2], [i + offset, i - offset], color="#899cab", lw=1.4)
        for x, group, color, marker in ((x1, 0, BLUE, "o"), (x2, 1, TEAL, "D")):
            ax.plot(x, i + offset * (1 - 2 * group), marker, mfc=color, mec="white", mew=0.55, ms=4.8, zorder=3)
    handles = [
        Line2D([], [], ls="", marker=m, mfc=c, mec="none", ms=4.5, label=name)
        for m, c, name in zip(("o", "D"), (BLUE, TEAL), legend, strict=True)
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, handletextpad=0.15, columnspacing=1.3
    )
    ax.set_xlabel("Success (%)")


def distillation(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 1.68))
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.19, top=0.87, wspace=0.47)
    table = data["marriage_study"]["table"]
    names = ["VLA-0", "VLA-S", "VLA-P", "VLA-PL", "VLA-PLT", "VLA-PLTD"]
    dots(a, names, [table[k]["T1"] for k in names], [table[k]["T2"] for k in names], ("Standard", "Reworded"))
    title(a, "(a) Changes after fine-tuning")
    control = data["marriage_study"]["instruction_controls_t1_96"]
    choice = data["instruction_study"]["rates"]

    def values(prefix, model):
        return [control[f"{prefix}_{x}"] for x in ("own", "blank", "wrong")] + [
            choice[model][x] for x in ("trained", "new", "following_score")
        ]

    dots(
        b,
        ["Original text", "Blank", "Wrong task", "Known pair", "New pair", "Both goals"],
        values("vla0", "VLA-0"),
        values("vlapl", "VLA-PL"),
        ("VLA-0", "VLA-PL"),
    )
    title(b, "(b) Does the instruction matter?")
    b.axhline(2.5, lw=0.7, color=GRID)
    a.axhspan(1.56, 2.44, facecolor="#eaf4f2", zorder=-2)
    finish(fig, "fig2_distillation_and_instructions.pdf")


def depth_study(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 1.65))
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.19, top=0.86, wspace=0.30)
    rows = data["depth_sweep"]["levels"]
    for key, label, marker, color, ls in [
        ("oracle", "Oracle", "", INK, "--"),
        ("vlmplan", "Planner", "s", RUST, "-"),
        ("vla0", "VLA-0", "o", BLUE, ":"),
        ("asm", "Selector", "D", TEAL, "-"),
    ]:
        a.plot(
            [v["scale"] for v in rows],
            [v[key] for v in rows],
            marker=marker,
            ms=4.2,
            mec="white",
            mew=0.6,
            label=label,
            color=color,
            linestyle=ls,
            lw=1.4 if key == "asm" else 1.0,
        )
    a.set(
        xlabel="Depth noise (1 = harsh)",
        ylabel="Success (%)",
        xticks=[0, 0.5, 1, 1.5, 2],
        ylim=(0, 110),
        yticks=[0, 25, 50, 75, 100],
    )
    a.grid(axis="y", color=GRID, lw=0.5)
    a.legend(ncol=2, loc="lower left", columnspacing=1.0, handletextpad=0.4)
    title(a, "(a) Noise intensity")
    d = data["missing_depth"]["breakdown"]
    labels = ["Planner", "VLA-0", "Selector without\ndepth features", "Depth-aware\nselector"]
    x = np.arange(len(labels))
    for i, (key, txt, c) in enumerate(
        (("target_with_depth", "Available", BLUE), ("target_without_depth", "Missing", RUST))
    ):
        ys = [d[key][k] for k in ("vlmplan", "vla0", "clean_asm", "depth_aware_asm")]
        bars = b.bar(x + (i - 0.5) * 0.37, ys, 0.35, color=c, label=f"{txt} (n={d[key]['n']})")
        b.bar_label(bars, fmt="%.1f", fontsize=5.9, padding=1.5, color=INK)
    title(b, "(b) Depth at the destination")
    b.set(xticks=x, xticklabels=labels, ylim=(0, 125), yticks=[0, 25, 50, 75, 100], ylabel="Success (%)")
    b.grid(axis="y", color=GRID, lw=0.5)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.065), ncol=2, handlelength=1.0, columnspacing=1.0)
    finish(fig, "fig3_depth_and_missing.pdf")


def energy(data):
    fig, ax = plt.subplots(figsize=(3.48, 1.78))
    vals = data["pending_gap1"]["energy"]
    ax.set(
        xlim=(0, 10.3),
        ylim=(80, 102),
        xticks=[0, 2, 4, 6, 8, 10],
        yticks=[80, 85, 90, 95, 100],
        xlabel="Controller GPU energy per episode (kJ)",
        ylabel="Success (%)",
    )
    ax.grid(True, color=GRID, lw=0.5)
    for key, txt, xy, marker, color in [
        ("vlmplan_t1_clean", "Planner", (0.32, 89.2), "s", RUST),
        ("married_t1_clean", "Routed, clean", (3.48, 98.3), "D", TEAL),
        ("married_t1_harsh", "Routed, harsh", (6.05, 91.6), "D", TEAL),
        ("vlapl_t1_clean", "Policy", (7.95, 81.8), "o", BLUE),
    ]:
        row = vals["g1_energy_" + key]
        x, y = row["controller_gpu_kj"], row["success_pct"]
        lo, hi = row["controller_gpu_kj_ci"]
        ax.errorbar(
            x,
            y,
            xerr=[[x - lo], [hi - x]],
            marker=marker,
            ms=5.5,
            mfc="white" if "harsh" in key else color,
            mec=color,
            lw=1.0,
            color=color,
            capsize=2.4,
        )
        ax.text(*xy, txt, ha="left", va="center", fontsize=6.4, color=color, weight="bold")
    finish(fig, "fig4_energy_pareto.pdf")


def calibration():
    """Differences on the same 256 trials. The band varies historical samples only."""
    table = json.loads((DATA / "transfer" / "summary.json").read_text())["cells"]["t5_harsh"]
    probes = json.loads((DATA / "transfer" / "calibration.json").read_text())["results"]["harsh"]
    labels = {
        "NovelSpongeOnPlate-v0": "Sponge on plate",
        "NovelCanOnTowel-v0": "Can on towel",
        "NovelEggplantOnPlate-v0": "Eggplant on plate",
        "NovelCarrotInBasket-v0": "Carrot in basket",
        "NovelNotOrangeOnTowel-v0": "Vegetable by color",
        "NovelCarrotByTowelOnPlate-v0": "Closer carrot",
        "NovelStackOnPlate-v0": "Stack on plate",
        "NovelThreeStep-v0": "Three moves",
    }
    rows = table["by_task"]
    fix = probes["budgets"]["8"]["per_task_net"]
    assert set(rows) == set(fix) == set(labels)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH - 1.05, 2.36), gridspec_kw=dict(width_ratios=(1.12, 1)))
    fig.subplots_adjust(left=0.01, right=0.985, bottom=0.18, top=0.84, wspace=0.31)
    labels_a = ["Task-free selector", "Eight probes"]
    y = np.arange(len(labels))[::-1]
    a = [rows[k]["successes"]["A"] - rows[k]["successes"]["G"] for k in labels]
    b = [fix[k] for k in labels]
    ax.set(
        xlim=(-16.5, 13.5),
        ylim=(-0.55, 7.55),
        yticks=y,
        yticklabels=list(labels.values()),
        xlabel="Net successes per 32 trials",
        xticks=[-12, -8, -4, 0, 4, 8, 12],
    )
    for i, left, right in zip(y, a, b, strict=True):
        ax.hlines(i, min(left, right), max(left, right), colors=GRID, lw=1.3)
    ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    for vals, offset, marker, color, label in [(a, 0.10, "o", RUST, labels_a[0]), (b, -0.10, "s", TEAL, labels_a[1])]:
        ax.plot(
            vals,
            y + offset,
            marker=marker,
            markersize=3.9,
            mec="white",
            mew=0.45,
            color=color,
            linestyle="none",
            label=label,
        )
        for i, v, alternative in zip(y, vals, b if vals is a else a, strict=True):
            if v:
                left = v < 0 or (v > 0 and alternative > v)
                ax.text(
                    v + (-0.7 if left else 0.7),
                    i + offset,
                    f"{v:+d}".replace("-", "\N{MINUS SIGN}"),
                    ha="right" if left else "left",
                    va="center",
                    color=color,
                    fontsize=6.0,
                )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.47, 0.986),
        ncol=2,
        handlelength=1,
        handletextpad=0.25,
        columnspacing=1.6,
        borderpad=0.05,
    )
    ax.set_title("(a) Gain over the guard under harsh noise", loc="left", pad=15, color=INK, weight="bold", fontsize=7.3)
    ax.grid(axis="x", lw=0.35, color=GRID, alpha=0.7)

    q = probes["budgets"]
    names = sorted(q, key=int)
    x = np.arange(len(names))
    original = [q[k]["successes"] for k in names]
    mean = [q[k]["subset_sensitivity"]["mean_successes"] for k in names]
    low, high = np.array([q[k]["subset_sensitivity"]["central_95_counts"] for k in names]).T
    bx.set(
        ylim=(119, 148),
        xlim=(-0.36, len(names) - 0.64),
        xticks=x,
        xticklabels=names,
        yticks=[120, 125, 130, 135, 140, 145],
        xlabel="Labeled policy trials per request",
        ylabel="Successes in 256 trials",
    )
    bx.grid(axis="y", lw=0.4, color=GRID)
    bx.axhline(probes["G_successes"], color=MUTED, lw=0.7, ls=(0, (3, 2)))
    bx.text(4.25, probes["G_successes"] - 1, "Guard without labels", color=MUTED, fontsize=6.2, ha="right", va="top")
    bx.plot(x, mean, color=BLUE, lw=0.85, marker="o", ms=3.1, label="Subset mean")
    bx.vlines(x, low, high, color=BLUE, lw=0.8)
    for dy in [low, high]:
        bx.hlines(dy, x - 0.08, x + 0.08, color=BLUE, lw=0.8)
    bx.plot(
        x + 0.105,
        original,
        ls="none",
        marker="s",
        color=TEAL,
        ms=3.6,
        markeredgecolor="white",
        mew=0.45,
        label="First trials",
    )
    bx.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 0.986),
        ncol=2,
        handlelength=1.2,
        handletextpad=0.3,
        columnspacing=1.5,
        borderpad=0.05,
    )
    bx.set_title("(b) Which calibration trials were used?", loc="left", pad=15, color=INK, weight="bold", fontsize=7.3)
    finish(fig, "fig6_calibration.pdf")


def missing_geometry():
    """Schematics show a circular target. The plotted samples are measured placement errors."""
    folder = PAPER.parent / "experiments/transfer/diagnostics/partial/primary"
    report = json.loads((folder / "summary.json").read_text())["80"]
    with (folder / "trials.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if "_80_" in r["condition"] and r["pattern"] != "none"]
    fig = plt.figure(figsize=(3.56, 1.85))
    left = fig.add_axes((0.010, 0.14, 0.218, 0.85))
    ax = fig.add_axes((0.36, 0.19, 0.625, 0.77))
    left.set_aspect("equal")
    left.set_xlim(-1.23, 1.23)
    left.set_ylim(-0.2, 4.8)
    left.set_axis_off()
    ax.set(xlim=(-1, 50), ylim=(-0.25, 4.35), xticks=[0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Horizontal error in simulation (mm)", labelpad=3)
    ax.set_yticks([3.33, 2.52, 1.16, 0.35], ["Raw", "Plane", "Raw", "Plane"])
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.axhline(1.85, color=GRID, lw=0.6)
    # Equal-count toy masks on a regular grid. The missing region is light gray.
    rng = np.random.default_rng(0)
    x, y = np.meshgrid(np.linspace(-1, 1, 24), np.linspace(-1, 1, 24))
    inside = x**2 + y**2 <= 1
    x, y = x[inside], y[inside]
    for label, name, cy, offset in [("Scattered", "scatter", 3.2, 2.17), ("One side", "side", 0.76, 0)]:
        keep = round(0.20 * len(x))
        idx = rng.permutation(len(x))[:keep] if name == "scatter" else np.lexsort((y, x))[-keep:]
        left.add_patch(plt.Circle((0, cy), 0.86, ec=MUTED, fc="#eef2f5", lw=0.45))
        left.scatter(0.86 * x[idx], cy + 0.86 * y[idx], s=1.4, c=BLUE, lw=0)
        left.scatter(
            0.86 * np.median(x[idx]),
            cy + 0.86 * np.median(y[idx]),
            s=18,
            marker="o",
            edgecolor="white",
            lw=0.5,
            color=RUST,
        )
        left.scatter(0, cy, s=19, marker="+", lw=1, color=INK)
        left.text(0, cy + 1.03, label, ha="center", va="bottom", fontsize=6.3, color=INK, weight="bold")
        for method, level, color, marker in (("raw", 1.16, RUST, "o"), ("plane", 0.35, TEAL, "D")):
            vals = np.array(
                [float(r["error_mm"]) for r in rows if r["condition"] == f"target_{name}_80_{method}" and r["error_mm"]]
            )
            if len(vals) != report["matched_error_n"]:
                raise ValueError("Need paired center measurements")
            median = np.median(vals)
            if round(median, 4) != report["cells"][f"{name}_{method}"]["median_error_mm"]:
                raise ValueError("Geometry figure differs from matched trials")
            level += offset
            # Deterministic vertical offsets show the individual, overlapping measurements.
            ax.scatter(vals, level + rng.uniform(-0.19, 0.19, len(vals)), color=color, s=2, alpha=0.31, lw=0)
            ax.scatter(median, level, s=16, marker=marker, facecolor=color, edgecolor="white", lw=0.6, zorder=3)
            side = -1 if median > 28 else 1
            ax.text(
                np.min(vals) - 1 if side < 0 else np.max(vals) + 1,
                level,
                f"{median:.1f}",
                ha="right" if side < 0 else "left",
                va="center",
                color=color,
                weight="bold",
                fontsize=6.6,
            )
    finish(fig, "fig7_geometry.pdf")


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "text.color": INK,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "axes.labelsize": 6.8,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.4,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 6.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    data = json.loads((DATA / "verified_results.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    overview()
    distillation(data)
    depth_study(data)
    energy(data)
    calibration()
    missing_geometry()


if __name__ == "__main__":
    main()

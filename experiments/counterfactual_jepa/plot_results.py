"""Generate a publication-quality 4-panel summary figure from `results_summary.json`.

Runs in `SIMPLER_PYTHON` (which includes matplotlib 3.10.9).
Panels:
  A: Counterfactual Physical Delta-R^2 across all 4 disturbance regimes (h=5) by backbone & method.
  B: Horizon scaling MSE vs h in {1, 3, 5, 10} verifying arXiv:2611.24778's O(h^2) theorem bound.
  C: 1-Shot Hindsight Planning Recovery Rate (%) across all 4 regimes (baseline vs reuse vs soft-gated vs oracle).
  D: Test-Time Failure-Mode Detector Probe (Selective Delta-R^2 & Hybrid Fallback vs Coverage + AUROC callout).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIME_LABELS = {
    "additive_ee_drift": "Additive EE Drift\n(expected win)",
    "mass_friction": "Friction & Damping\n(object dynamics)",
    "discontinuous_contact": "Discont. Contact\n(grasp jump)",
    "multiplicative_gain": "Mult. Gain ($\\alpha$)\n(theorem break)",
}

BACKBONE_LABELS = {
    "state_oracle": "State Oracle",
    "dinov2_base": "DINOv2-base",
    "siglip2_base": "SigLIP2-base",
}

COLORS = {
    "base": "#7F8C8D",
    "cf": "#1F6F8B",
    "gated": "#2E8B57",
    "oracle": "#D97706",
    "additive_ee_drift": "#1F6F8B",
    "mass_friction": "#2E8B57",
    "discontinuous_contact": "#D97706",
    "multiplicative_gain": "#C0392B",
}


def plot_summary(summary_path: Path, out_prefix: Path) -> tuple[Path, Path]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    regimes = data["regimes"]
    horizons = [int(h) for h in data["horizons"]]
    backbones = [b for b in data["backbones"] if b in data["results"]]
    ref_h = "5" if "5" in data["results"][backbones[0]]["by_horizon"] else str(horizons[-1])

    # Choose the primary visual JEPA backbone for panels B/C/D (prefer dinov2_base, fallback first).
    vis_bb = "dinov2_base" if "dinov2_base" in backbones else backbones[0]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    fig.suptitle(
        "Counterfactual JEPA World Models (arXiv:2611.24778) Stress-Test on SimplerEnv WidowX",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # ---- Panel A: Counterfactual Physical Delta-R^2 across 4 regimes (h=ref_h) ----
    ax = axes[0, 0]
    x = np.arange(len(regimes))
    width = 0.25
    bb_res = data["results"][vis_bb]["by_horizon"][ref_h]["per_regime"]
    vals_base = [bb_res[r]["factual_baseline"]["phys_delta_r2"] for r in regimes]
    vals_cf = [bb_res[r]["residual_reuse"]["phys_delta_r2"] for r in regimes]
    vals_ora = [bb_res[r]["paired_oracle"]["phys_delta_r2"] for r in regimes]

    b1 = ax.bar(x - width, vals_base, width, label="Factual baseline $f(z_t, a')$", color=COLORS["base"])
    b2 = ax.bar(x, vals_cf, width, label="Residual reuse (2611.24778)", color=COLORS["cf"])
    b3 = ax.bar(x + width, vals_ora, width, label="Paired oracle ceiling", color=COLORS["oracle"], alpha=0.88)

    # Overlay state_oracle and siglip2_base residual-reuse markers for cross-backbone comparison.
    marker_vals: list[float] = []
    markers = {"state_oracle": ("D", "#111827"), "siglip2_base": ("o", "#7C3AED")}
    for other_bb, (mk, col) in markers.items():
        if other_bb in backbones and other_bb != vis_bb:
            ores = data["results"][other_bb]["by_horizon"][ref_h]["per_regime"]
            ovals = [ores[r]["residual_reuse"]["phys_delta_r2"] for r in regimes]
            marker_vals += ovals
            ax.scatter(
                x,
                ovals,
                marker=mk,
                s=42,
                color=col,
                zorder=5,
                label=f"{BACKBONE_LABELS.get(other_bb, other_bb)} (reuse)",
            )

    for bars in (b1, b2, b3):
        for rect in bars:
            h_val = rect.get_height()
            va = "bottom" if h_val >= 0 else "top"
            off = 0.02 if h_val >= 0 else -0.02
            ax.text(rect.get_x() + rect.get_width() / 2, h_val + off, f"{h_val:.2f}", ha="center", va=va, fontsize=7.5)

    ax.axhline(0.0, color="#374151", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([REGIME_LABELS.get(r, r) for r in regimes], fontsize=8.5)
    ax.set_ylabel("Physical Displacement $R^2$ ($\\Delta y = y_{t+h} - y_t$)")
    ax.set_title(f"(A) Counterfactual $\\Delta R^2$ by Regime ({BACKBONE_LABELS.get(vis_bb, vis_bb)}, $h={ref_h}$)")
    y_min = min(-0.25, min(vals_base + vals_cf + vals_ora + marker_vals) - 0.25)
    ax.set_ylim(y_min, 1.15)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2, frameon=True, framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ---- Panel B: Horizon scaling O(h^2) verification ----
    ax = axes[0, 1]
    h_arr = np.array(horizons, dtype=np.float64)
    by_h = data["results"][vis_bb]["by_horizon"]
    for r in regimes:
        mses = [by_h[str(h)]["per_regime"][r]["residual_reuse"]["phys_mse"] * 1e4 for h in horizons]  # cm^2
        ax.plot(
            h_arr,
            mses,
            marker="o",
            linewidth=2.2,
            color=COLORS.get(r, "#111827"),
            label=REGIME_LABELS.get(r, r).replace("\n", " "),
        )
    # Reference O(h^2) curve anchored at additive_ee_drift h=3.
    if "additive_ee_drift" in regimes and len(horizons) >= 2:
        ref_idx = 1 if len(horizons) > 1 else 0
        ref_mse = by_h[str(horizons[ref_idx])]["per_regime"]["additive_ee_drift"]["residual_reuse"]["phys_mse"] * 1e4
        c_quad = ref_mse / (horizons[ref_idx] ** 2)
        ax.plot(
            h_arr,
            c_quad * (h_arr**2),
            linestyle="--",
            color="#374151",
            linewidth=1.4,
            label="$\\propto h^2$ theorem ref.",
        )

    ax.set_xticks(horizons)
    ax.set_xlabel("Action-Chunk Horizon $h$ (steps at 5 Hz)")
    ax.set_ylabel("Counterfactual Physical MSE ($\\mathrm{cm}^2$)")
    ax.set_title(f"(B) Horizon Error Scaling vs. $\\mathcal{{O}}(h^2)$ Bound ({BACKBONE_LABELS.get(vis_bb, vis_bb)})")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, linestyle="--", alpha=0.35)

    # ---- Panel C: 1-Shot Hindsight Planning Recovery Rate ----
    ax = axes[1, 0]
    hs = data["results"][vis_bb].get("hindsight_planning", {})
    if hs and "per_regime" in hs:
        w = 0.20
        m_keys = [
            ("readout_factual_base", "Factual baseline", COLORS["base"]),
            ("readout_residual_reuse", "Residual reuse", COLORS["cf"]),
            ("readout_soft_gated_full", "Soft-gated reuse (ours)", COLORS["gated"]),
            ("oracle_candidate", "Oracle ceiling", COLORS["oracle"]),
        ]
        for idx_m, (mk, lbl, col) in enumerate(m_keys):
            rates = [hs["per_regime"][r]["methods"][mk]["recovery_rate_on_failed"] for r in regimes]
            heights = [0.0 if rate is None else 100.0 * rate for rate in rates]
            offs = (idx_m - 1.5) * w
            bars = ax.bar(x + offs, heights, w, label=lbl, color=col, alpha=0.92)
            for rect, rate in zip(bars, rates, strict=True):
                v = rect.get_height()
                text = "n/a" if rate is None else f"{v:.0f}%"
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, text, ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([REGIME_LABELS.get(r, r) for r in regimes], fontsize=8.5)
        ax.set_ylim(0, 130)
        ax.set_ylabel("1-Shot Recovery Rate on Failed Attempts (%)")
        bb_lbl = BACKBONE_LABELS.get(vis_bb, vis_bb)
        ax.set_title(f"(C) 1-Shot Hindsight Planning Recovery ({bb_lbl}, $h={hs['horizon']}$)")
        ax.legend(fontsize=7.6, loc="upper center", ncol=2, frameon=True, framealpha=0.92)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "No hindsight planning data", ha="center", va="center")

    # ---- Panel D: Failure-Mode Detector Probe (Selective Risk-Coverage & Hybrid Fallback) ----
    ax = axes[1, 1]
    fp = data["results"][vis_bb].get("failure_probe_all_horizons", {})
    if fp and fp.get("selective_curve"):
        curve = fp["selective_curve"]
        covs = [100.0 * pt["coverage"] for pt in curve]
        sel = [pt["selective_delta_r2"] for pt in curve]
        hyb = [pt["hybrid_fallback_delta_r2"] for pt in curve]
        ax.plot(covs, sel, marker="o", linewidth=2.2, color=COLORS["cf"], label="Abstaining selective $\\Delta R^2$")
        ax.plot(
            covs,
            hyb,
            marker="s",
            linewidth=2.2,
            color=COLORS["gated"],
            label="100%-cov hybrid fallback $\\Delta R^2$",
        )
        ax.axhline(
            fp["overall_base_delta_r2"],
            linestyle=":",
            color=COLORS["base"],
            linewidth=1.5,
            label=f"Factual baseline ({fp['overall_base_delta_r2']:.2f})",
        )
        ax.axhline(
            fp["full_probe"]["soft_gated_delta_r2"],
            linestyle="--",
            color="#047857",
            linewidth=1.6,
            label=f"Soft-gated reuse ({fp['full_probe']['soft_gated_delta_r2']:.2f})",
        )
        auroc_txt = (
            f"Failure Detector AUROC (5-fold CV)\n"
            f"  Reuse hurts: lat={fp['latent_only_probe']['auroc_reuse_hurts']:.3f}, "
            f"full={fp['full_probe']['auroc_reuse_hurts']:.3f}\n"
            f"  Catastrophic: lat={fp['latent_only_probe']['auroc_catastrophic']:.3f}, "
            f"full={fp['full_probe']['auroc_catastrophic']:.3f}"
        )
        ax.text(
            0.97,
            0.05,
            auroc_txt,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F3F4F6", "edgecolor": "#D1D5DB"},
        )
        ax.set_xlabel("Retained Coverage (%)")
        ax.set_ylabel("Physical Displacement $\\Delta R^2$")
        ax.set_title(f"(D) Failure-Mode Detector Probe ({BACKBONE_LABELS.get(vis_bb, vis_bb)}, all $h$)")
        ax.invert_xaxis()
        ax.legend(fontsize=7.6, loc="upper left", frameon=True, framealpha=0.92)
        ax.grid(True, linestyle="--", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "No failure probe data", ha="center", va="center")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_prefix.with_name(out_prefix.name + ".pdf")
    png_path = out_prefix.with_name(out_prefix.name + ".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_results] Saved {pdf_path} and {png_path}", flush=True)
    return pdf_path, png_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot 4-panel counterfactual JEPA summary figure.")
    parser.add_argument("--summary", type=Path, required=True, help="Path to results_summary.json.")
    parser.add_argument("--out-prefix", type=Path, required=True, help="Output file path prefix (without extension).")
    args = parser.parse_args(argv)
    plot_summary(args.summary, args.out_prefix)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Manuscript Figure 5. Human HAP1 transfer, B*51:01 submotifs and SILAC censoring."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CODE = Path(__file__).resolve().parent
B51_E1 = "ERAP1_KO_vs_WT_erap1_continuous"
BLUE, ORANGE, GREY = "#1B4F72", "#BD5D16", "#64696D"


def intervals(ax, fits, y, offset, color, marker, label):
    ax.errorbar([r["beta_D"] for r in fits], np.asarray(y) + offset,
                xerr=[1.96 * r["se_D"] for r in fits], fmt=marker, color=color,
                ms=3.1, lw=0.85, capsize=1.6, label=label)


def style(ax, ticks, labels, xlabel):
    ax.set_yticks(ticks, labels)
    ax.set_xlabel(xlabel)
    ax.axvline(0, color="0.55", ls="--", lw=0.65, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="x", color="0.92", lw=0.5)
    ax.set_axisbelow(True)


@plt.style.context("default", after_reset=True)
def make_figure(results_dir, fig_dir):
    def read(name):
        return json.loads((results_dir / name).read_text())

    aranha = read("aranha2026_validation.json")["states"]
    b51 = read("b51_submotif_and_sensitivities.json")["b51_submotif"]
    tobit = read("silac_tobit_and_dedup.json")["arms"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7, "axes.titlesize":8,
                         "axes.titleweight":"bold", "axes.labelsize":7.5, "pdf.fonttype":42})
    fig = plt.figure(figsize=(7.2, 5.65), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.04, 1], height_ratios=[1, 1, 1.1],
                            hspace=.12, wspace=.11)
    ax = fig.add_subplot(grid[:, 0])
    keys = ["pooled_allele_fe", "HLA-B*40:01", "HLA-A*02:01", "HLA-C*03:04"]
    labels = ["Pooled FE", "B*40:01", "A*02:01", "C*03:04"]
    strata = [("all_lengths", "All lengths"), ("9mer", "9-mers"), ("non9mer", "Other lengths"),
              ("measured_P1", "Measured P1 (16 residues)")]
    ticks, names = [], []
    for i, (key, title) in enumerate(strata):
        y = -np.arange(4) - 5.6*i
        for st, off, col, mk, lbl in [("UNT", .17, BLUE, "o", "Basal"), ("IFNG", -.17, ORANGE, "s", "IFN-γ")]:
            fits = aranha[st]["fits"] if key == "all_lengths" else aranha[st]["stratified_fits"][key]
            intervals(ax, [fits[k] for k in keys], y, off, col, mk, lbl if i == 0 else "_nolegend_")
        ax.text(0, y[0]+.73, title, transform=ax.get_yaxis_transform(), weight="bold", fontsize=7.2)
        ticks.extend(y)
        names.extend(labels)
    style(ax, ticks, names, "ERAP1 slope")
    ax.set_title("A   Aranha HAP1", loc="left", pad=8)
    ax.set_ylim(ticks[-1]-.8, 1.65)
    ax.legend(loc="upper right", frameon=False, ncol=2, handlelength=1.0, columnspacing=.8)

    ax = fig.add_subplot(grid[0, 1])
    motifs = ["All", "Pro2", "Ala2", "Other"]
    y = -np.arange(4)
    for key, off, col, mk, label in [(B51_E1, .15, BLUE, "o", "ERAP1 KO"),
                                     ("DOUBLE_KO_c1_vs_WT_max", -.15, ORANGE, "D", "DKO c1")]:
        intervals(ax, [b51["contrasts"][key][m] for m in motifs], y, off, col, mk, label)
    style(ax, y, motifs, "Regression slope")
    ax.set_title("B   B*51:01 Submotifs", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.50, -.36), frameon=False, ncol=2,
              handlelength=1.0, columnspacing=.8, fontsize=7)

    ax = fig.add_subplot(grid[1, 1])
    metrics = ["total", "composition", "within"]
    for key, offset, color, mk, label in [
        ("arm_specific_2of3", .19, ORANGE, "s", "Arm-specific ≥2/3"),
        ("regression_common", 0, BLUE, "o", "Regression set"),
        ("arm_specific_3of3", -.19, GREY, "^", "Arm-specific 3/3")]:
        d = b51["erap1_intensity_cohorts"][key]["intensity_weighted_mean_D"]
        ax.plot([d[m] for m in metrics], -np.arange(3)+offset, mk, ms=3.4, color=color, label=label)
    style(ax, -np.arange(3), ["Total", "Composition", "Within"], "Change in intensity-weighted mean score (KO − WT)")
    ax.set_title("ERAP1 KO Decomposition", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0,-.40), ncol=3, frameon=False,
              columnspacing=.6, handlelength=.6, fontsize=6.1)

    ax = fig.add_subplot(grid[2, 1])
    arms = ["A29_rep1", "A29_rep2", "W632_rep1", "W632_rep2"]
    y = -np.arange(4)
    for key, off, col, mk, label in [("primary_ols", .19, BLUE, "o", "OLS"),
                                     ("primary_left_tobit", 0, ORANGE, "s", "Left-Tobit"),
                                     ("both_channel_ols", -.19, GREY, "^", "Both channels")]:
        fits = [tobit[a]["encodings"]["erap2_continuous"]["with_log_wt"][key] for a in arms]
        intervals(ax, fits, y, off, col, mk, label)
    style(ax, y, ["A29 R1", "A29 R2", "W6/32 R1", "W6/32 R2"], "Continuous ERAP2 slope")
    ax.set_title("C   SILAC Censoring", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0,-.37), ncol=3, frameon=False,
              handlelength=1., columnspacing=.8)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(fig_dir / f"fig6_external_submotif.{ext}", dpi=300, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


if __name__ == "__main__":
    results = Path(os.environ.get("ERAP_OUT_DIR", CODE.parent / "results"))
    figures = Path(os.environ.get("ERAP_FIG_DIR", CODE.parent / "figures"))
    make_figure(results, figures)

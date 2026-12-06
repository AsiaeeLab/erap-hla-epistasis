#!/usr/bin/env python3
"""Generate Figures 1-5, Graphical Abstract, and Supplemental Tables S1-S7 (LaTeX + CSV summaries)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle, Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_artwork as art  # noqa: E402
from config import DEFAULT_WEIGHTS, resolve_fig_dir, resolve_results_dir  # noqa: E402


HEADER_COLOR = "#213C52"


def panel_header(panel, letter, text="", text_x=115):
    art.label(panel, 5, 955, f"{letter}.", size=11.0, bold=True, align="left", color=HEADER_COLOR)
    if text:
        art.label(panel, text_x, 955, text, size=8.4, align="left", bold=True, color=HEADER_COLOR)


def shuffle_hist(ax, fit, bins, ylim, *, show_effect=True):
    draws = fit["null"]["beta"]["draws"]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    obs = fit["observed"]["beta"]
    ax.axvspan(lo, hi, ymax=0.71, facecolor=art.BLUE, alpha=0.10, lw=0)
    ax.hist(draws, bins=bins, color=art.BAR, edgecolor="white", linewidth=0.35, zorder=2)
    ax.axvline(obs, color=art.RED, lw=2.0, ymax=0.71, zorder=3)
    ax.set(xlim=(bins[0], bins[-1]), ylim=(0, ylim),
           xlabel=r"Trimming slope $\beta_D$ under shuffled $w(\mathrm{P1})$", ylabel="Shuffles")
    data_top = 0.71 * ylim
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(0, data_top)
    ax.set_yticks(ticks[ticks <= data_top])
    ax.spines["left"].set_bounds(0, data_top)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=art.GRID, lw=0.4)
    ax.add_patch(Rectangle((0.02, 0.88), 0.04, 0.06, transform=ax.transAxes,
                           facecolor=art.BLUE, alpha=0.10, lw=0))
    ax.text(0.075, 0.91, "95% null", transform=ax.transAxes, va="center", fontsize=7.6, color=art.SLATE)
    if show_effect:
        value = rf"$\beta_D = {obs:+.3f}$" + "\n" + rf"$p = {fit['null']['beta']['p_right']:.3f}$"
    else:
        value = "Observed"
    ax.text(0.98, 0.98, value, transform=ax.transAxes, ha="right", va="top",
            color=art.RED, fontsize=7.6, linespacing=1.05)


def replicate_panel(panel, letter, number, data, fit, bins, ymax):
    panel_header(panel, letter, f"HLA-A29 IP, Rep. {number}", text_x=125)
    art.label(panel, 975, 865, f"n = {data['n']:,}", align="right", size=7.8, color=art.SLATE)
    ax = panel.inset_axes([0.19, 0.22, 0.77, 0.60])
    shuffle_hist(ax, fit, bins, ymax)
    ax.set_xlabel(r"Shuffled slope $\beta_D$", fontsize=8.6, labelpad=2)
    ax.set_ylabel("Shuffles", fontsize=8.6, labelpad=2)
    ax.tick_params(labelsize=7.8)


def encoding_rows(primary, sensitivity):
    purified = primary["erap2_continuous"]
    basic = primary["erap2_rk_binary"]
    cellular = sensitivity["sanzbravo_akmrq_binary"]
    both = sensitivity["both_channels_continuous"]
    p_purified = primary["scalefree_shuffle"]["erap2_continuous"]["null"]["beta"]["p_right"]
    return [
        (purified["beta_D"], purified["se"][purified["names"].index("D")], purified["r2"], f"{p_purified:.3f}"),
        (basic["beta_D"], basic["se_D"], basic["r2"], f"{basic['exact_two_residue_p_right']:.3f}"),
        (cellular["beta_D"], cellular["se_D"], cellular["r2"], f"{cellular['exact_5residue_p_right']:.4f}"),
        (both["beta_D"], both["se_D"], both["r2"], f"{both['p_beta_right']:.3f}"),
    ]


def encoding_panel(panel, primary, sensitivities):
    panel_header(panel, "C", "ERAP2 measures", text_x=98)
    reps = [(art.BLUE, "o", 1), (art.TEAL, "s", -1)]
    for i, (color, marker, _) in enumerate(reps):
        x = 640 + 190 * i
        panel.plot(x, 955, marker, ms=3.6, color=color)
        art.label(panel, x + 22, 955, f"Rep. {i + 1}", size=7.3, align="left")
    left, bottom, width, height = 0.36, 0.22, 0.31, 0.60
    ax = panel.inset_axes([left, bottom, width, height])
    ax.set_ylim(0, 4)
    ax.set_xlim(0, 1.8)
    ax.set_xticks([0, 0.5, 1, 1.5], labels=["0", "0.5", "1", "1.5"])
    ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(length=2.5, labelsize=7.4)
    ax.set_xlabel(r"Slope $\beta_D$", labelpad=2, fontsize=8.4)
    ax.grid(axis="x", color=art.GRID, lw=0.4)
    art.label(panel, 8, 855, "Measure", size=7.4, color=art.SLATE, align="left", bold=True)
    art.label(panel, 515, 855, "95% CI", size=7.4, color=art.SLATE, bold=True)
    art.label(panel, 765, 855, r"$R^2$%", size=7.6, color=art.SLATE, bold=True)
    art.label(panel, 925, 855, r"$p_{\beta}$", size=7.6, color=art.SLATE, bold=True)
    labels = [
        "X\u2013ACC " + r"$w(\mathrm{P1})$",
        "Basic {R,K}",
        "Cell. {A,K,M,R,Q}",
        "Both-ch. X\u2013ACC",
    ]
    for i, text in enumerate(labels):
        y = len(labels) - i - 0.5
        art.label(panel, 8, 1000 * (bottom + height * y / 4), text, size=7.3, align="left")
    for data, sensitivity, (color, marker, sign) in zip(primary, sensitivities, reps):
        for i, (beta, se, r2, p_text) in enumerate(encoding_rows(data, sensitivity)):
            y = len(labels) - i - 0.5 + sign * 0.19
            ax.errorbar(beta, y, xerr=1.96 * se, fmt=marker, color=color, ms=3.4, lw=1.0, capsize=1.8)
            y_panel = 1000 * (bottom + height * y / 4)
            art.label(panel, 765, y_panel, f"{100 * r2:.1f}", color=color, size=7.2)
            art.label(panel, 925, y_panel, p_text, color=color, size=7.2)
    for boundary in range(1, 4):
        y = 1000 * (bottom + height * boundary / 4)
        art.stroke(panel, [(8, y), (990, y)], art.GRID, 0.4)
        ax.axhline(boundary, color=art.GRID, lw=0.4)


@plt.rc_context({"font.size": 10.2, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0})
def make_fig1(results_dir: Path, fig_dir: Path) -> None:
    silac = art.load_json(results_dir, "h1_silac_ko.json")
    ags = art.load_json(results_dir, "sensitivity_checks.json")
    arms = ["A29_rep1", "A29_rep2"]
    primary = [silac["arms"][arm]["unmasked"] for arm in arms]
    fits = [data["scalefree_shuffle"]["erap2_continuous"] for data in primary]
    sensitivities = [ags["silac_dk1g8"][arm] for arm in arms]
    draws = [fit["null"]["beta"]["draws"] for fit in fits]
    bins = np.linspace(np.floor(np.min(draws) * 2) / 2, np.ceil(np.max(draws) * 2) / 2, 35)
    ymax = max(np.histogram(values, bins)[0].max() for values in draws) / 0.71

    # Figure 2: Single-row 3-panel ERAP2 permutation nulls (A, B) and measures (C)
    fig = plt.figure(figsize=(6.5, 2.15), dpi=300)
    grid = fig.add_gridspec(
        1, 3,
        width_ratios=[1.0, 1.0, 1.18],
        left=0.015, right=0.985, top=0.98, bottom=0.14,
        wspace=0.10,
    )

    for i, letter in enumerate("AB"):
        ax_ab = fig.add_subplot(grid[0, i])
        art.canvas(ax_ab)
        replicate_panel(ax_ab, letter, i + 1, primary[i], fits[i], bins, ymax)

    ax_c = fig.add_subplot(grid[0, 2])
    art.canvas(ax_c)
    encoding_panel(ax_c, primary, sensitivities)

    art.export(fig, fig_dir, "fig1_shuffle")


def make_fig2_residues(results_dir: Path, fig_dir: Path) -> None:
    d = art.load_json(results_dir, "h1_silac_ko.json")
    rows = [line.rstrip("\n").split("\t") for line in DEFAULT_WEIGHTS.open() if not line.startswith("#")]
    hdr, body = rows[0], rows[1:]
    classes = {dict(zip(hdr, r))["residue"]: dict(zip(hdr, r))["class_erap2"] for r in body}
    r1 = d["arms"]["A29_rep1"]["per_residue"]["by_residue"]
    r2 = d["arms"]["A29_rep2"]["per_residue"]["by_residue"]
    order = d["arms"]["A29_rep1"]["per_residue"]["order_by_mean_descending"]
    cmap = {"favorable": "#1b4965", "neutral": "#b07d2b", "refractory": "#7a8288"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    xs = np.arange(len(order))
    for i, aa in enumerate(order):
        col = cmap[classes[aa]]
        ax1.errorbar(i - 0.15, r1[aa]["mean"], yerr=r1[aa]["se"], fmt="o", ms=4.2, lw=1.1, color=col, capsize=2)
        ax1.errorbar(i + 0.15, r2[aa]["mean"], yerr=r2[aa]["se"], fmt="s", ms=3.8, lw=1.1, color=col, alpha=0.65, capsize=2)
        ax1.plot(i - 0.15, r1[aa]["median"], marker="_", ms=6, color="#9a3f3f", mew=1.4, zorder=5)
        if aa in ("A", "L"):
            ax1.axvspan(i - 0.42, i + 0.42, color="#9a3f3f", alpha=0.08, zorder=0)
    ax1.axhline(0.0, color="0.4", lw=0.9, ls="--", zorder=0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(order, fontsize=8, fontweight="bold")
    ax1.set_ylabel(r"$\log_2(\mathrm{KO}/\mathrm{WT})$ by N-terminal residue", fontsize=8.5)
    ax1.set_xlabel("N-terminal (P1) residue (ordered by Replicate 1 mean)", fontsize=8.5)
    ax1.text(-0.08, 1.04, "A.", transform=ax1.transAxes, fontweight="bold", fontsize=10)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1b4965", markersize=5.5, label="Fluor. high (R, K)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#b07d2b", markersize=5.5, label="Fluor. mid (M, L)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#7a8288", markersize=5.5, label="Fluor. floor (16 aa)"),
        Line2D([0], [0], marker="_", color="#9a3f3f", lw=0, markersize=7, markeredgewidth=1.5, label="Rep. 1 median"),
    ]
    ax1.legend(handles=handles, frameon=False, fontsize=7, loc="lower left")
    ax1.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    m1_all = np.array([r1[aa]["mean"] for aa in order])
    m2_all = np.array([r2[aa]["mean"] for aa in order])
    rx = np.argsort(np.argsort(m1_all)).astype(float)
    ry = np.argsort(np.argsort(m2_all)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    rho = float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    for aa in order:
        col = cmap[classes[aa]]
        ax2.scatter(r1[aa]["mean"], r2[aa]["mean"], color=col, s=28, zorder=3, edgecolors="white", linewidth=0.4)
        dx, dy = (4.0, -6.5) if aa in ("W", "P", "L", "F") else (3.5, 2.5)
        ax2.annotate(aa, (r1[aa]["mean"], r2[aa]["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, fontweight="bold" if aa in ("R", "A", "K", "L", "W") else "normal", color="#9a3f3f" if aa in ("A", "L") else "0.2")
    lims = [min(m1_all.min(), m2_all.min()) - 0.25, max(m1_all.max(), m2_all.max()) + 0.25]
    ax2.plot(lims, lims, color="0.75", lw=0.9, ls=":", zorder=1)
    ax2.axhline(0.0, color="0.85", lw=0.7, zorder=0)
    ax2.axvline(0.0, color="0.85", lw=0.7, zorder=0)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.text(0.05, 0.92, rf"Spearman $\rho = {rho:.2f}$", transform=ax2.transAxes, fontsize=8, color="0.2")
    ax2.set_xlabel(r"Replicate 1 mean $\log_2(\mathrm{KO}/\mathrm{WT})$", fontsize=8.5)
    ax2.set_ylabel(r"Replicate 2 mean $\log_2(\mathrm{KO}/\mathrm{WT})$", fontsize=8.5)
    ax2.text(-0.14, 1.04, "B.", transform=ax2.transAxes, fontweight="bold", fontsize=10)
    ax2.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_residues.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig2_residues.pdf")


def direction_groups(results_dir: Path):
    silac = art.load_json(results_dir, "h1_silac_ko.json")
    b51 = art.load_json(results_dir, "h1_b51_ko.json")
    a375 = art.load_json(results_dir, "h5_a375.json")
    hap1 = art.load_json(results_dir, "h7_hap1.json")
    pf = art.load_json(results_dir, "pf_transduction.json")
    b27 = art.load_json(results_dir, "b27_haplotypes.json")
    gm = art.load_json(results_dir, "gm_erap2.json")

    def se_silac(arm):
        e = silac["arms"][arm]["unmasked"]["erap2_continuous"]
        return e["beta_D"], e["se"][e["names"].index("D")]

    groups = [
        ("Isogenic, natural cell line", [
            ("HLA-A29 IP, rep. 1 (ERAP2 KO)", *se_silac("A29_rep1")),
            ("HLA-A29 IP, rep. 2 (ERAP2 KO)", *se_silac("A29_rep2")),
            ("Pan-HLA W6/32 IP, rep. 1 (ERAP2 KO)", *se_silac("W632_rep1")),
            ("Pan-HLA W6/32 IP, rep. 2 (ERAP2 KO)", *se_silac("W632_rep2")),
            ("PF97387 (ERAP2 gain, allele FE)", pf["contrasts"]["mock_over_erap2"]["h1_form_allele_fe"]["beta_D"], pf["contrasts"]["mock_over_erap2"]["h1_form_allele_fe"]["se_D"]),
            ("A-375 (ERAP1 allotype 10/2, allele FE)", a375["fits"]["validated_alleles_unmasked_allele_fe"]["beta_D_star"], a375["fits"]["validated_alleles_unmasked_allele_fe"]["se_D_star"]),
            ("HAP1 (ERAP1 KO, allele FE)", hap1["fits"]["pooled"]["beta_D"], hap1["fits"]["pooled"]["se_D"]),
        ]),
        ("Isogenic, class I-null transfectant", [
            (f"721.221\u2013B*51:01 ({lbl})", b51["contrasts"][k]["unmasked"]["beta_D"], b51["contrasts"][k]["unmasked"]["se_D"])
            for k, lbl in (("ERAP2_KO", "ERAP2 knockout"), ("ERAP1_KO", "ERAP1 knockout"), ("DOUBLE_KO_c1", "double KO, clone 1"), ("DOUBLE_KO_c19", "double KO, clone 19"))
        ]),
        ("Cross-line, enzyme confounded with background", [
            (f"B*27:05 lines ({lbl})", b27["contrasts"][k]["all_ligands_unmasked"]["beta_D"], b27["contrasts"][k]["all_ligands_unmasked"]["se_D"])
            for k, lbl in (("hap10_over_hap2", "ERAP1 Hap10/Hap2"), ("hap3_over_hap2", "ERAP1 Hap3/Hap2"), ("hap8_over_hap2", "ERAP1 Hap8/Hap2"))
        ] + [("GM19397/GM19452 (ERAP2 absent/present)", gm["fits"]["erap2_class_unmasked"]["beta_D"], gm["fits"]["erap2_class_unmasked"]["se_D"])]),
        ("Zero-expectation controls", [
            ("721.221\u2013B*51:01 (clone 1 vs. clone 19)", b51["clone_control"]["all_ligands"]["beta_D"], b51["clone_control"]["all_ligands"]["se_D"]),
            ("P50 (batch 2 vs. batch 1)", b27["contrasts"]["batch_floor_p50_new_over_old"]["all_ligands_unmasked"]["beta_D"], b27["contrasts"]["batch_floor_p50_new_over_old"]["all_ligands_unmasked"]["se_D"]),
        ]),
    ]

    return groups


def make_fig3_direction(results_dir: Path, fig_dir: Path) -> None:
    groups = direction_groups(results_dir)
    fig, ax = plt.subplots(figsize=(7.1, 5.5))
    colors = ["#1b4965", "#9a3f3f", "#6b705c", "#b07d2b"]
    y, yticks, ylabels = 0.0, [], []
    for gi, (title, items) in enumerate(groups):
        ax.text(-0.02, y + 0.72, f"{'ABCD'[gi]}.", transform=ax.get_yaxis_transform(), fontweight="bold", fontsize=9.5, va="center", ha="right", clip_on=False)
        ax.text(0.01, y + 0.72, title, transform=ax.get_yaxis_transform(), fontsize=8.5, fontweight="bold", color=colors[gi], va="center", ha="left", clip_on=False)
        for label_txt, beta, se in items:
            ax.errorbar(beta, y, xerr=1.96 * se, fmt="o", ms=4.5, lw=1.3, capsize=2.5, color=colors[gi], ecolor=colors[gi])
            yticks.append(y)
            ylabels.append(label_txt)
            y -= 0.85
        y -= 0.9
    ax.axvline(0.0, color="0.35", lw=1.0, ls="--", zorder=0)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7.5)
    ax.set_ylim(y + 0.4, 1.4)
    ax.set_xlabel(r"$\beta_D$, regression slope on $w(\mathrm{P1})$ (positive = enriched at lower enzyme activity)", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_direction.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig2_direction.pdf")


def make_fig4(results_dir: Path, fig_dir: Path) -> None:
    av = art.load_json(results_dir, "assignment_validation.json")
    silac = art.load_json(results_dir, "h1_silac_ko.json")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 3.0))

    c03_6 = 100 * av["KO_donor"]["regimes"]["equal"]["alleles"]["HLA-C*03:04"]["recall_median"]
    c03_3 = 100 * av["HAP1"]["regimes"]["equal"]["alleles"]["HLA-C*03:04"]["recall_median"]
    c16_6 = 100 * av["KO_donor"]["regimes"]["equal"]["alleles"]["HLA-C*16:01"]["recall_median"]
    c16_3 = 100 * av["PF97387"]["regimes"]["equal"]["alleles"]["HLA-C*16:01"]["recall_median"]
    x, w = np.arange(2), 0.34
    b1 = ax1.bar(x - w / 2, [c03_6, c16_6], w, color="#9a3f3f", label="Six-allele genotype")
    b2 = ax1.bar(x + w / 2, [c03_3, c16_3], w, color="#1b4965", label="Three-allele genotype")
    ax1.axhline(50.0, color="0.4", lw=0.9, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["HLA-C*03:04", "HLA-C*16:01"], fontsize=8)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Assignment recall (%)", fontsize=8.5)
    ax1.legend(frameon=False, fontsize=7, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7)
    ax1.text(-0.18, 1.05, "A.", transform=ax1.transAxes, fontweight="bold", fontsize=10)

    items = [
        ("B*40:01 (A29)", av["KO_donor"]["regimes"]["equal"]["alleles"]["HLA-B*40:01"]["precision_median"], av["KO_donor"]["regimes"]["matched"]["alleles"]["HLA-B*40:01"]["precision_median"]),
        ("A*29:02 (W6/32)", av["KO_donor"]["regimes"]["equal"]["alleles"]["HLA-A*29:02"]["precision_median"], av["KO_donor"]["regimes"]["matched_w632"]["alleles"]["HLA-A*29:02"]["precision_median"]),
        ("C*16:01 (PF)", av["PF97387"]["regimes"]["equal"]["alleles"]["HLA-C*16:01"]["precision_median"], av["PF97387"]["regimes"]["matched"]["alleles"]["HLA-C*16:01"]["precision_median"]),
        ("C*03:04 (HAP1)", av["HAP1"]["regimes"]["equal"]["alleles"]["HLA-C*03:04"]["precision_median"], av["HAP1"]["regimes"]["matched"]["alleles"]["HLA-C*03:04"]["precision_median"]),
    ]
    x2 = np.arange(len(items))
    ax2.bar(x2 - w / 2, [100 * it[1] for it in items], w, color="#6b705c", label="Equal mixture")
    ax2.bar(x2 + w / 2, [100 * it[2] for it in items], w, color="#b07d2b", label="Matched mixture")
    ax2.axhline(50.0, color="0.4", lw=0.9, ls="--")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([it[0] for it in items], fontsize=7, rotation=25, ha="right")
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Assignment precision (%)", fontsize=8.5)
    ax2.legend(frameon=False, fontsize=7, loc="upper right")
    ax2.text(-0.18, 1.05, "B.", transform=ax2.transAxes, fontweight="bold", fontsize=10)

    alleles = ["HLA-A*29:02", "HLA-A*03:01", "HLA-B*40:01", "HLA-B*44:03"]
    a29_c = {h: sum(int(silac["arms"][arm]["deconvolution"]["per_allele_counts"].get(h, 0)) for arm in ("A29_rep1", "A29_rep2")) for h in alleles}
    w632_c = {h: sum(int(silac["arms"][arm]["deconvolution"]["per_allele_counts"].get(h, 0)) for arm in ("W632_rep1", "W632_rep2")) for h in alleles}
    a29_t, w632_t = sum(a29_c.values()), sum(w632_c.values())
    x3 = np.arange(len(alleles))
    ax3.bar(x3 - w / 2, [100 * a29_c[h] / a29_t for h in alleles], w, color="#1b4965", label="DK1G8 (anti-A29)")
    ax3.bar(x3 + w / 2, [100 * w632_c[h] / w632_t for h in alleles], w, color="#7a8288", label="W6/32 (post-A29)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([h.replace("HLA-", "") for h in alleles], fontsize=7.2, rotation=20)
    ax3.set_ylim(0, 95)
    ax3.set_ylabel("Share of validated ligands (%)", fontsize=8.5)
    ax3.legend(frameon=False, fontsize=7, loc="upper right")
    ax3.text(-0.18, 1.05, "C.", transform=ax3.transAxes, fontweight="bold", fontsize=10)
    for ax in (ax1, ax2, ax3):
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_deconvolution.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig4_deconvolution.pdf")


def make_fig5(results_dir: Path, fig_dir: Path) -> None:
    rows_w = [line.rstrip("\n").split("\t") for line in DEFAULT_WEIGHTS.open() if not line.startswith("#")]
    hdr, body = rows_w[0], rows_w[1:]
    sets = {"erap1": set(), "erap2": set()}
    for r in body:
        d = dict(zip(hdr, r))
        for e in ("erap1", "erap2"):
            if d[f"class_{e}"] == "favorable":
                sets[e].add(d["residue"])
    p1 = {}
    with gzip.open(results_dir / "ligand_features.tsv.gz", "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            p1.setdefault(r["allele"], Counter())[r["p1"]] += 1
    ref = {e: {a: 100.0 * sum(cnts[aa] for aa in sets[e]) / sum(cnts.values()) for a, cnts in p1.items()} for e in sets}
    h6 = art.load_json(results_dir, "h6_spanning.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1.0]})
    offsets = {
        ("erap2", "HLA-A*29:02"): (16, 18), ("erap2", "HLA-B*51:01"): (-2, -20), ("erap2", "HLA-B*52:01"): (28, -20),
        ("erap1", "HLA-B*27:05"): (-12, 18), ("erap1", "HLA-C*06:02"): (-14, 18), ("erap1", "HLA-B*51:01"): (22, 18), ("erap1", "HLA-B*52:01"): (-6, -20),
    }
    for idx, (e, col) in enumerate((("erap1", "#1b4965"), ("erap2", "#b07d2b"))):
        vals = sorted(ref[e].values())
        rng = np.random.default_rng(42 + idx)
        ax1.scatter(vals, np.full(len(vals), idx) + rng.uniform(-0.16, 0.16, size=len(vals)), s=14, color=col, alpha=0.35, edgecolors="none")
        med = np.median(vals)
        ax1.plot([med, med], [idx - 0.25, idx + 0.25], color="0.15", lw=1.6)
        for p in h6["pairs"]:
            if p["enzyme"] == e:
                v = 100.0 * p["S"]
                ec = "#9a3f3f" if p["reported"] else "0.25"
                ax1.scatter([v], [idx], marker="D" if p["reported"] else "o", s=42, facecolor="#9a3f3f" if p["reported"] else "white", edgecolor=ec, lw=1.2, zorder=5)
                dx, dy = offsets[(e, p["allele"])]
                ax1.annotate(p["allele"].replace("HLA-", ""), (v, idx), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=6.8, color=ec, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.5, color="0.55"))
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["ERAP1", "ERAP2"], fontsize=8.5, fontweight="bold")
    ax1.set_ylim(-0.55, 1.55)
    ax1.set_xlabel("Favorable P1 residues in reference repertoire (%)", fontsize=8.5)
    ax1.text(-0.14, 1.05, "A.", transform=ax1.transAxes, fontweight="bold", fontsize=10)

    pairs = sorted(h6["pairs"], key=lambda r: r["percentile"])
    y2 = np.arange(len(pairs))
    ax2.barh(y2, [p["percentile"] for p in pairs], height=0.58, color=["#9a3f3f" if p["reported"] else "0.72" for p in pairs], edgecolor="0.35", lw=0.5)
    ax2.axvline(50.0, color="0.4", lw=0.9, ls="--")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{p['allele'].replace('HLA-', '')} \u00d7 {p['enzyme'].upper()}" for p in pairs], fontsize=7.5)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Within-enzyme spanning percentile", fontsize=8.5)
    ax2.text(0.93, 0.34, rf"Exact $p = {h6['exact_permutation_p_one_sided']:.3f}$", transform=ax2.transAxes, ha="right", fontsize=8, color="0.2")
    ax2.legend(handles=[Patch(facecolor="#9a3f3f", edgecolor="0.35", label="Reported association (n = 4)"), Patch(facecolor="0.72", edgecolor="0.35", label="Unreported / null (n = 3)")], frameon=False, fontsize=7, loc="lower right")
    ax2.text(-0.22, 1.05, "B.", transform=ax2.transAxes, fontweight="bold", fontsize=10)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_spanning.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig5_spanning.pdf")


def write_summary_csvs(results_dir: Path, fig_dir: Path) -> None:
    authoritative = results_dir / "table_all_contrasts_summary.csv"
    if authoritative.exists():
        target = fig_dir / authoritative.name
        if target.resolve() != authoritative.resolve():
            shutil.copyfile(authoritative, target)
        print(f"wrote {target.name} from authoritative ledger")
        return
    silac = art.load_json(results_dir, "h1_silac_ko.json")
    b51 = art.load_json(results_dir, "h1_b51_ko.json")
    a375 = art.load_json(results_dir, "h5_a375.json")
    hap1 = art.load_json(results_dir, "h7_hap1.json")
    pf = art.load_json(results_dir, "pf_transduction.json")
    b27 = art.load_json(results_dir, "b27_haplotypes.json")
    gm = art.load_json(results_dir, "gm_erap2.json")

    rows = []
    for arm in ("A29_rep1", "A29_rep2", "W632_rep1", "W632_rep2"):
        u = silac["arms"][arm]["unmasked"]
        for enc in ("erap2_continuous", "erap2_class"):
            f = u[enc]
            rows.append(("Venema_SILAC", arm, enc, u["n"], f["beta_D"], f["se"][1], f["r2"], u["scalefree_shuffle"][enc]["null"]["beta"]["p_right"]))
    for key in ("ERAP1_KO", "ERAP2_KO", "DOUBLE_KO_c1", "DOUBLE_KO_c19"):
        u = b51["contrasts"][key]["unmasked"]
        rows.append(("Guasp_B5101", key, u["encoding"], u["n"], u["beta_D"], u["se_D"], u["r2"], u["shuffle_p_right"]))
    cc = b51["clone_control"]["all_ligands"]
    rows.append(("Guasp_B5101", "DOUBLE_KO_c1_vs_c19", cc["encoding"], cc["n"], cc["beta_D"], cc["se_D"], cc["r2"], cc["scalefree_shuffle"]["max"]["null"]["beta"]["p_two_sided_abs"]))
    afe = a375["fits"]["validated_alleles_unmasked_allele_fe"]
    rows.append(("Nikopaschou_A375", "allotype10_vs_2_FE", "erap1_continuous", afe["n"], afe["beta_D_star"], afe["se_D_star"], afe["r2"], afe["scalefree_shuffle"]["null"]["beta"]["p_right"]))
    hp = hap1["fits"]["pooled"]
    rows.append(("Shapiro_HAP1", "ERAP1_KO_FE", "erap1_continuous", hp["n"], hp["beta_D"], hp["se_D"], hp["r2"], hp["scalefree_shuffle"]["null"]["beta"]["p_right"]))
    for k in ("mock_over_erap2", "untransduced_over_erap2"):
        f = pf["contrasts"][k]["h1_form_allele_fe"]
        rows.append(("SanzBravo_PF97387", k, "erap2_class", f["n"], f["beta_D"], f["se_D"], f["r2"], f["scalefree_shuffle"]["erap2_class"]["null"]["beta"]["p_right"]))
    for k in ("hap10_over_hap2", "hap3_over_hap2", "hap8_over_hap2", "batch_floor_p50_new_over_old"):
        f = b27["contrasts"][k]["all_ligands_unmasked"]
        rows.append(("SanzBravo_B27", k, "erap1_continuous", f["n"], f["beta_D"], f["se_D"], f["r2"], f["scalefree_shuffle"]["null"]["beta"]["p_right"]))
    gf = gm["fits"]["erap2_class_unmasked"]
    rows.append(("SanzBravo_GM", "GM19397_vs_GM19452", "erap2_class", gf["n"], gf["beta_D"], gf["se_D"], gf["r2"], gf["scalefree_shuffle"]["null"]["beta"]["p_right"]))

    out_csv = fig_dir / "table_all_contrasts_summary.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cohort", "contrast", "encoding", "n", "beta_D", "se_D", "r2", "perm_p"])
        w.writerows(rows)
    print(f"wrote {out_csv.name} ({len(rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=None)
    args = parser.parse_args()

    results_dir = resolve_results_dir(args.results_dir)
    fig_dir = resolve_fig_dir(args.fig_dir)
    art.make_graphical_abstract(results_dir, fig_dir)
    make_fig1(results_dir, fig_dir)
    make_fig2_residues(results_dir, fig_dir)
    make_fig3_direction(results_dir, fig_dir)
    from make_fig6_external_submotif import make_figure
    make_figure(results_dir, fig_dir)
    make_fig4(results_dir, fig_dir)
    make_fig5(results_dir, fig_dir)
    write_summary_csvs(results_dir, fig_dir)


if __name__ == "__main__":
    main()

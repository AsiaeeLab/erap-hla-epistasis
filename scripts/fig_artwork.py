#!/usr/bin/env python3
"""Graphical abstract and shared vector artwork helpers for ERAP1/ERAP2 figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path as FilePath

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

sys.path.insert(0, str(FilePath(__file__).resolve().parent.parent / "src"))
from config import resolve_fig_dir, resolve_results_dir  # noqa: E402

INK = "#203448"
SLATE = "#475569"
BLUE = "#1D4E89"
TEAL = "#0F766E"
ORANGE = "#C85A17"
RED = "#9A3F3F"
GRID = "#D8E1E8"
LIPID = "#94A3B8"
BAR = "#7598B7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8,
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": LIPID,
    "axes.linewidth": 0.6,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
})


def load_json(results_dir: FilePath, name: str):
    path = results_dir / name
    if name == "sensitivity_checks.json" and not path.exists():
        path = results_dir / "astra_gate_sensitivities.json"
    return json.loads(path.read_text())


def export(fig, fig_dir: FilePath, name: str):
    fig_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        path = fig_dir / f"{name}.{extension}"
        fig.savefig(path, dpi=300, facecolor="white")
        print(f"wrote {path.name}")
    plt.close(fig)


def canvas(ax):
    ax.set(xlim=(0, 1000), ylim=(0, 1000))
    ax.set_axis_off()


def label(ax, x, y, text, *, size=8, color=INK, bold=False, align="center", **kwargs):
    return ax.text(
        x, y, text, ha=align, va="center", fontsize=size, color=color,
        fontweight="bold" if bold else "normal", linespacing=1.15, zorder=12, **kwargs
    )


def curve(ax, start, segments, fill, edge, *, transform=None, width=1, close=True):
    vertices = [start, *(p for segment in segments for p in segment)]
    codes = [Path.MOVETO] + [Path.CURVE4] * (len(vertices) - 1)
    if close:
        vertices.append(start)
        codes.append(Path.CLOSEPOLY)
    patch = PathPatch(
        Path(vertices, codes), facecolor=fill, edgecolor=edge, lw=width,
        capstyle="round", joinstyle="round", transform=transform or ax.transData
    )
    ax.add_patch(patch)


def stroke(ax, points, color, width=1, **kwargs):
    x, y = zip(*points)
    ax.plot(x, y, color=color, lw=width, solid_capstyle="round", solid_joinstyle="round", zorder=2, **kwargs)


def arrow(ax, a, b, *, color=SLATE, bend=0, dashed=False, head=7):
    ax.add_patch(
        FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=head,
            connectionstyle=f"arc3,rad={bend}", linestyle="--" if dashed else "-",
            color=color, lw=1.2 if dashed else 1.3, shrinkA=0, shrinkB=0, zorder=3
        )
    )


def aspect(ax):
    return ax.bbox.width / ax.bbox.height


def bead(ax, x, y, r, fill, edge="white", width=0.65):
    ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * aspect(ax), facecolor=fill, edgecolor=edge, lw=width, zorder=4))


def membrane_y(x):
    return 252 + (x - 465) ** 2 / 3100


def membrane(ax, tap_x):
    thickness = 15 * aspect(ax)
    for left, right in [(18, tap_x - 32), (tap_x + 32, 982)]:
        xs = np.arange(left, right + 1, 15)
        ys = membrane_y(xs)
        ax.fill_between(xs, ys - thickness, ys + thickness, color="#E2E8F0", zorder=0)
        for side in (-1, 1):
            ax.plot(xs, ys + side * thickness, color="#CBD5E1", lw=1.6, zorder=1)
            for x, y in zip(xs, ys):
                base = y + side * thickness
                for offset in (-2, 2):
                    ax.plot(
                        [x + offset, x + 2 * offset, x + offset],
                        [base, y + side * thickness / 2, y + side * thickness / 8],
                        color="#AFBECC", lw=0.4, zorder=1,
                    )
                ax.add_patch(Ellipse((x, base), 9, 9 * aspect(ax), fc="#CBD5E1", ec=LIPID, lw=0.4, zorder=1))


def tap(ax, x):
    y = membrane_y(x)
    for side in (-1, 1):
        t = Affine2D().scale(side, aspect(ax)).translate(x, y) + ax.transData
        curve(ax, (16, 42), [
            ((13, 57), (28, 70), (43, 65)), ((61, 61), (62, 45), (54, 28)),
            ((44, 7), (43, -15), (48, -38)), ((56, -65), (31, -75), (22, -54)),
            ((14, -32), (25, -7), (22, 11)), ((21, 26), (15, 32), (16, 42)),
        ], "#64748B", "#475569", transform=t)
        ax.add_patch(Ellipse((37, 54), 25, 10, transform=t, facecolor="#8495A9", edgecolor="none"))
        curve(ax, (38, 47), [((39, 30), (28, 7), (33, -27))], "none", "#A7B6C7", transform=t, close=False, width=1)


def enzyme(ax, x, y, scale):
    t = Affine2D().scale(scale, scale * aspect(ax)).translate(x, y) + ax.transData
    curve(ax, (-106, 32), [
        ((-123, 57), (-103, 87), (-78, 89)), ((-60, 91), (-58, 116), (-24, 111)),
        ((3, 107), (7, 92), (30, 97)), ((72, 107), (113, 68), (106, 31)),
        ((104, 12), (93, -2), (72, -11)), ((49, -20), (24, -5), (9, 7)),
        ((-11, 25), (-27, 35), (-49, 31)), ((-71, 29), (-91, 17), (-106, 32)),
    ], "#2B6CB0", BLUE, transform=t)
    curve(ax, (-95, -50), [
        ((-67, -44), (-41, -49), (-18, -31)), ((1, -18), (2, -1), (20, 2)),
        ((39, 6), (51, -5), (72, 4)), ((82, 7), (96, 16), (104, 19)),
        ((122, -7), (107, -53), (83, -66)), ((67, -77), (52, -67), (43, -84)),
        ((27, -108), (-1, -115), (-28, -100)), ((-54, -87), (-76, -99), (-94, -81)),
        ((-105, -70), (-108, -57), (-95, -50)),
    ], BLUE, "#183F6A", transform=t)
    curve(ax, (-75, 66), [((-46, 67), (-43, 97), (-12, 85))], "none", "#86ABD0", transform=t, width=1.3, close=False)
    curve(ax, (-53, -69), [((-14, -79), (14, -55), (24, -33))], "none", "#527BA7", transform=t, width=1.1, close=False)
    bead(ax, x - 4 * scale, y - 4 * scale * aspect(ax), 9 * scale, "#F3CB79", "#745F3D")


def precursor(ax, points, terminal=ORANGE, radius=12):
    stroke(ax, points, "#728395", 1.4)
    for x, y in points[:-1]:
        bead(ax, x, y, radius, "#B6C6D3", "#627A8D")
    bead(ax, *points[-1], radius + 2, terminal, "#864119")


def hla(ax, x, y, scale, *, first="#698399", anchors=False):
    sy = scale * aspect(ax)
    t = Affine2D().scale(scale, sy).translate(x, y) + ax.transData
    bottom = membrane_y(x) - 41 * aspect(ax)
    curve(ax, (x + 6 * scale, y - 59 * sy), [
        ((x + 36 * scale, y - 92 * sy), (x + 19 * scale, bottom + 30 * sy), (x + 23 * scale, bottom)),
        ((x + 25 * scale, bottom - 16 * sy), (x + 8 * scale, bottom - 18 * sy), (x + 6 * scale, bottom)),
        ((x - 3 * scale, bottom + 28 * sy), (x + 13 * scale, y - 93 * sy), (x - 13 * scale, y - 66 * sy)),
        ((x - 23 * scale, y - 57 * sy), (x - 7 * scale, y - 47 * sy), (x + 6 * scale, y - 59 * sy)),
    ], "#66A69C", TEAL, width=0.85)
    curve(ax, (-32, -32), [
        ((-28, -51), (-19, -77), (-1, -86)), ((13, -95), (41, -79), (50, -60)),
        ((56, -45), (57, -29), (38, -21)), ((16, -11), (-19, -16), (-32, -32)),
    ], "#60A59C", TEAL, transform=t)
    curve(ax, (-62, -22), [
        ((-77, -33), (-72, -57), (-61, -70)), ((-47, -91), (-24, -79), (-18, -61)),
        ((-11, -48), (-23, -26), (-33, -21)), ((-43, -15), (-53, -16), (-62, -22)),
    ], "#769AB9", BLUE, transform=t)
    curve(ax, (-56, -42), [((-55, -54), (-47, -63), (-39, -66))], "none", "#A8BED0", transform=t, width=0.85, close=False)
    curve(ax, (2, -56), [((7, -69), (15, -73), (20, -72))], "none", "#95C4BA", transform=t, width=0.85, close=False)
    curve(ax, (-103, 2), [
        ((-112, 25), (-92, 49), (-68, 44)), ((-39, 36), (-23, 29), (2, 33)),
        ((32, 37), (52, 60), (78, 55)), ((100, 52), (111, 35), (101, 16)),
        ((80, -9), (51, -19), (9, -22)), ((-42, -33), (-89, -21), (-103, 2)),
    ], "#86C1B6", TEAL, transform=t)
    curve(ax, (-90, 25), [((-72, 49), (-48, 21), (-15, 24)), ((20, 25), (55, 55), (76, 46))], "none", "#B9DDD5", transform=t, width=0.85, close=False)
    curve(ax, (-94, 9), [((-60, 23), (-24, -1), (16, 10)), ((51, 15), (70, 36), (96, 32))], "none", "#396D6D", transform=t, width=2, close=False)
    bead_x = np.arange(-80, 81, 20)
    bead_y = np.array([15, 12, 11, 10, 11, 15, 20, 25, 28])
    for i in (1, 8):
        stroke(ax, [(x + bead_x[i] * scale, y + (bead_y[i] - 2) * sy), (x + (bead_x[i] - 3) * scale, y + (bead_y[i] - 18) * sy)], ORANGE, 1.4)
    curve(ax, (-105, 0), [
        ((-77, -10), (-41, -16), (-2, -8)), ((36, -4), (77, 6), (101, 21)),
        ((102, -3), (76, -21), (46, -30)), ((6, -47), (-49, -45), (-86, -29)),
        ((-99, -24), (-109, -15), (-105, 0)),
    ], "#308779", "#11645F", transform=t)
    curve(ax, (-86, -17), [((-36, -39), (11, -28), (51, -17))], "none", "#68A79C", transform=t, width=0.85, close=False)
    for i, (bx, by) in enumerate(zip(bead_x, bead_y)):
        color = first if i == 0 else "#536D83"
        if anchors and i in (1, 8):
            color = ORANGE
        bead(ax, x + bx * scale, y + by * sy, 9 * scale, color, "white", width=0.4)


def shuffle_hist(ax, fit, bins, ylim, *, show_effect=True):
    draws = fit["null"]["beta"]["draws"]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    obs = fit["observed"]["beta"]
    ax.axvspan(lo, hi, ymax=0.75, facecolor=BLUE, alpha=0.10, lw=0)
    ax.hist(draws, bins=bins, color=BAR, edgecolor="white", linewidth=0.35, zorder=2)
    ax.axvline(obs, color=RED, lw=2.0, ymax=0.75, zorder=3)
    ax.set(xlim=(bins[0], bins[-1]), ylim=(0, ylim), xlabel=r"Trimming slope $\beta_D$ under shuffled $w(\mathrm{P1})$", ylabel="Shuffles")
    data_top = 0.75 * ylim
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(0, data_top)
    ax.set_yticks(ticks[ticks <= data_top])
    ax.spines["left"].set_bounds(0, data_top)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.add_patch(Rectangle((0.035, 0.9), 0.045, 0.065, transform=ax.transAxes, facecolor=BLUE, alpha=0.10, lw=0))
    ax.text(0.10, 0.93, "95% null", transform=ax.transAxes, va="center", fontsize=7, color=SLATE)
    value = rf"$\beta_D = {obs:+.3f}$" + "\n" + rf"$p = {fit['null']['beta']['p_right']:.3f}$" if show_effect else "Observed"
    ax.text(0.97, 0.93, value, transform=ax.transAxes, ha="right", va="top", color=RED, fontsize=7.5, linespacing=1.1)


def make_graphical_abstract(results_dir: FilePath, fig_dir: FilePath):
    silac = load_json(results_dir, "h1_silac_ko.json")
    sens = load_json(results_dir, "sensitivity_checks.json")
    fig = plt.figure(figsize=(8.5, 3.5), dpi=300)
    grid = fig.add_gridspec(1, 3, left=0.02, right=0.99, bottom=0.05, top=0.97, wspace=0.08, width_ratios=[105, 86, 110])
    panels = [fig.add_subplot(cell) for cell in grid]
    for panel, title in zip(panels, ["1. ER Trimming & Capture", "2. ERAP2 Permutation Null", "3. Isogenic & Control Slopes"]):
        canvas(panel)
        label(panel, 16, 964, title, align="left", bold=True, size=9, color=BLUE)
    for a, b in zip(panels[:-1], panels[1:]):
        x = (a.get_position().x1 + b.get_position().x0) / 2
        fig.add_artist(Line2D([x, x], [0.06, 0.95], transform=fig.transFigure, color=GRID, lw=0.6))

    scene = panels[0].inset_axes([0, 0.14, 1, 0.75])
    canvas(scene)
    membrane(scene, 146)
    tap(scene, 146)
    enzyme(scene, 439, 672, 1.1)
    precursor(scene, [(128, 160), (136, 199), (142, 239), (146, 281), (149, 323), (154, 366), (166, 410), (186, 449), (211, 491), (242, 531), (280, 569), (317, 606), (352, 638), (388, 658)])
    arrow(scene, (87, 332), (106, 420), bend=-0.15, head=6)
    arrow(scene, (358, 660), (264, 736), color=ORANGE, bend=-0.25)
    bead(scene, 246, 750, 14, ORANGE, "#864119")
    label(scene, 24, 869, "P1 release", bold=True, align="left")
    label(scene, 24, 810, "Arg \u00b7 Ala \u00b7 Lys", size=7.5, align="left")
    label(scene, 22, 962, "ER lumen", color=SLATE, align="left")
    label(scene, 457, 882, "ERAP1 / ERAP2", color=BLUE, bold=True)
    stroke(scene, [(438, 653), (452, 605), (495, 517)], "#907743", 0.65)
    label(scene, 508, 484, "Zn\u00b2\u207a", size=7.2)
    bead(scene, 305, 451, 13, "#64748B", SLATE)
    stroke(scene, [(324, 464), (368, 498)], SLATE, 1)
    stroke(scene, [(359, 509), (377, 488)], SLATE, 1.3)
    label(scene, 314, 396, "Pro retained", size=7.2)
    arrow(scene, (571, 667), (661, 620), color=TEAL, bend=-0.15)
    hla(scene, 806, 534, 1.55, anchors=True)
    label(scene, 812, 888, "HLA-I capture", color=TEAL, bold=True)
    label(scene, 812, 815, "HLA-A*29:02", size=7.5)
    label(scene, 812, 754, "W6/32 IP", size=7.2, color=SLATE)
    for x, end, text in [(706, 713, "P2"), (931, 930, r"P$_\Omega$")]:
        stroke(scene, [(x, 630), (end, 595)], LIPID, 0.6)
        label(scene, x, 660, text, size=7.1)
    label(scene, 675, 387, r"$\beta_2$m", size=7.1, color=BLUE)
    stroke(scene, [(688, 410), (712, 438)], LIPID, 0.6)
    label(scene, 254, 197, "TAP", bold=True, color=SLATE)
    label(scene, 24, 77, "Extended precursor", align="left", size=8)
    stroke(scene, [(132, 110), (128, 137)], LIPID, 0.6)
    panels[0].add_patch(Rectangle((3, 0), 994, 87, fc="#F7F9FB", ec="none"))
    label(panels[0], 500, 43, "6 MS cohorts  |  18 contrasts  |  92 HLA-I alleles", size=7)

    arms = ["A29_rep1", "A29_rep2"]
    fits = [silac["arms"][arm]["unmasked"]["scalefree_shuffle"]["erap2_continuous"] for arm in arms]
    label(panels[1], 535, 889, "HLA-A*29:02 SILAC KO \u00b7 Rep. 1", size=7.5)
    ax_n = panels[1].inset_axes([0.18, 0.42, 0.78, 0.42])
    draws = fits[0]["null"]["beta"]["draws"]
    bins = np.linspace(np.floor(min(draws)), np.ceil(max(draws)), 33)
    shuffle_hist(ax_n, fits[0], bins, np.histogram(draws, bins)[0].max() / 0.72, show_effect=False)
    ax_n.set_xlabel(r"Permuted slope $\beta_D$", fontsize=7.5, labelpad=2)
    ax_n.set_ylabel(f"Shuffles (of {len(draws):,})", fontsize=7.5, labelpad=2)
    ax_n.set_xticks([-2, 0, 2])
    label(panels[1], 28, 247, r"Right-tail $p$", align="left", bold=True, size=7.1)
    for i, (arm, fit) in enumerate(zip(arms, fits)):
        x = (699, 910)[i]
        label(panels[1], x, 247, f"Rep. {i + 1}", bold=True, size=7.1)
        label(panels[1], x, 182, f"{fit['null']['beta']['p_right']:.3f}", size=7.1)
        label(panels[1], x, 103, f"{sens['silac_dk1g8'][arm]['sanzbravo_akmrq_binary']['exact_5residue_p_right']:.5f}", size=7.1)
    stroke(panels[1], [(28, 218), (985, 218)], GRID, 0.6)
    label(panels[1], 28, 182, r"Purified $w(\mathrm{P1})$", align="left", size=7.2)
    label(panels[1], 28, 103, "Sanz-Bravo cellular\n{A,K,M,R,Q}", align="left", size=7)
    ranks = silac["arms"][arms[0]]["per_residue"]["by_residue"]
    label(panels[1], 510, 15, f"Arg (#{ranks['R']['rank_by_mean']}) & Ala (#{ranks['A']['rank_by_mean']}) enriched", size=7.2, color=BLUE)

    pf = load_json(results_dir, "pf_transduction.json")["contrasts"]["mock_over_erap2"]["h1_form_allele_fe"]
    allo = load_json(results_dir, "h5_a375.json")["fits"]["validated_alleles_unmasked_allele_fe"]
    hap = load_json(results_dir, "h7_hap1.json")["fits"]["pooled"]
    clone = load_json(results_dir, "h1_b51_ko.json")["clone_control"]["all_ligands"]
    donor = load_json(results_dir, "gm_erap2.json")["fits"]["erap2_class_unmasked"]
    rows = []
    for ip, arm in [("A29", "A29_rep1"), ("W6/32", "W632_rep1")]:
        fit = silac["arms"][arm]["unmasked"]["erap2_continuous"]
        rows.append((f"ERAP2 KO ({ip} IP)", fit["beta_D"], fit["se"][fit["names"].index("D")], BLUE, "o"))
    rows.extend([
        ("ERAP2 gain (PF97387)", pf["beta_D"], pf["se_D"], BLUE, "o"),
        ("ERAP1 allo. (A-375)", allo["beta_D_star"], allo["se_D_star"], BLUE, "o"),
        ("ERAP1 KO (HAP1)", hap["beta_D"], hap["se_D"], BLUE, "o"),
        ("Double-KO clone pair", clone["beta_D"], clone["se_D"], "#D97706", "s"),
        ("Cross-donor ERAP2", donor["beta_D"], donor["se_D"], "#C0392B", "D"),
    ])
    ax_f = panels[2].inset_axes([0.5, 0.22, 0.48, 0.6])
    ax_f.set_ylim(-0.5, len(rows) - 0.5)
    ax_f.set_yticks(range(len(rows)))
    ax_f.set_yticklabels([row[0] for row in reversed(rows)], fontsize=7.1)
    ax_f.axvline(0, color=LIPID, lw=0.9, ls="--")
    ax_f.grid(axis="y", color=GRID, lw=0.55)
    for i, (_, beta, se, color, marker) in enumerate(reversed(rows)):
        ax_f.errorbar(beta, i, xerr=1.96 * se, fmt=marker, color=color, lw=1.2, ms=4, capsize=2)
    ax_f.spines[["top", "right", "left"]].set_visible(False)
    ax_f.tick_params(axis="y", length=0, pad=4)
    ax_f.tick_params(axis="x", length=3)
    ax_f.set_xticks([-1, 0, 1])
    ax_f.set_xlabel(r"Trimming slope $\beta_D$", labelpad=4)
    label(panels[2], 30, 891, "Perturbation", align="left", size=7.5, color=SLATE)
    label(panels[2], 740, 891, "95% HC1 CI", size=7.5, color=SLATE)

    export(fig, fig_dir, "graphical_abstract")


if __name__ == "__main__":
    make_graphical_abstract(resolve_results_dir(), resolve_fig_dir())

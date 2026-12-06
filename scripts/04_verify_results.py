#!/usr/bin/env python3
"""Verify all generated result JSONs, summary CSVs, and publication figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import resolve_fig_dir, resolve_results_dir  # noqa: E402

REQUIRED_RESULTS = [
    "ligand_features.tsv.gz",
    "allele_features.tsv",
    "feature_nulls.json",
    "h1_silac_ko.json",
    "h1_b51_ko.json",
    "h5_a375.json",
    "h7_hap1.json",
    "pf_transduction.json",
    "b27_haplotypes.json",
    "gm_erap2.json",
    "assignment_validation.json",
    "h2_allele_level.json",
    "h6_spanning.json",
    "table_all_contrasts_summary.csv",
    "table2_residue_permutations.csv",
    "table_aranha2026_validation.csv",
    "table_b51_submotif_decomposition.csv",
]

REQUIRED_FIGURES = [
    "graphical_abstract.pdf",
    "fig1_shuffle.pdf",
    "fig2_residues.pdf",
    "fig2_direction.pdf",
    "fig4_deconvolution.pdf",
    "fig6_external_submotif.pdf",
    "fig5_spanning.pdf",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=None)
    args = parser.parse_args()

    results_dir = resolve_results_dir(args.results_dir)
    fig_dir = resolve_fig_dir(args.fig_dir)

    gate_file = "sensitivity_checks.json" if (results_dir / "sensitivity_checks.json").exists() else "astra_gate_sensitivities.json"
    missing_res = [f for f in [*REQUIRED_RESULTS, gate_file] if not (results_dir / f).exists()]
    missing_fig = [f for f in REQUIRED_FIGURES if not (fig_dir / f).exists()]
    assert not missing_res, f"Missing results files: {missing_res}"
    assert not missing_fig, f"Missing figure/table files: {missing_fig}"

    silac = json.loads((results_dir / "h1_silac_ko.json").read_text())
    b51 = json.loads((results_dir / "h1_b51_ko.json").read_text())
    a375 = json.loads((results_dir / "h5_a375.json").read_text())
    hap1 = json.loads((results_dir / "h7_hap1.json").read_text())
    pf = json.loads((results_dir / "pf_transduction.json").read_text())
    av = json.loads((results_dir / "assignment_validation.json").read_text())
    h2 = json.loads((results_dir / "h2_allele_level.json").read_text())
    h6 = json.loads((results_dir / "h6_spanning.json").read_text())
    nulls = json.loads((results_dir / "feature_nulls.json").read_text())
    sens = json.loads((results_dir / gate_file).read_text())

    # Key quantitative invariants verified across all result JSONs
    assert abs(silac["arms"]["A29_rep1"]["unmasked"]["erap2_continuous"]["beta_D"] - 1.165) < 0.005
    assert abs(silac["arms"]["A29_rep2"]["unmasked"]["erap2_continuous"]["beta_D"] - 1.202) < 0.005
    assert silac["arms"]["A29_rep1"]["unmasked"]["scalefree_shuffle"]["erap2_continuous"]["null"]["beta"]["p_right"] < 0.01
    assert silac["arms"]["A29_rep1"]["per_residue"]["by_residue"]["A"]["rank_by_mean"] == 2
    assert silac["arms"]["A29_rep1"]["per_residue"]["by_residue"]["A"]["rank_by_median"] == 1
    assert abs(b51["contrasts"]["ERAP1_KO"]["unmasked"]["beta_D"] - (-0.327)) < 0.005
    assert abs(b51["contrasts"]["ERAP2_KO"]["unmasked"]["beta_D"] - 0.195) < 0.005
    assert abs(b51["clone_control"]["all_ligands"]["beta_D"] - 0.359) < 0.005
    assert abs(a375["fits"]["validated_alleles_unmasked_allele_fe"]["beta_D_star"] - 0.858) < 0.005
    assert abs(hap1["fits"]["pooled"]["beta_D"] - 0.470) < 0.005
    assert abs(hap1["b2m_exclusion"]["pooled"]["beta_D"] - 0.439) < 0.01
    assert hap1["b2m_exclusion"]["n_b2m_ko_overlap"] == 403
    assert abs(pf["contrasts"]["mock_over_erap2"]["h1_form_allele_fe"]["beta_D"] - 0.215) < 0.005
    assert abs(av["KO_donor"]["regimes"]["equal"]["alleles"]["HLA-C*03:04"]["recall_median"] - 0.067) < 0.01
    assert abs(av["HAP1"]["regimes"]["equal"]["alleles"]["HLA-C*03:04"]["recall_median"] - 0.810) < 0.01
    assert abs(h2["systems"]["KO_donor_W632_rep1_ERAP2"]["endpoint_R_median_abs_y"]["rho"] - 0.800) < 0.005
    assert abs(h6["exact_permutation_p_one_sided"] - 0.114) < 0.005
    assert nulls["erap1"]["depth_floor_n"] == 687
    assert sens["reference_and_a375_denominators"]["ref_distinct_sequences"] == 130606

    print("ALL VERIFICATION CHECKS PASSED (18 contrasts, deconvolution, allele-level, spanning, sensitivities).")


if __name__ == "__main__":
    main()

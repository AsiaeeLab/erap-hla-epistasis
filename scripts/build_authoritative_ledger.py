#!/usr/bin/env python3
"""Build the single authoritative Audit-R1 ledger from captured design matrices,
reconciling seed/tail/rounding drifts and adding incremental R2, partial R2,
residualized design information D' M_Z D, Weibull type-6 allele-score verification,
Aranha 2026 validation, B*51:01 submotif decomposition, Tobit sensitivity, and
one-term-at-a-time sensitivities.
"""
from __future__ import annotations

import csv
import json
import os
from revision_capture import load_capture
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import features as F  # noqa: E402
import erap_stats as ES  # noqa: E402

CAP = Path(os.environ.get("ERAP_CAPTURE_DIR", "") or (REPO / "data" / "revision_designs" / "capture"))
OUT = Path(os.environ.get("ERAP_OUT_DIR", "") or (REPO / "results"))


def pick(recs, **cond):
    """Select the single captured design matching all label/attribute conditions."""
    hits = []
    for r in recs:
        ok = True
        for k, v in cond.items():
            if k in ("n", "seed"):
                if r[k] != v:
                    ok = False
                    break
            elif r["labels"].get(k) != v:
                ok = False
                break
        if ok:
            hits.append(r)
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 match for {cond}, got {len(hits)}")
    return hits[0]


def row_from_capture(cohort: str, contrast: str, encoding: str, rec: dict) -> dict:
    y = rec["y"]
    D = np.array([rec["wmap"][p] for p in rec["p1"]], dtype=float)
    Z = rec["others"]
    info = ES.fit_with_information(y, D, Z)
    res = rec["result"]
    null = res["null"]
    return {
        "cohort": cohort,
        "contrast": contrast,
        "encoding": encoding,
        "n": info["n"],
        "beta_D": info["beta_D"],
        "se_D": info["se_D"],
        "t_D": info["t_D"],
        "p_wald_two_sided": info["p_wald_two_sided"],
        "r2_full": info["r2_full"],
        "r2_without_D": info["r2_without_D"],
        "delta_r2": info["delta_r2"],
        "partial_r2": info["partial_r2"],
        "sd_D": info["sd_D"],
        "sd_D_residualized": info["sd_D_residualized"],
        "info_DtMzD": info["info_DtMzD"],
        "info_ratio_res_to_marg": info["info_ratio_residual_to_marginal"],
        "spread_ratio": res["sd_D_observed"] / res["sd_D_permuted_median"],
        "perm_p_right": null["beta"]["p_right"],
        "perm_p_two_sided": null["beta"]["p_two_sided_abs"],
        "perm_p_t_right": null["t"]["p_right"],
        "perm_p_t_two_sided": null["t"]["p_two_sided_abs"],
        "perm_p_bsd_right": null["beta_sd"]["p_right"],
        "perm_p_bsd_two_sided": null["beta_sd"]["p_two_sided_abs"],
        "seed": rec["seed"],
    }


def write_table2(primary, silac_subsets, aranha, b51, hap1, pf):
    """The 30 fitted designs in manuscript Table 2, in printed order."""
    rows = {(r["contrast"], r["encoding"]): r for r in primary + silac_subsets}
    ec, e2, e1 = "erap2_class", "erap2_continuous", "erap1_continuous"
    order = []
    for ip in ("A29", "W632"):
        for arm in (f"{ip}_rep1", f"{ip}_rep2"):
            order.extend([(arm, ec), (arm, e2)])
        order.extend([(f"{ip}_rep{i}_FE", e2) for i in (1, 2)])
        if ip == "A29":
            order.extend([(f"A29_rep{i}_A2902_only", e2) for i in (1, 2)])
    for cohort, contrast, enc, rec in [
        ("Guasp_B5101", "ERAP2_KO", e2, pick(b51, n=1382, e=e2)),
        ("Shapiro_HAP1", "HLA-B*40:01", e1, pick(hap1, label="HLA-B*40:01")),
        ("SanzBravo_PF97387", "mock_over_erap2", e2, pick(pf, label="mock_over_erap2", with_allele_fe=True, enc=e2)),
    ]:
        rows[contrast, enc] = row_from_capture(cohort, contrast, enc, rec)
    for state, values in aranha["states"].items():
        f = values["fits"]["pooled_allele_fe"]
        rows[state, e1] = dict(cohort="Aranha_HAP1", contrast=state, encoding=e1,
                               n=f["n"], delta_r2=f["delta_r2"], spread_ratio=f["spread_ratio"],
                               perm_p_right=f["perm"]["beta"]["p_right"],
                               perm_p_t_right=f["perm"]["t"]["p_right"],
                               perm_p_bsd_right=f["perm"]["beta_sd"]["p_right"])
    order += [("A29_rep1_erap1_neg_ctrl", e1), ("ERAP2_KO", ec), ("ERAP2_KO", e2), ("ERAP1_KO", e1),
              ("DOUBLE_KO_c1", "max"), ("DOUBLE_KO_c19", "max"), ("allotype10_vs_2_FE", e1),
              ("ERAP1_KO_FE", e1), ("HLA-B*40:01", e1), ("UNT", e1), ("IFNG", e1),
              ("mock_over_erap2", ec), ("mock_over_erap2", e2), ("hap10_over_hap2", e1),
              ("GM19397_vs_GM19452", ec), ("DOUBLE_KO_c1_vs_c19", "max")]
    fields = ("cohort", "contrast", "encoding", "n", "delta_r2", "perm_p_right",
              "perm_p_t_right", "perm_p_bsd_right", "spread_ratio")
    with (OUT / "table2_residue_permutations.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows[key] for key in order)


def verify_allele_features_type6() -> dict:
    """Verify 92-allele T_ERAP1 and T_ERAP2 reproduce to < 4e-16 under Hyndman-Fan type-6 quartiles."""
    path = Path(os.environ.get("RESULTS_DIR", REPO / "results")) / "allele_features.tsv"
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    pi1 = np.array([float(r["pi_erap1"]) for r in rows])
    pi2 = np.array([float(r["pi_erap2_class"]) for r in rows])
    lam = np.array([float(r["lambda"]) for r in rows])
    rho = np.array([float(r["rho"]) for r in rows])
    t1_ref = np.array([float(r["T_erap1"]) for r in rows])
    t2_ref = np.array([float(r["T_erap2"]) for r in rows])
    t1_calc = (ES.robust_z_type6(pi1) + ES.robust_z_type6(lam) - ES.robust_z_type6(rho)) / 3.0
    t2_calc = (ES.robust_z_type6(pi2) + ES.robust_z_type6(lam) - ES.robust_z_type6(rho)) / 3.0
    return {
        "n_alleles": len(rows),
        "quartile_convention": "Hyndman-Fan type 6 (Weibull, Python statistics.quantiles)",
        "max_abs_err_T_erap1": float(np.max(np.abs(t1_calc - t1_ref))),
        "max_abs_err_T_erap2": float(np.max(np.abs(t2_calc - t2_ref))),
    }


def main():
    silac = load_capture(CAP / "analyze_silac_ko.capture.pkl")
    b51 = load_capture(CAP / "analyze_b51_ko.capture.pkl")
    a375 = load_capture(CAP / "analyze_a375_allotype.capture.pkl")
    hap1 = load_capture(CAP / "analyze_hap1_h7.capture.pkl")
    pf = load_capture(CAP / "analyze_pf_transduction.capture.pkl")
    b27 = load_capture(CAP / "analyze_b27_haplotypes.capture.pkl")
    gm = load_capture(CAP / "analyze_gm_erap2.capture.pkl")

    ledger = []
    for arm in ("A29_rep1", "A29_rep2", "W632_rep1", "W632_rep2"):
        for enc in ("erap2_continuous", "erap2_class"):
            rec = pick(silac, arm=arm, mask_name="unmasked", enc=enc)
            ledger.append(row_from_capture("Venema_SILAC", arm, enc, rec))

    # Guasp B*51:01 (unmasked)
    ledger.append(row_from_capture("Guasp_B5101", "ERAP1_KO", "erap1_continuous",
                                   pick(b51, group="ERAP1_KO", n=1317, e="erap1_continuous")))
    ledger.append(row_from_capture("Guasp_B5101", "ERAP2_KO", "erap2_class",
                                   pick(b51, group="ERAP2_KO", n=1382, e="erap2_class")))
    ledger.append(row_from_capture("Guasp_B5101", "DOUBLE_KO_c1", "max",
                                   pick(b51, group="DOUBLE_KO_c1", n=1085, e="max")))
    ledger.append(row_from_capture("Guasp_B5101", "DOUBLE_KO_c19", "max",
                                   pick(b51, group="DOUBLE_KO_c19", n=1138, e="max")))
    ledger.append(row_from_capture("Guasp_B5101", "DOUBLE_KO_c1_vs_c19", "max",
                                   pick(b51, e="max", n=1406)))

    # A-375 (validated alleles + allele FE, n=1494)
    ledger.append(row_from_capture("Nikopaschou_A375", "allotype10_vs_2_FE", "erap1_continuous",
                                   pick(a375, with_allele_fe=True, n=1494)))

    # HAP1 Shapiro (pooled assigned + allele FE, n=6260)
    ledger.append(row_from_capture("Shapiro_HAP1", "ERAP1_KO_FE", "erap1_continuous",
                                   pick(hap1, label="pooled", n=6260)))

    # PF97387 (mock & untransduced over erap2, h1_form_allele_fe)
    ledger.append(row_from_capture("SanzBravo_PF97387", "mock_over_erap2", "erap2_class",
                                   pick(pf, label="mock_over_erap2", with_allele_fe=True, enc="erap2_class", n=2911)))
    ledger.append(row_from_capture("SanzBravo_PF97387", "untransduced_over_erap2", "erap2_class",
                                   pick(pf, label="untransduced_over_erap2", with_allele_fe=True, enc="erap2_class", n=1514)))

    # B27 haplotypes (all_ligands_unmasked: idx 0, 3, 6, 9)
    for lbl in ("hap10_over_hap2", "hap3_over_hap2", "hap8_over_hap2", "batch_floor_p50_new_over_old"):
        hits = [r for r in b27 if r["labels"].get("label") == lbl]
        ledger.append(row_from_capture("SanzBravo_B27", lbl, "erap1_continuous", hits[0]))

    # GM donor pair (erap2_class unmasked: idx 0)
    ledger.append(row_from_capture("SanzBravo_GM", "GM19397_vs_GM19452", "erap2_class",
                                   pick(gm, enc="erap2_class", seed_offset=0)))

    # Also compute SILAC FE / A29-only rows & Aranha 2026 rows for extended table
    silac_sub = []
    for arm in ("A29_rep1", "A29_rep2", "W632_rep1", "W632_rep2"):
        fe = pick(silac, arm=arm, label="assigned_validated_allele_fe", enc="erap2_continuous")
        row = row_from_capture("Venema_SILAC", f"{arm}_FE", "erap2_continuous", fe)
        row["n_basic_p1"] = sum(aa in ("R", "K") for aa in fe["p1"])
        silac_sub.append(row)
        if arm.startswith("A29"):
            silac_sub.append(row_from_capture("Venema_SILAC", f"{arm}_A2902_only", "erap2_continuous",
                                              pick(silac, arm=arm, label="A2902_only", enc="erap2_continuous")))
    silac_sub.append(row_from_capture("Venema_SILAC", "A29_rep1_erap1_neg_ctrl", "erap1_continuous",
                                      pick(silac, arm="A29_rep1", mask_name="unmasked", enc="erap1_continuous")))

    # Write table_all_contrasts_summary.csv
    cols = list(ledger[0].keys())
    with open(OUT / "table_all_contrasts_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(ledger)

    # Write extended summary including SILAC subsets + Aranha 2026
    aranha = json.load(open(OUT / "aranha2026_validation.json"))
    write_table2(ledger, silac_sub, aranha, b51, hap1, pf)
    aranha_rows = []
    for st in ("UNT", "IFNG"):
        state = aranha["states"][st]
        for stratum, fits in {"all_lengths": state["fits"], **state["stratified_fits"]}.items():
            for k, f in fits.items():
                interaction = state["B4001_length_interaction_HC1"] if (stratum, k) == ("non9mer", "HLA-B*40:01") else {}
                transfer = state["fixed_coefficient_transfer"] if (stratum, k) == ("all_lengths", "pooled_allele_fe") else {}
                if "beta_D" not in f:
                    continue
                aranha_rows.append({
                    "state": st,
                    "subset": k, "stratum": stratum,
                    "permutation_seed": f["permutation_seed"], "n_shuffle_residues": f["n_shuffle_residues"],
                    "B4001_non9_minus_9": interaction.get("delta", ""),
                    "B4001_interaction_se_HC1": interaction.get("se", ""),
                    "B4001_interaction_p_HC1": interaction.get("p_two_sided", ""),
                    "fixed_shapiro_beta_D": transfer.get("shapiro_beta_D", ""),
                    "fixed_beta_delta_r2": transfer.get("fixed_beta_delta_r2", ""),
                    "n": f["n"],
                    "beta_D": f["beta_D"],
                    "se_D": f["se_D"],
                    "t_D": f["t_D"],
                    "r2_full": f["r2_full"],
                    "r2_without_D": f["r2_without_D"],
                    "delta_r2": f["delta_r2"],
                    "partial_r2": f["partial_r2"],
                    "sd_D": f["sd_D"],
                    "sd_D_residualized": f["sd_D_residualized"],
                    "info_DtMzD": f["info_DtMzD"],
                    "spread_ratio": f["spread_ratio"],
                    "beta_G_star": f["beta_G_star"],
                    "se_G_star": f["se_G_star"],
                    "perm_p_right": f["perm"]["beta"]["p_right"],
                    "perm_p_two_sided": f["perm"]["beta"]["p_two_sided_abs"],
                    "perm_p_t_right": f["perm"]["t"]["p_right"],
                    "perm_p_bsd_right": f["perm"]["beta_sd"]["p_right"],
                })
    with open(OUT / "table_aranha2026_validation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(aranha_rows[0].keys()))
        w.writeheader()
        w.writerows(aranha_rows)

    # B51 submotif CSV
    b51_sub = json.load(open(OUT / "b51_submotif_and_sensitivities.json"))["b51_submotif"]
    b51_rows = []
    for cname, d in b51_sub["contrasts"].items():
        for sm_n, v in d.items():
            if "beta_D" not in v:
                continue
            b51_rows.append({
                "contrast": cname, "submotif": sm_n, "n": v["n"],
                "fraction": v["fraction_of_contrast"], "beta_D": v["beta_D"], "se_D": v["se_D"],
                "delta_r2": v["delta_r2"], "partial_r2": v["partial_r2"],
                "sd_D": v["sd_D"], "info_DtMzD": v["info_DtMzD"],
                "mean_y": v["mean_y"], "mean_D": v["mean_D"],
            })
    # Keep distinct units on distinct records. A regression n is a common count;
    # a decomposition uses separate KO and reference denominators.
    for row in b51_rows:
        row["statistic"] = "regression"
        row["population"] = "regression_common"
    for population, data in b51_sub["erap1_intensity_cohorts"].items():
        result = data["intensity_weighted_mean_D"]
        for motif in ("All", "Pro2", "Ala2", "Other"):
            values = result if motif == "All" else result["by_group"][motif]
            b51_rows.append({
                "contrast": "ERAP1_KO_vs_WT_erap1_continuous", "submotif": motif,
                "statistic": "intensity_weighted_decomposition", "population": population,
                "n_ko_cohort": data["n_ko"], "n_reference_cohort": data["n_ref"],
                "total": result["total"] if motif == "All" else values["within"] + values["composition"],
                "composition": values["composition"], "within": values["within"],
                "share_ko": values.get("share_a", ""), "share_reference": values.get("share_b", ""),
                "mean_D_ko": values.get("mean_a", ""), "mean_D_reference": values.get("mean_b", ""),
            })
    with open(OUT / "table_b51_submotif_decomposition.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for row in b51_rows for k in row)))
        w.writeheader()
        w.writerows(b51_rows)

    # Master authoritative_ledger.json
    resolved = OUT / "b27_resolved_g_sensitivity.json"
    if not resolved.exists():
        resolved = REPO / "results" / resolved.name
    master = {
        "primary_22_contrasts": ledger,
        "silac_subsets": silac_sub,
        "aranha2026_validation": aranha,
        "b51_submotif_and_sensitivities": json.load(open(OUT / "b51_submotif_and_sensitivities.json")),
        "silac_tobit_and_dedup": json.load(open(OUT / "silac_tobit_and_dedup.json")),
        "b27_resolved_g_sensitivity": json.loads(resolved.read_text()),
        "allele_features_type6_check": verify_allele_features_type6(),
    }
    with open(OUT / "authoritative_ledger.json", "w") as fh:
        json.dump(master, fh, indent=2)

    print("wrote table_all_contrasts_summary.csv (", len(ledger), "rows )")
    print("type-6 quartile check:", master["allele_features_type6_check"])
    for r in ledger:
        if r["cohort"] in ("Guasp_B5101", "SanzBravo_B27") or r["contrast"].startswith("A29"):
            print(f"  {r['cohort']:16s} {r['contrast']:28s} {r['encoding']:16s} "
                  f"b={r['beta_D']:+.4f} dR2={r['delta_r2']:.4f} pR2={r['partial_r2']:.4f} "
                  f"info={r['info_DtMzD']:.1f} pR={r['perm_p_right']:.4f} p2={r['perm_p_two_sided']:.4f}")


if __name__ == "__main__":
    main()

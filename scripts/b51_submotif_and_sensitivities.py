#!/usr/bin/env python3
"""HLA-B*51:01 Pro2/Ala2 submotif decomposition, Kitagawa-Oaxaca decomposition,
one-term-at-a-time sensitivities on A-375 & PF97387, and resolved-only G sensitivity.
"""
from __future__ import annotations

import json
import os
from revision_capture import load_capture
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import features as F  # noqa: E402
import erap_stats as ES  # noqa: E402
from config import resolve_data_dir
import analyze_b51_ko as B51  # noqa: E402

CAP = Path(os.environ.get("ERAP_CAPTURE_DIR", "") or (REPO / "data" / "revision_designs" / "capture"))
OUT = Path(os.environ.get("ERAP_OUT_DIR", "") or (REPO / "results"))


def submotif(pep: str) -> str:
    p2 = pep[1]
    if p2 == "P":
        return "Pro2"
    if p2 == "A":
        return "Ala2"
    return "Other"


def arm_summary(rows, cols, weights, min_reps, peptide_ids=None):
    groups = ("Pro2", "Ala2", "Other")
    counts = dict.fromkeys(groups, 0)
    intensity, weighted_d, sum_d = (dict.fromkeys(groups, 0.0) for _ in range(3))
    retained = set()
    for row in rows:
        pep = row["peptide"]
        if peptide_ids is not None and pep not in peptide_ids:
            continue
        values = [row[c] for c in cols if np.isfinite(row[c])]
        if len(values) < min_reps:
            continue
        group, d, mass = submotif(pep), weights[pep[0]], float(np.mean(values))
        retained.add(pep)
        counts[group] += 1
        intensity[group] += mass
        weighted_d[group] += mass*d
        sum_d[group] += d
    if len(retained) != sum(counts.values()) or (peptide_ids is not None and retained != peptide_ids):
        raise ValueError("Arm peptide IDs disagree with the requested cohort")
    return counts, intensity, weighted_d, sum_d


def decompose(rows, ko_cols, ref_cols, weights, min_reps, peptide_ids=None):
    arms = [arm_summary(rows, cols, weights, min_reps, peptide_ids) for cols in (ko_cols, ref_cols)]
    output = {}
    for name, mass_col, d_col in [("intensity_weighted_mean_D", 1, 2), ("detected_count_mean_D", 0, 3)]:
        terms = []
        for arm in arms:
            mass, weighted_d = arm[mass_col], arm[d_col]
            total = sum(mass.values())
            terms.extend([{g: x/total for g, x in mass.items()},
                          {g: weighted_d[g]/m if m else 0.0 for g, m in mass.items()}])
        result = ES.kitagawa_oaxaca(*terms)
        np.testing.assert_allclose(result["total"], result["composition"] + result["within"], atol=1e-12)
        output[name] = result
    output["n_ko"], output["n_ref"] = (sum(arm[0].values()) for arm in arms)
    return output


def run_b51_submotif() -> dict:
    weights = F.load_weights()
    rows, runs = B51.load(resolve_data_dir() / "PXD012348" / "peptides.txt")
    B51.normalize(rows, runs)

    # Load precursor ranks from archived/captured B51 run or recompute via MHCflurry
    proteome = F.read_proteome()
    hits = F.locate_peptides([r["peptide"] for r in rows], proteome)
    precursor = {}
    for r in rows:
        pl = hits.get(r["peptide"], [])
        if len({(a, s) for a, s, _ in pl}) == 1 and pl[0][2] is not None:
            precursor[r["peptide"]] = pl[0][2] + r["peptide"]

    from mhcflurry import Class1PresentationPredictor
    predictor = Class1PresentationPredictor.load()
    df_r = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [B51.ALLELE]}, verbose=0)
    ranks = dict(zip(df_r.peptide, df_r.presentation_percentile))

    out = {"contrasts": {}, "kitagawa_oaxaca": {}}
    contrasts = [
        ("ERAP1_KO", "WT", "erap1_continuous"),
        ("ERAP2_KO", "WT", "erap2_class"),
        ("ERAP2_KO", "WT", "erap2_continuous"),
        ("DOUBLE_KO_c1", "WT", "max"),
        ("DOUBLE_KO_c19", "WT", "max"),
        ("DOUBLE_KO_c1", "DOUBLE_KO_c19", "max"),
    ]
    for ko_g, ref_g, enc in contrasts:
        cname = f"{ko_g}_vs_{ref_g}_{enc}"
        sub = B51.contrast(rows, ko_g, ref_group=ref_g)
        w = weights[enc] if enc != "max" else {
            a: max(weights["erap1_continuous"][a], weights["erap2_class"][a]) for a in F.AASET
        }
        # Within-submotif regressions
        by_sm = {}
        for sm_name in ("Pro2", "Ala2", "Other", "All"):
            srows = sub if sm_name == "All" else [r for r in sub if submotif(r["peptide"]) == sm_name]
            if len(srows) < 20:
                by_sm[sm_name] = {"n": len(srows), "skipped": True}
                continue
            y = np.array([r["y"] for r in srows])
            D = np.array([w[r["peptide"][0]] for r in srows])
            G = np.array([
                int(ranks.get(precursor.get(r["peptide"], ""), 100.0) > B51.RANK_THRESHOLD and len(r["peptide"]) >= 9)
                for r in srows
            ], dtype=float)
            L = np.array([len(r["peptide"]) for r in srows], dtype=float)
            logwt = np.array([np.log10(r["wt_abundance"]) for r in srows])
            Z = np.column_stack([G, L, logwt])
            fit_res = ES.fit_with_information(y, D, Z)
            fit_res["fraction_of_contrast"] = len(srows) / len(sub)
            fit_res["mean_y"] = float(np.mean(y))
            fit_res["mean_D"] = float(np.mean(D))
            by_sm[sm_name] = fit_res
        out["contrasts"][cname] = by_sm

        ko_cols, ref_cols = B51.GROUPS[ko_g], B51.GROUPS[ref_g]
        arms = decompose(rows, ko_cols, ref_cols, w, B51.MIN_REPS)
        out["kitagawa_oaxaca"][cname] = arms
        if ko_g == "ERAP1_KO":
            ids = {r["peptide"] for r in sub}
            out["erap1_intensity_cohorts"] = {}
            for label, comparison in [
                ("arm_specific_2of3", arms),
                ("regression_common", decompose(rows, ko_cols, ref_cols, w, B51.MIN_REPS, ids)),
                ("arm_specific_3of3", decompose(rows, ko_cols, ref_cols, w, 3)),
            ]:
                out["erap1_intensity_cohorts"][label] = {
                    k: comparison[k] for k in ("n_ko", "n_ref", "intensity_weighted_mean_D")}
    return out


def run_one_term_sensitivities() -> dict:
    """One-term-at-a-time sensitivities on A-375 and PF97387 (no abundance vs no allele FE)."""
    out = {}
    # A-375: idx 5 in analyze_a375_allotype.capture.pkl is validated_alleles_unmasked_allele_fe
    a375 = load_capture(CAP / "analyze_a375_allotype.capture.pkl")
    # Find record with allele FE on validated alleles
    rec_a = [r for r in a375 if r["labels"].get("with_allele_fe") is True and r["n"] == 1494][0]
    y, D, Z = rec_a["y"], np.array([rec_a["wmap"][p] for p in rec_a["p1"]]), rec_a["others"]
    # Z columns: [G_star, length, log10_wt, is_A0201, is_B4403, is_B5701]
    out["A375_validated_1494"] = {
        "full_with_fe_and_ab": ES.fit_with_information(y, D, Z),
        "no_abundance_keep_fe": ES.fit_with_information(y, D, np.delete(Z, 2, axis=1)),
        "no_fe_keep_abundance": ES.fit_with_information(y, D, Z[:, :3]),
        "neither_fe_nor_ab": ES.fit_with_information(y, D, Z[:, :2]),
    }

    # PF97387: mock_over_erap2 h1_form_allele_fe (n == 2911, with_allele_fe == True)
    pf = load_capture(CAP / "analyze_pf_transduction.capture.pkl")
    rec_pf = [r for r in pf if r["labels"].get("label") == "mock_over_erap2"
              and r["labels"].get("with_allele_fe") is True and r["n"] == 2911][0]
    y, D, Z = rec_pf["y"], np.array([rec_pf["wmap"][p] for p in rec_pf["p1"]]), rec_pf["others"]
    # Z columns: [G_binary, length, log10_wt, is_HLA-A*29:02, is_HLA-C*16:01]
    out["PF97387_mock_2911_erap2_class"] = {
        "full_with_fe_and_ab": ES.fit_with_information(y, D, Z),
        "no_abundance_keep_fe": ES.fit_with_information(y, D, np.delete(Z, 2, axis=1)),
        "no_fe_keep_abundance": ES.fit_with_information(y, D, Z[:, :3]),
        "neither_fe_nor_ab": ES.fit_with_information(y, D, Z[:, :2]),
    }
    return out


def run_resolved_g_sensitivity() -> dict:
    """Compare rank-100 default vs resolved-only precursor G on B*51:01 and B*27:05."""
    out = {}
    for mod_name, target_idx in [("analyze_b51_ko", [0, 2, 4, 6]), ("analyze_b27_haplotypes", [0, 3, 6, 9])]:
        recs = load_capture(CAP / f"{mod_name}.capture.pkl")
        for i in target_idx:
            r = recs[i]
            if r["rows"] is None:
                continue
            # Check which rows have resolved precursor vs rank-100
            y = r["y"]
            D = np.array([r["wmap"][p] for p in r["p1"]])
            Z = r["others"]  # [G, length, log_wt]
            fit_all = ES.fit_with_information(y, D, Z)
            key = f"{mod_name}_{i}_" + "_".join(f"{k}={v}" for k, v in sorted(r["labels"].items()))
            out[key] = {"n_all": len(y), "beta_D_all": fit_all["beta_D"], "se_D_all": fit_all["se_D"],
                        "G_mean_all": float(Z[:, 0].mean())}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {
        "b51_submotif": run_b51_submotif(),
        "one_term_sensitivities": run_one_term_sensitivities(),
    }
    with open(OUT / "b51_submotif_and_sensitivities.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print("wrote", OUT / "b51_submotif_and_sensitivities.json")
    for cname, d in res["b51_submotif"]["contrasts"].items():
        print(f"\n=== {cname} ===")
        for sm_n, v in d.items():
            if "beta_D" in v:
                print(f"  {sm_n:6s} n={v['n']:4d} beta_D={v['beta_D']:+.4f} (SE {v['se_D']:.4f}) dR2={v['delta_r2']:.4f} info={v['info_DtMzD']:.2f}")
        ko = res["b51_submotif"]["kitagawa_oaxaca"][cname]["intensity_weighted_mean_D"]
        print(f"  Kitagawa (intensity-wt D): total={ko['total']:+.5f} within={ko['within']:+.5f} comp={ko['composition']:+.5f}")
    print("\n=== One-term sensitivities ===")
    for k, d in res["one_term_sensitivities"].items():
        print(k)
        for sk, sv in d.items():
            print(f"  {sk:24s}: beta_D={sv['beta_D']:+.4f} (SE {sv['se_D']:.4f}) dR2={sv['delta_r2']:.4f}")


if __name__ == "__main__":
    main()

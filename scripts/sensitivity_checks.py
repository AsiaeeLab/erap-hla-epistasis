#!/usr/bin/env python3
"""Sensitivity checks: Sanz-Bravo 5-residue {A,K,M,R,Q}, both-channel SILAC, R/K denominators, and B2M exclusion."""

from __future__ import annotations

import csv
import gzip
import json
import os
import random
import sys
from itertools import combinations
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_silac_ko as ASK  # noqa: E402
import features as F  # noqa: E402
import shuffle as SH  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402


def run(data_dir: Path, results_dir: Path) -> Path:
    weights = F.load_weights()
    proteome = F.read_proteome(data_dir=data_dir)
    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    out = {"silac_dk1g8": {}}
    residues = sorted(F.AASET)
    sb_set = {"A", "K", "M", "R", "Q"}
    arms = ASK.arm_dirs(data_dir)

    for arm in ("A29_rep1", "A29_rep2"):
        folder, allele = arms[arm]
        rows, _ = ASK.read_arm(folder)
        hits = F.locate_peptides([r["peptide"] for r in rows], proteome)
        precursor = {}
        for r in rows:
            placements = hits.get(r["peptide"], [])
            if len({(acc, start) for acc, start, _ in placements}) == 1 and placements[0][2] is not None:
                precursor[r["peptide"]] = placements[0][2] + r["peptide"]
        df = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [allele]}, verbose=0)
        ranks = dict(zip(df.peptide, df.presentation_percentile))

        mapped = [r for r in rows if r["peptide"] in precursor]
        n_heavy_missing = sum(1 for r in mapped if not (np.isfinite(r["wt_abundance"]) and r["wt_abundance"] > 0))
        usable_all, usable_both = [], []
        for r in mapped:
            if not (np.isfinite(r["wt_abundance"]) and r["wt_abundance"] > 0):
                continue
            rk = ranks.get(precursor[r["peptide"]], 100.0)
            rec = {
                **r,
                "p1": r["peptide"][0],
                "length": float(len(r["peptide"])),
                "G": float(rk > ASK.RANK_THRESHOLD and len(r["peptide"]) >= 9),
                "log_wt": float(np.log10(r["wt_abundance"])),
            }
            usable_all.append(rec)
            if np.isfinite(r["ko_abundance"]) and r["ko_abundance"] > 0:
                usable_both.append(rec)

        y_all = np.array([r["y"] for r in usable_all])
        G_all = np.array([r["G"] for r in usable_all])
        L_all = np.array([r["length"] for r in usable_all])
        W_all = np.array([r["log_wt"] for r in usable_all])
        p1_all = [r["p1"] for r in usable_all]

        def design_all(d_vec):
            return sm.add_constant(np.column_stack([np.asarray(d_vec, float), G_all, L_all, W_all]))

        fit_sb = sm.OLS(y_all, design_all([1.0 if a in sb_set else 0.0 for a in p1_all])).fit(cov_type="HC1")
        sb_obs = float(fit_sb.params[1])
        Z = sm.add_constant(np.column_stack([G_all, L_all, W_all]))
        Q_z, _ = np.linalg.qr(Z)
        y_res = y_all - Q_z @ (Q_z.T @ y_all)
        aa_idx = {a: i for i, a in enumerate(residues)}
        P_ind = np.zeros((len(p1_all), 20))
        for i, a in enumerate(p1_all):
            P_ind[i, aa_idx[a]] = 1.0
        P_res = P_ind - Q_z @ (Q_z.T @ P_ind)
        G_mat = P_res.T @ P_res
        c_vec = P_res.T @ y_res
        comb = np.array(list(combinations(range(20), 5)), dtype=int)
        num = c_vec[comb].sum(axis=1)
        ind5 = np.eye(20)[comb].sum(axis=1)
        den = np.einsum("bi,bj,ij->b", ind5, ind5, G_mat)
        slopes_5 = num / den
        p_sb_exact = float(np.sum(slopes_5 >= sb_obs - 1e-12) / len(slopes_5))

        y_b = np.array([r["y"] for r in usable_both])
        G_b = np.array([r["G"] for r in usable_both])
        L_b = np.array([r["length"] for r in usable_both])
        W_b = np.array([r["log_wt"] for r in usable_both])
        p1_b = [r["p1"] for r in usable_both]

        def design_b(d_vec):
            return sm.add_constant(np.column_stack([np.asarray(d_vec, float), G_b, L_b, W_b]))

        w_cont = weights["erap2_continuous"]
        fit_b = sm.OLS(y_b, design_b([w_cont[a] for a in p1_b])).fit(cov_type="HC1")
        sf_b = SH.weight_shuffle(y_b, p1_b, w_cont, design_b, random.Random(ASK.SEED_SCALEFREE + 1), n_draws=ASK.N_SHUFFLE, keep_draws=False)
        res_means_b = {a: float(np.mean([r["y"] for r in usable_both if r["p1"] == a])) for a in residues}
        order_b = sorted(residues, key=lambda a: -res_means_b[a])

        out["silac_dk1g8"][arm] = {
            "n_uniquely_mapped": len(mapped),
            "n_heavy_missing_dropped": n_heavy_missing,
            "n_light_missing_floor_retained": len(usable_all) - len(usable_both),
            "n_primary": len(usable_all),
            "n_both_channels": len(usable_both),
            "sanzbravo_akmrq_binary": {
                "beta_D": sb_obs,
                "se_D": float(fit_sb.bse[1]),
                "r2": float(fit_sb.rsquared),
                "exact_5residue_p_right": p_sb_exact,
                "n_five_residue_sets": int(len(slopes_5)),
            },
            "both_channels_continuous": {
                "beta_D": float(fit_b.params[1]),
                "se_D": float(fit_b.bse[1]),
                "r2": float(fit_b.rsquared),
                "p_beta_right": float(sf_b["null"]["beta"]["p_right"]),
                "p_t_right": float(sf_b["null"]["t"]["p_right"]),
                "p_beta_sd_right": float(sf_b["null"]["beta_sd"]["p_right"]),
                "top2_residues_by_mean": order_b[:2],
                "mean_R": res_means_b["R"],
                "mean_A": res_means_b["A"],
                "mean_L": res_means_b["L"],
                "mean_P": res_means_b["P"],
                "rank_L": int(order_b.index("L") + 1),
                "rank_P": int(order_b.index("P") + 1),
            },
        }

    a375 = json.loads((results_dir / "h5_a375.json").read_text())
    a03_n = a03_rk = b51_n = b51_rk = 0
    all_seqs = set()
    with gzip.open(results_dir / "ligand_features.tsv.gz", "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            all_seqs.add(r["peptide"])
            if r["allele"] == "HLA-A*03:01":
                a03_n += 1
                a03_rk += int(r["peptide"][0] in ("R", "K"))
            elif r["allele"] == "HLA-B*51:01":
                b51_n += 1
                b51_rk += int(r["peptide"][0] in ("R", "K"))
    a375_cnts = a375["per_allele_counts"]
    a375_tot = sum(int(v) for v in a375_cnts.values())
    a375_unass = int(a375_cnts.get("None", 0))
    out["reference_and_a375_denominators"] = {
        "ref_distinct_sequences": len(all_seqs),
        "ref_B5101_n": b51_n,
        "ref_B5101_rk_count": b51_rk,
        "ref_B5101_rk_frac": b51_rk / max(b51_n, 1),
        "ref_A0301_n": a03_n,
        "ref_A0301_rk_count": a03_rk,
        "ref_A0301_rk_frac": a03_rk / max(a03_n, 1),
        "a375_outcome_eligible_n": a375_tot,
        "a375_unassigned_n": a375_unass,
        "a375_unassigned_frac": a375_unass / max(a375_tot, 1),
    }

    hap1_p = results_dir / "h7_hap1.json"
    if hap1_p.exists():
        h7 = json.loads(hap1_p.read_text())
        if "b2m_exclusion" in h7:
            out["hap1_b2m_exclusion"] = h7["b2m_exclusion"]

    out_path = results_dir / "sensitivity_checks.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Sensitivity] wrote {out_path.name}")
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

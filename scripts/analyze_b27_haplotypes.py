#!/usr/bin/env python3
"""Sanz-Bravo HLA-B*27:05 four-line ERAP1 haplotype panel and P50 batch-floor control."""

from __future__ import annotations

import csv
import importlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import shuffle as SH  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402

ALLELE = "HLA-B*27:05"
RANK_THRESHOLD = 2.0
N_SHUFFLE = 1000
SEED = 20261024
MIN_REPS = 2

GROUPS = {
    "hap2_6370": ["Intensity LCL 6370-1", "Intensity LCL 6370-2", "Intensity LCL 6370-3"],
    "hap3_LG2": ["Intensity LG2-1", "Intensity LG2-2", "Intensity LG2-3"],
    "hap8_C1R05": ["Intensity C1R B705-1", "Intensity C1R B705-2", "Intensity C1R B705-3"],
    "hap10_P50_old": ["Intensity P50-1_old", "Intensity P50-2_old", "Intensity P50-3_old"],
    "hap10_P50_new": ["Intensity P50-1_New", "Intensity P50-2_New", "Intensity P50-3_New"],
}
P50_ALL = GROUPS["hap10_P50_old"] + GROUPS["hap10_P50_new"]
CONTRASTS = {
    "hap10_over_hap2": (P50_ALL, GROUPS["hap2_6370"], "P50 (Hap10, rel. expr 80) over LCL 6370 (Hap2, 100)"),
    "hap3_over_hap2": (GROUPS["hap3_LG2"], GROUPS["hap2_6370"], "LG2 (Hap3) over LCL 6370 (Hap2)"),
    "hap8_over_hap2": (GROUPS["hap8_C1R05"], GROUPS["hap2_6370"], "C1R05 (Hap8 transfectant) over LCL 6370 (Hap2)"),
    "batch_floor_p50_new_over_old": (GROUPS["hap10_P50_new"], GROUPS["hap10_P50_old"], "Same line/genotype P50 batch 2 vs. 1"),
}


def is_low_complexity(p: str) -> bool:
    return importlib.import_module("01_preprocess_features").is_low_complexity(p)


def load(peptides_path: Path):
    runs = [c for cols in GROUPS.values() for c in cols]
    rows = []
    with open(peptides_path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("Reverse") or "").strip() == "+" or (r.get("Potential contaminant") or "").strip() == "+":
                continue
            seq = r["Sequence"].strip().upper()
            if not (8 <= len(seq) <= 14) or set(seq) - F.AASET:
                continue
            vals = {}
            for c in runs:
                try:
                    v = float(r[c])
                except (TypeError, ValueError):
                    v = 0.0
                vals[c] = v if v > 0 else np.nan
            rows.append({"peptide": seq, **vals})
    return rows, runs


def normalize(rows, runs):
    shared = [r for r in rows if all(np.isfinite(r[c]) for c in runs)]
    totals = {c: sum(r[c] for r in shared) for c in runs}
    med = np.median(list(totals.values()))
    scale = {c: med / totals[c] for c in runs}
    for r in rows:
        for c in runs:
            r[c] = r[c] * scale[c]
    return len(shared), scale


def contrast(rows, num_cols, den_cols):
    out = []
    for r in rows:
        a = [r[c] for c in num_cols if np.isfinite(r[c])]
        b = [r[c] for c in den_cols if np.isfinite(r[c])]
        if len(a) < MIN_REPS or len(b) < MIN_REPS:
            continue
        out.append({"peptide": r["peptide"], "y": float(np.log2(np.mean(a) / np.mean(b))), "ref_abundance": float(np.mean(b)), "n_obs": len(a) + len(b)})
    return out


def fit(rows, weights, rng, ranks, precursor):
    y = np.array([r["y"] for r in rows])
    w = weights["erap1_continuous"]
    p1 = [r["peptide"][0] for r in rows]
    D = np.array([w[a] for a in p1])
    L = np.array([len(r["peptide"]) for r in rows], dtype=float)
    logref = np.array([np.log10(r["ref_abundance"]) for r in rows])
    depth = np.array([np.log10(r["n_obs"]) for r in rows])
    G = np.array([int(ranks.get(precursor.get(r["peptide"], ""), 100.0) > RANK_THRESHOLD and len(r["peptide"]) >= 9) for r in rows], dtype=float)
    others = [G, L, logref]
    f = sm.OLS(y, sm.add_constant(np.column_stack([D] + others))).fit(cov_type="HC1")
    f0 = sm.OLS(y, sm.add_constant(np.column_stack(others))).fit(cov_type="HC1")
    fd = sm.OLS(y, sm.add_constant(np.column_stack([D] + others + [depth]))).fit(cov_type="HC1")
    sf = SH.weight_shuffle(y, p1, w, SH.design_from_columns(others), random.Random(SEED), n_draws=N_SHUFFLE)
    return {
        "n": len(rows),
        "median_y": float(np.median(y)),
        "beta_D": float(f.params[1]),
        "se_D": float(f.bse[1]),
        "p_one_sided_D_positive": float(f.pvalues[1] / 2 if f.params[1] > 0 else 1 - f.pvalues[1] / 2),
        "beta_G": float(f.params[2]),
        "se_G": float(f.bse[2]),
        "p_one_sided_G_negative": float(f.pvalues[2] / 2 if f.params[2] < 0 else 1 - f.pvalues[2] / 2),
        "beta_length": float(f.params[3]),
        "beta_log_ref": float(f.params[4]),
        "r2": float(f.rsquared),
        "r2_no_D": float(f0.rsquared),
        "depth_adjusted_beta_D": float(fd.params[1]),
        "depth_adjusted_se_D": float(fd.bse[1]),
        "G_fraction": float(G.mean()),
        "sd_D": float(D.std()),
        "frac_D_ge_0.5": float(np.mean(D >= 0.5)),
        "scalefree_shuffle": sf,
    }


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    weights = F.load_weights()
    rows, runs = load(data_dir / "PXD008500_txt" / "peptides.txt")
    n_shared, scale = normalize(rows, runs)

    proteome = F.read_proteome(data_dir=data_dir)
    hits = F.locate_peptides([r["peptide"] for r in rows], proteome)
    precursor = {}
    for r in rows:
        pl = hits.get(r["peptide"], [])
        if len({(a, s) for a, s, _ in pl}) == 1 and pl[0][2] is not None:
            precursor[r["peptide"]] = pl[0][2] + r["peptide"]

    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    prec_ranks = dict(zip(*(lambda d: (d.peptide, d.presentation_percentile))(predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [ALLELE]}, verbose=0))))
    mature_ranks = dict(zip(*(lambda d: (d.peptide, d.presentation_percentile))(predictor.predict(peptides=sorted({r["peptide"] for r in rows}), alleles={"s": [ALLELE]}, verbose=0))))

    out = {
        "system": "PXD008500, four HLA-B*27:05-positive lines with distinct natural ERAP1 haplotypes",
        "role": "cross-line haplotype panel + P50 batch control",
        "n_peptides": len(rows),
        "n_shared_all_runs": n_shared,
        "normalization_scale": scale,
        "n_within_2pct_B2705": sum(1 for v in mature_ranks.values() if v <= RANK_THRESHOLD),
        "erap1_expression_relative": {"LCL 6370": 100, "LG2": 75, "P50": 80, "C1R05": 54},
        "contrasts": {},
    }
    for label, (num, den, note) in CONTRASTS.items():
        sub = contrast(rows, num, den)
        b27 = [r for r in sub if mature_ranks.get(r["peptide"], 100.0) <= RANK_THRESHOLD]
        masked = [r for r in sub if not is_low_complexity(r["peptide"])]
        resolved = [r for r in sub if r["peptide"] in precursor]
        out["contrasts"][label] = {
            "note": note,
            "all_ligands_unmasked": fit(sub, weights, rng, prec_ranks, precursor),
            "all_ligands_masked": fit(masked, weights, rng, prec_ranks, precursor),
            "b2705_binders_unmasked": fit(b27, weights, rng, prec_ranks, precursor),
            "resolved_upstream_only": fit(resolved, weights, rng, prec_ranks, precursor),
            "n_unresolved_upstream_defaults": len(sub) - len(resolved),
        }
        a = out["contrasts"][label]["all_ligands_unmasked"]
        print(f"[B*27 {label}] n={a['n']} beta_D={a['beta_D']:+.3f}")

    out_path = results_dir / "b27_haplotypes.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Guasp 721.221-HLA-B*51:01 isogenic ERAP1, ERAP2, and double-knockout clone contrasts."""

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

ALLELE = "HLA-B*51:01"
RANK_THRESHOLD = 2.0
N_SHUFFLE = 1000
SEED = 20261023
SEED_SCALEFREE = 20261024
MIN_REPS = 2

GROUPS = {
    "WT": ["Intensity WT1", "Intensity WT2", "Intensity WT3"],
    "ERAP1_KO": ["Intensity ERAP1 KO 3.36-1C", "Intensity ERAP1 KO 3.36-2C", "Intensity ERAP1 KO 3.36-3C"],
    "ERAP2_KO": ["Intensity ERAP2 KO-1", "Intensity ERAP2 KO-2", "Intensity ERAP2 KO-3"],
    "DOUBLE_KO_c1": ["Intensity ERAP1&2 KO#1-1", "Intensity ERAP1&2 KO#1-2", "Intensity ERAP1&2 KO#1-3"],
    "DOUBLE_KO_c19": ["Intensity ERAP1&2 KO#19-1", "Intensity ERAP1&2 KO#19-2", "Intensity ERAP1&2 KO#19-3"],
}
ENCODING = {
    "ERAP1_KO": "erap1_continuous",
    "ERAP2_KO": "erap2_class",
    "DOUBLE_KO_c1": "max",
    "DOUBLE_KO_c19": "max",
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


def contrast(rows, ko_group, ref_group="WT"):
    ko_cols, wt_cols = GROUPS[ko_group], GROUPS[ref_group]
    out = []
    for r in rows:
        ko = [r[c] for c in ko_cols if np.isfinite(r[c])]
        wt = [r[c] for c in wt_cols if np.isfinite(r[c])]
        if len(ko) < MIN_REPS or len(wt) < MIN_REPS:
            continue
        out.append(
            {
                "peptide": r["peptide"],
                "y": float(np.log2(np.mean(ko) / np.mean(wt))),
                "wt_abundance": float(np.mean(wt)),
                "n_ko": len(ko),
                "n_wt": len(wt),
            }
        )
    return out


def exclusivity(rows, ko_group, weights, ref_group="WT"):
    ko_cols, wt_cols = GROUPS[ko_group], GROUPS[ref_group]
    enc = ENCODING[ko_group]
    w = weights[enc] if enc != "max" else {
        a: max(weights["erap1_continuous"][a], weights["erap2_class"][a]) for a in F.AASET
    }
    table = {c: {"favorable": 0, "other": 0} for c in ("kept", "ko_only", "ref_only", "neither")}
    for r in rows:
        n_ko = sum(1 for c in ko_cols if np.isfinite(r[c]))
        n_wt = sum(1 for c in wt_cols if np.isfinite(r[c]))
        cell = (
            "kept" if (n_ko >= MIN_REPS and n_wt >= MIN_REPS)
            else "ko_only" if (n_ko >= MIN_REPS and n_wt < MIN_REPS)
            else "ref_only" if (n_wt >= MIN_REPS and n_ko < MIN_REPS)
            else "neither"
        )
        table[cell]["favorable" if w[r["peptide"][0]] >= 0.5 else "other"] += 1
    totals = {k: v["favorable"] + v["other"] for k, v in table.items()}
    return {
        "encoding": enc,
        "threshold": ">= 0.5",
        "table_p1_class_by_exclusivity": table,
        "counts": totals,
        "favorable_fraction": {k: (table[k]["favorable"] / totals[k] if totals[k] else float("nan")) for k in table},
    }


def fit(rows, weights, enc, rng, ranks, precursor):
    y = np.array([r["y"] for r in rows])
    w = weights[enc] if enc != "max" else {
        a: max(weights["erap1_continuous"][a], weights["erap2_class"][a]) for a in F.AASET
    }
    D = np.array([w[r["peptide"][0]] for r in rows])
    L = np.array([len(r["peptide"]) for r in rows], dtype=float)
    logwt = np.array([np.log10(r["wt_abundance"]) for r in rows])
    G = np.array(
        [int(ranks.get(precursor.get(r["peptide"], ""), 100.0) > RANK_THRESHOLD and len(r["peptide"]) >= 9) for r in rows],
        dtype=float,
    )
    f = sm.OLS(y, sm.add_constant(np.column_stack([D, G, L, logwt]))).fit(cov_type="HC1")
    f0 = sm.OLS(y, sm.add_constant(np.column_stack([G, L, logwt]))).fit(cov_type="HC1")

    residues = sorted(F.AASET)
    shuffled = []
    for _ in range(N_SHUFFLE):
        vals = [w[a] for a in residues]
        rng.shuffle(vals)
        wmap = dict(zip(residues, vals))
        shuffled.append(sm.OLS(y, sm.add_constant(np.column_stack([np.array([wmap[r["peptide"][0]] for r in rows]), G, L, logwt]))).fit().params[1])
    shuffled = np.array(shuffled)

    depth = np.array([np.log10(r["n_ko"] + r["n_wt"]) for r in rows])
    f_depth = sm.OLS(y, sm.add_constant(np.column_stack([D, G, L, logwt, depth]))).fit(cov_type="HC1")
    f_nolw = sm.OLS(y, sm.add_constant(np.column_stack([D, G, L]))).fit(cov_type="HC1")
    testability = {
        "sd_D": float(D.std()),
        "frac_D_ge_0.5": float(np.mean(D >= 0.5)),
        "passes_sd_0.15": bool(D.std() >= 0.15),
        "passes_frac_0.05": bool(np.mean(D >= 0.5) >= 0.05),
        "n_distinct_D": int(len(np.unique(D))),
        "D_value_counts": {str(round(float(v), 6)): int(c) for v, c in zip(*np.unique(D, return_counts=True))},
    }
    design = SH.design_from_columns([G, L, logwt])
    p1 = [r["peptide"][0] for r in rows]
    encodings = [enc] + (["erap2_continuous"] if enc == "erap2_class" else [])
    scalefree = {
        e: SH.weight_shuffle(y, p1, w if e == enc else weights[e], design, random.Random(SEED_SCALEFREE + off), n_draws=N_SHUFFLE)
        for off, e in enumerate(encodings)
    }
    return {
        "encoding": enc,
        "n": len(rows),
        "depth_adjusted_beta_D": float(f_depth.params[1]),
        "depth_adjusted_se_D": float(f_depth.bse[1]),
        "depth_adjusted_beta_G": float(f_depth.params[2]),
        "beta_D_no_log_wt": float(f_nolw.params[1]),
        "se_D_no_log_wt": float(f_nolw.bse[1]),
        "beta_G_no_log_wt": float(f_nolw.params[2]),
        "testability": testability,
        "scalefree_shuffle": scalefree,
        "median_y": float(np.median(y)),
        "beta_D": float(f.params[1]),
        "se_D": float(f.bse[1]),
        "p_one_sided_D_positive": float(f.pvalues[1] / 2 if f.params[1] > 0 else 1 - f.pvalues[1] / 2),
        "beta_G": float(f.params[2]),
        "se_G": float(f.bse[2]),
        "p_one_sided_G_negative": float(f.pvalues[2] / 2 if f.params[2] < 0 else 1 - f.pvalues[2] / 2),
        "beta_length": float(f.params[3]),
        "beta_log_wt": float(f.params[4]),
        "r2": float(f.rsquared),
        "r2_flat_no_D": float(f0.rsquared),
        "delta_r2": float(f.rsquared - f0.rsquared),
        "shuffle_p_right": float((np.sum(shuffled >= f.params[1]) + 1) / (len(shuffled) + 1)),
        "shuffle_sd": float(shuffled.std()),
        "G_fraction": float(G.mean()),
    }


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    weights = F.load_weights()
    rows, runs = load(data_dir / "PXD012348" / "peptides.txt")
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
    df = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [ALLELE]}, verbose=0)
    ranks = dict(zip(df.peptide, df.presentation_percentile))

    out = {"system": "721.221-B*51:01, CRISPR KO series", "n_peptides": len(rows), "n_shared_all_runs": n_shared, "normalization_scale": scale, "contrasts": {}}
    for group, enc in ENCODING.items():
        sub = contrast(rows, group)
        masked = [r for r in sub if not is_low_complexity(r["peptide"])]
        out["contrasts"][group] = {
            "unmasked": fit(sub, weights, enc, rng, ranks, precursor),
            "masked": fit(masked, weights, enc, rng, ranks, precursor),
        }
        u = out["contrasts"][group]["unmasked"]
        print(f"[B*51:01 {group}] n={u['n']} beta_D={u['beta_D']:+.3f}")

    clone = contrast(rows, "DOUBLE_KO_c1", ref_group="DOUBLE_KO_c19")
    erap1_peptides = {r["peptide"] for r in contrast(rows, "ERAP1_KO")}
    out["clone_control"] = {
        "note": "clone 1 against clone 19, both ERAP1/ERAP2 double knockouts",
        "all_ligands": fit(clone, weights, "max", rng, ranks, precursor),
        "ligands_shared_with_erap1_ko_contrast": fit([r for r in clone if r["peptide"] in erap1_peptides], weights, "max", rng, ranks, precursor),
        "erap1_encoding_all_ligands": fit(clone, weights, "erap1_continuous", rng, ranks, precursor),
    }
    out["exclusivity"] = {g: exclusivity(rows, g, weights) for g in ("ERAP1_KO", "ERAP2_KO", "DOUBLE_KO_c1", "DOUBLE_KO_c19")}

    out_path = results_dir / "h1_b51_ko.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

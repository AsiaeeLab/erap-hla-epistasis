#!/usr/bin/env python3
"""Sanz-Bravo cross-donor GM19397 (ERAP2-) vs. GM19452 (ERAP2+) panel."""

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

N_SHUFFLE = 1000
SEED = 20261024
MIN_REPS = 2
ERAP2_ACCESSION = "Q6P179"
GROUPS = {
    "GM19397_erap2_negative": ["Intensity A29(-)-1", "Intensity A29(-)-2", "Intensity A29(-)-3"],
    "GM19452_erap2_positive": ["Intensity A29(+)-1", "Intensity A29(+)-2", "Intensity A29(+)-3"],
}


def is_low_complexity(p: str) -> bool:
    return importlib.import_module("01_preprocess_features").is_low_complexity(p)


def load(peptides_path: Path):
    runs = [c for cols in GROUPS.values() for c in cols]
    rows, orientation = [], []
    with open(peptides_path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("Reverse") or "").strip() == "+" or (r.get("Potential contaminant") or "").strip() == "+":
                continue
            seq = r["Sequence"].strip().upper()
            blob = " ".join((r.get(c) or "") for c in ("Proteins", "Leading razor protein"))
            if ERAP2_ACCESSION in blob:
                orientation.append({"peptide": seq, "intensities": {c.replace("Intensity ", ""): r.get(c) for c in runs}})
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
    return rows, runs, orientation


def fit(rows, weights, enc, rng, seed_offset=0):
    y = np.array([r["y"] for r in rows])
    w = weights[enc]
    p1 = [r["peptide"][0] for r in rows]
    D = np.array([w[a] for a in p1])
    L = np.array([len(r["peptide"]) for r in rows], dtype=float)
    logref = np.array([np.log10(r["ref_abundance"]) for r in rows])
    depth = np.array([np.log10(r["n_obs"]) for r in rows])
    others = [L, logref]
    f = sm.OLS(y, sm.add_constant(np.column_stack([D] + others))).fit(cov_type="HC1")
    f0 = sm.OLS(y, sm.add_constant(np.column_stack(others))).fit(cov_type="HC1")
    fd = sm.OLS(y, sm.add_constant(np.column_stack([D] + others + [depth]))).fit(cov_type="HC1")
    sf = SH.weight_shuffle(y, p1, w, SH.design_from_columns(others), random.Random(SEED + seed_offset), n_draws=N_SHUFFLE)
    return {
        "encoding": enc,
        "n": len(rows),
        "median_y": float(np.median(y)),
        "beta_D": float(f.params[1]),
        "se_D": float(f.bse[1]),
        "p_one_sided_D_positive": float(f.pvalues[1] / 2 if f.params[1] > 0 else 1 - f.pvalues[1] / 2),
        "beta_length": float(f.params[2]),
        "beta_log_ref": float(f.params[3]),
        "r2": float(f.rsquared),
        "r2_no_D": float(f0.rsquared),
        "depth_adjusted_beta_D": float(fd.params[1]),
        "depth_adjusted_se_D": float(fd.bse[1]),
        "sd_D": float(D.std()),
        "frac_D_ge_0.5": float(np.mean(D >= 0.5)),
        "scalefree_shuffle": sf,
    }


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    weights = F.load_weights()
    rows, runs, orientation = load(data_dir / "PXD007679_txt" / "peptides.txt")
    shared = [r for r in rows if all(np.isfinite(r[c]) for c in runs)]
    totals = {c: sum(r[c] for r in shared) for c in runs}
    med = np.median(list(totals.values()))
    scale = {c: med / totals[c] for c in runs}

    neg, pos = GROUPS["GM19397_erap2_negative"], GROUPS["GM19452_erap2_positive"]
    data = []
    for r in rows:
        a = [r[c] * scale[c] for c in neg if np.isfinite(r[c])]
        b = [r[c] * scale[c] for c in pos if np.isfinite(r[c])]
        if len(a) < MIN_REPS or len(b) < MIN_REPS:
            continue
        data.append({"peptide": r["peptide"], "y": float(np.log2(np.mean(a) / np.mean(b))), "ref_abundance": float(np.mean(b)), "n_obs": len(a) + len(b)})
    masked = [d for d in data if not is_low_complexity(d["peptide"])]

    out = {
        "system": "PXD007679, GM19397 (ERAP2-) vs. GM19452 (ERAP2+)",
        "orientation_check_erap2_ligands": orientation,
        "n_peptides": len(rows),
        "n_shared_all_runs": len(shared),
        "normalization_scale": scale,
        "fits": {
            "erap2_class_unmasked": fit(data, weights, "erap2_class", rng, 0),
            "erap2_class_masked": fit(masked, weights, "erap2_class", rng, 1),
            "erap2_continuous_unmasked": fit(data, weights, "erap2_continuous", rng, 2),
            "erap2_continuous_masked": fit(masked, weights, "erap2_continuous", rng, 3),
        },
    }
    print(f"[GM donors] n={out['fits']['erap2_class_unmasked']['n']} beta_D={out['fits']['erap2_class_unmasked']['beta_D']:+.3f}")
    out_path = results_dir / "gm_erap2.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

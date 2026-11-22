#!/usr/bin/env python3
"""Sanz-Bravo PF97387 LCL lentiviral GFP-ERAP2 rescue vs. mock GFP and parental controls."""

from __future__ import annotations

import csv
import importlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import shuffle as SH  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402

GENOTYPE = ["HLA-A*29:02", "HLA-B*44:03", "HLA-C*16:01"]
VALIDATED = {"HLA-A*29:02", "HLA-B*44:03"}
GROUPS = {
    "mock": ["Intensity PF-GFP-1", "Intensity PF-GFP-2", "Intensity PF-GFP-3"],
    "erap2": ["Intensity PF-GFP-ERAP2-1", "Intensity PF-GFP-ERAP2-2", "Intensity PF-GFP-ERAP2-3"],
    "untransduced": ["Intensity PF-1", "Intensity PF-2", "Intensity PF-3"],
}
RANK_THRESHOLD, MARGIN = 2.0, 2.0
N_SHUFFLE, SEED, MIN_REPS = 1000, 20261023, 2
SEED_SCALEFREE = 20261024


def is_low_complexity(p: str) -> bool:
    return importlib.import_module("01_preprocess_features").is_low_complexity(p)


def fit(rows, rng, w, gen, with_allele_fe=False):
    y = np.array([r["y"] for r in rows])
    D = np.array([r["D"] for r in rows])
    G = np.array([r[gen] for r in rows], dtype=float)
    L = np.array([r["length"] for r in rows], dtype=float)
    ab = np.array([np.log10(r["ref_abundance"]) for r in rows])
    dep = np.array([np.log10(r["n_obs"]) for r in rows])
    others = [G, L, ab]
    fe_names = []
    if with_allele_fe:
        for h in sorted({r["allele"] for r in rows if r["allele"]})[1:]:
            others.append(np.array([1.0 if r["allele"] == h else 0.0 for r in rows]))
            fe_names.append(f"is_{h}")
    f = sm.OLS(y, sm.add_constant(np.column_stack([D] + others))).fit(cov_type="HC1")
    fd = sm.OLS(y, sm.add_constant(np.column_stack([D] + others + [dep]))).fit(cov_type="HC1")
    f0 = sm.OLS(y, sm.add_constant(np.column_stack(others))).fit(cov_type="HC1")
    f_nolw = sm.OLS(y, sm.add_constant(np.column_stack([D, G, L]))).fit(cov_type="HC1")

    residues = sorted(F.AASET)
    sh = []
    for _ in range(N_SHUFFLE):
        vals = [w["erap2_class"][a] for a in residues]
        rng.shuffle(vals)
        wm = dict(zip(residues, vals))
        sh.append(sm.OLS(y, sm.add_constant(np.column_stack([np.array([wm[r["peptide"][0]] for r in rows])] + others))).fit().params[1])
    sh = np.array(sh)
    design = SH.design_from_columns(others)
    p1 = [r["peptide"][0] for r in rows]
    scalefree = {
        enc: SH.weight_shuffle(y, p1, w[enc], design, random.Random(SEED_SCALEFREE + off), n_draws=N_SHUFFLE)
        for off, enc in enumerate(("erap2_class", "erap2_continuous"))
    }
    return {
        "n": len(rows),
        "allele_fixed_effects": fe_names,
        "beta_fe": {nm: float(v) for nm, v in zip(fe_names, f.params[5:])},
        "beta_D_no_log_wt": float(f_nolw.params[1]),
        "se_D_no_log_wt": float(f_nolw.bse[1]),
        "scalefree_shuffle": scalefree,
        "beta_D": float(f.params[1]),
        "se_D": float(f.bse[1]),
        "p_D_positive": float(f.pvalues[1] / 2 if f.params[1] > 0 else 1 - f.pvalues[1] / 2),
        "beta_gen": float(f.params[2]),
        "se_gen": float(f.bse[2]),
        "p_gen_negative": float(f.pvalues[2] / 2 if f.params[2] < 0 else 1 - f.pvalues[2] / 2),
        "r2": float(f.rsquared),
        "r2_no_D": float(f0.rsquared),
        "shuffle_p": float((np.sum(sh >= f.params[1]) + 1) / (len(sh) + 1)),
        "depth_adjusted_beta_D": float(fd.params[1]),
        "median_y": float(np.median(y)),
        "median_abs_y": float(np.median(np.abs(y))),
    }


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    w = F.load_weights()
    runs = [c for cols in GROUPS.values() for c in cols]
    rows = []
    with open(data_dir / "PXD007679_txt_transduction" / "peptides.txt") as fh:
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
    shared = [r for r in rows if all(np.isfinite(r[c]) for c in runs)]
    totals = {c: sum(r[c] for r in shared) for c in runs}
    med = np.median(list(totals.values()))
    scale = {c: med / totals[c] for c in runs}

    proteome = F.read_proteome(data_dir=data_dir)
    hits = F.locate_peptides([r["peptide"] for r in rows], proteome)
    upstream, precursor = {}, {}
    for r in rows:
        pl = hits.get(r["peptide"], [])
        if len({(a, s) for a, s, _ in pl}) == 1 and pl[0][2] is not None:
            upstream[r["peptide"]] = pl[0][2]
            precursor[r["peptide"]] = pl[0][2] + r["peptide"]

    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    peps = sorted({r["peptide"] for r in rows})
    ranks = {
        a: dict(zip(*(lambda d: (d.peptide, d.presentation_percentile))(predictor.predict(peptides=peps, alleles={"s": [a]}, verbose=0))))
        for a in GENOTYPE
    }
    prec_ranks = {
        a: dict(zip(*(lambda d: (d.peptide, d.presentation_percentile))(predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [a]}, verbose=0))))
        for a in GENOTYPE
    }

    def assign(p):
        scored = sorted((ranks[a].get(p, 100.0), a) for a in GENOTYPE)
        (r1, h1), (r2, _) = scored[0], scored[1]
        return h1 if (r1 <= RANK_THRESHOLD and r2 >= MARGIN * r1) else None

    out = {"system": "PF97387 transduction", "n_peptides": len(rows), "n_shared": len(shared), "contrasts": {}}
    for label, (num, den) in (("mock_over_erap2", ("mock", "erap2")), ("untransduced_over_erap2", ("untransduced", "erap2"))):
        data = []
        for r in rows:
            a = [r[c] * scale[c] for c in GROUPS[num] if np.isfinite(r[c])]
            b = [r[c] * scale[c] for c in GROUPS[den] if np.isfinite(r[c])]
            if len(a) < MIN_REPS or len(b) < MIN_REPS or r["peptide"] not in upstream:
                continue
            allele = assign(r["peptide"])
            data.append(
                {
                    "peptide": r["peptide"],
                    "y": float(np.log2(np.mean(a) / np.mean(b))),
                    "ref_abundance": float(np.mean(b)),
                    "allele": allele,
                    "D": w["erap2_class"][r["peptide"][0]],
                    "G_star": w["erap2_class"][upstream[r["peptide"]]],
                    "G_binary": int(allele is not None and prec_ranks[allele].get(precursor[r["peptide"]], 100.0) > RANK_THRESHOLD and len(r["peptide"]) >= 9),
                    "length": len(r["peptide"]),
                    "low_complexity": int(is_low_complexity(r["peptide"])),
                    "n_obs": len(a) + len(b),
                }
            )
        sub = [d for d in data if d["allele"] in VALIDATED]
        entry = {
            "n_all": len(data),
            "n_assigned": len(sub),
            "per_allele_counts": {str(k): v for k, v in Counter(d["allele"] for d in data).items()},
            "h1_form": fit(sub, rng, w, gen="G_binary"),
            "h5_form": fit(sub, rng, w, gen="G_star"),
            "h5_form_masked": fit([d for d in sub if not d["low_complexity"]], rng, w, gen="G_star"),
            "h1_form_allele_fe": fit(sub, rng, w, gen="G_binary", with_allele_fe=True),
        }
        for h in GENOTYPE:
            s = [d for d in sub if d["allele"] == h]
            key = "h1_form_" + h.replace("HLA-", "").replace("*", "").replace(":", "")
            entry[key] = fit(s, rng, w, gen="G_binary") if len(s) >= 60 else {"n": len(s), "skipped": "fewer than 60 ligands"}
        out["contrasts"][label] = entry
        f = entry["h1_form_allele_fe"]
        print(f"[PF97387 {label}] n={f['n']} beta_D={f['beta_D']:+.3f}")

    out_path = results_dir / "pf_transduction.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

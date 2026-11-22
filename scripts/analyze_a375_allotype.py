#!/usr/bin/env python3
"""Nikopaschou A-375 melanoma ERAP1 allotype 10 vs. allotype 2 reconstitution DIA analysis."""

from __future__ import annotations

import csv
import importlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import shuffle as SH  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402

GENOTYPE = ["HLA-A*01:01", "HLA-A*02:01", "HLA-B*44:03", "HLA-B*57:01", "HLA-C*06:02", "HLA-C*16:02"]
VALIDATED = {"HLA-A*01:01", "HLA-A*02:01", "HLA-B*44:03", "HLA-B*57:01"}
ALLOTYPE2 = ["20991", "20993", "20995"]
ALLOTYPE10 = ["20992", "20994", "20996"]
RANK_THRESHOLD, MARGIN = 2.0, 2.0
N_SHUFFLE = 1000
SEED = 20261023
SEED_SCALEFREE = 20261024


def is_low_complexity(p: str) -> bool:
    return importlib.import_module("01_preprocess_features").is_low_complexity(p)


def sample_of(col: str) -> str:
    return col.split("\\")[-1].replace(".raw", "").split("_")[0]


def load_matrix(matrix_path: Path):
    with open(matrix_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        runcols = [c for c in reader.fieldnames if c.endswith(".raw")]
        per_pep = defaultdict(lambda: defaultdict(float))
        for r in reader:
            seq = (r["Stripped.Sequence"] or "").strip().upper()
            if not (8 <= len(seq) <= 14) or set(seq) - F.AASET:
                continue
            for c in runcols:
                try:
                    v = float(r[c])
                except (TypeError, ValueError):
                    continue
                if v > 0:
                    per_pep[seq][c] += v
    groups = {"allotype2": [], "allotype10": []}
    for c in runcols:
        s = sample_of(c)
        if s in ALLOTYPE2:
            groups["allotype2"].append(c)
        elif s in ALLOTYPE10:
            groups["allotype10"].append(c)
    return per_pep, runcols, groups


def fit(rows, rng, w, with_allele_fe=False):
    y = np.array([r["y"] for r in rows])
    D = np.array([r["D_star"] for r in rows])
    G = np.array([r["G_star"] for r in rows])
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
    f_nolw = sm.OLS(y, sm.add_constant(np.column_stack([D, G, L]))).fit(cov_type="HC1")

    residues = sorted(F.AASET)
    sh = []
    for _ in range(N_SHUFFLE):
        vals = [w["erap1_continuous"][a] for a in residues]
        rng.shuffle(vals)
        wm = dict(zip(residues, vals))
        sh.append(sm.OLS(y, sm.add_constant(np.column_stack([np.array([wm[r["peptide"][0]] for r in rows])] + others))).fit().params[1])
    sh = np.array(sh)
    scalefree = SH.weight_shuffle(
        y, [r["peptide"][0] for r in rows], w["erap1_continuous"], SH.design_from_columns(others), random.Random(SEED_SCALEFREE), n_draws=N_SHUFFLE
    )
    return {
        "n": len(rows),
        "allele_fixed_effects": fe_names,
        "beta_fe": {nm: float(v) for nm, v in zip(fe_names, f.params[5:])},
        "beta_D_star_no_log_wt": float(f_nolw.params[1]),
        "se_D_star_no_log_wt": float(f_nolw.bse[1]),
        "scalefree_shuffle": scalefree,
        "beta_D_star": float(f.params[1]),
        "se_D_star": float(f.bse[1]),
        "p_D_star_positive": float(f.pvalues[1] / 2 if f.params[1] > 0 else 1 - f.pvalues[1] / 2),
        "beta_G_star": float(f.params[2]),
        "se_G_star": float(f.bse[2]),
        "p_G_star_negative": float(f.pvalues[2] / 2 if f.params[2] < 0 else 1 - f.pvalues[2] / 2),
        "beta_length": float(f.params[3]),
        "r2": float(f.rsquared),
        "shuffle_p_D_star": float((np.sum(sh >= f.params[1]) + 1) / (len(sh) + 1)),
        "depth_adjusted_beta_D_star": float(fd.params[1]),
        "depth_adjusted_beta_G_star": float(fd.params[2]),
        "median_y": float(np.median(y)),
        "median_abs_y": float(np.median(np.abs(y))),
    }


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    w = F.load_weights()
    per_pep, runcols, groups = load_matrix(data_dir / "PXD066752" / "report.pr_matrix.tsv")
    complete = [p for p, d in per_pep.items() if all(c in d for c in runcols)]
    totals = {c: sum(per_pep[p][c] for p in complete) for c in runcols}
    med = np.median(list(totals.values()))
    scale = {c: med / totals[c] for c in runcols}

    proteome = F.read_proteome(data_dir=data_dir)
    hits = F.locate_peptides(sorted(per_pep), proteome)
    upstream, precursor = {}, {}
    for p in per_pep:
        pl = hits.get(p, [])
        if len({(a, s) for a, s, _ in pl}) == 1 and pl[0][2] is not None:
            upstream[p] = pl[0][2]
            precursor[p] = pl[0][2] + p

    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    peps = sorted(per_pep)
    ranks, prec_ranks = {}, {}
    for allele in GENOTYPE:
        df = predictor.predict(peptides=peps, alleles={"s": [allele]}, verbose=0)
        ranks[allele] = dict(zip(df.peptide, df.presentation_percentile))
        df_p = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [allele]}, verbose=0)
        prec_ranks[allele] = dict(zip(df_p.peptide, df_p.presentation_percentile))

    def assign(p):
        scored = sorted((ranks[a].get(p, 100.0), a) for a in GENOTYPE)
        (r1, h1), (r2, _) = scored[0], scored[1]
        return h1 if (r1 <= RANK_THRESHOLD and r2 >= MARGIN * r1) else None

    rows = []
    for p, d in per_pep.items():
        a2 = [per_pep[p][c] * scale[c] for c in groups["allotype2"] if c in d]
        a10 = [per_pep[p][c] * scale[c] for c in groups["allotype10"] if c in d]
        if len(a2) < 2 or len(a10) < 2 or p not in upstream:
            continue
        allele = assign(p)
        rows.append(
            {
                "peptide": p,
                "y": float(np.log2(np.mean(a10) / np.mean(a2))),
                "ref_abundance": float(np.mean(a2)),
                "allele": allele,
                "n_bio_2": len({sample_of(c) for c in groups["allotype2"] if c in d}),
                "n_bio_10": len({sample_of(c) for c in groups["allotype10"] if c in d}),
                "D_star": w["erap1_continuous"][p[0]],
                "G_star": w["erap1_continuous"][upstream[p]],
                "length": len(p),
                "low_complexity": int(is_low_complexity(p)),
                "n_obs": len(a2) + len(a10),
                "G_binary_h1": int(prec_ranks[allele].get(precursor[p], 100.0) > RANK_THRESHOLD and len(p) >= 9) if allele else None,
            }
        )
    assigned = [r for r in rows if r["allele"] in VALIDATED]
    out = {"n_rows": len(rows), "n_assigned_validated": len(assigned), "per_allele_counts": {str(k): v for k, v in Counter(r["allele"] for r in rows).items()}, "fits": {}}
    for label, sub in (("all_peptides", rows), ("validated_alleles", assigned)):
        for mask, keep in (("unmasked", lambda r: True), ("masked", lambda r: not r["low_complexity"])):
            out["fits"][f"{label}_{mask}"] = fit([r for r in sub if keep(r)], rng, w)
    bio = [r for r in rows if r["n_bio_2"] >= 2 and r["n_bio_10"] >= 2]
    bio_assigned = [r for r in bio if r["allele"] in VALIDATED]
    out["biological_replicate_filter"] = {
        "rule": "at least two distinct biological samples quantified in each allotype arm",
        "n_all_peptides_runs_rule": len(rows),
        "n_all_peptides_biological_rule": len(bio),
        "n_validated_runs_rule": len(assigned),
        "n_validated_biological_rule": len(bio_assigned),
    }
    out["fits"]["validated_alleles_unmasked_allele_fe"] = fit(assigned, rng, w, with_allele_fe=True)
    out["fits"]["all_peptides_unmasked_allele_fe"] = fit(rows, rng, w, with_allele_fe=True)
    out["fits"]["validated_alleles_unmasked_biological"] = fit(bio_assigned, rng, w)
    out["fits"]["validated_alleles_unmasked_biological_allele_fe"] = fit(bio_assigned, rng, w, with_allele_fe=True)
    for h in GENOTYPE:
        s = [r for r in rows if r["allele"] == h]
        key = "per_allele_" + h.replace("HLA-", "").replace("*", "").replace(":", "")
        out["fits"][key] = fit(s, rng, w) if len(s) >= 60 else {"n": len(s), "skipped": "fewer than 60 ligands"}

    f_main = out["fits"]["validated_alleles_unmasked_allele_fe"]
    print(f"[A-375] n={f_main['n']} beta_D*={f_main['beta_D_star']:+.3f}")
    out_path = results_dir / "h5_a375.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Birdshot EBV-LCL isogenic CRISPR ERAP2-knockout pre-lysis SILAC immunopeptidome contrasts."""

from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import Counter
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
import features as F  # noqa: E402
import shuffle as SH  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402

GENOTYPE = ["HLA-A*29:02", "HLA-A*03:01", "HLA-B*40:01", "HLA-B*44:03", "HLA-C*16:01", "HLA-C*03:04"]
VALIDATED = {"HLA-A*29:02", "HLA-A*03:01", "HLA-B*40:01", "HLA-B*44:03"}
RANK_THRESHOLD, MARGIN = 2.0, 2.0
N_SHUFFLE = 1000
SEED = 20261023
SEED_SCALEFREE = 20261024
ERAP2_ACCESSIONS = ("Q6P179",)


def arm_dirs(data_dir: Path):
    return {
        "A29_rep1": (data_dir / "zenodo_3833697", "HLA-A*29:02"),
        "A29_rep2": (data_dir / "zenodo_3833784", "HLA-A*29:02"),
        "W632_rep1": (data_dir / "zenodo_3833778", "HLA-A*03:01"),
        "W632_rep2": (data_dir / "zenodo_3833791", "HLA-A*03:01"),
    }


def is_low_complexity(p: str) -> bool:
    from importlib import import_module

    mod = import_module("01_preprocess_features")
    return mod.is_low_complexity(p)


def read_arm(folder: Path):
    path = next(folder.glob("*.txt"))
    out = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t", quotechar='"')
        rcol = next(c for c in reader.fieldnames if c.strip().startswith("Abundance Ratio Light"))
        pcol = next(c for c in reader.fieldnames if "Adj P-Value" in c)
        hcol = next(c for c in reader.fieldnames if c.strip().startswith("Abundances Grouped Heavy"))
        lcol = next(c for c in reader.fieldnames if c.strip().startswith("Abundances Grouped Light"))
        acc_col = next(c for c in reader.fieldnames if "Master Protein Accessions" in c)
        for r in reader:
            if (r.get("Confidence") or "").strip().lower() != "high":
                continue
            seq = (r.get("Sequence") or "").strip().upper()
            if not (8 <= len(seq) <= 14) or set(seq) - F.AASET:
                continue
            try:
                ratio = float(r[rcol])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(ratio) or ratio <= 0:
                continue

            def num(col):
                try:
                    return float(r[col])
                except (TypeError, ValueError):
                    return np.nan

            out.append(
                {
                    "peptide": seq,
                    "y": float(np.log2(ratio)),
                    "adj_p": num(pcol),
                    "wt_abundance": num(hcol),
                    "ko_abundance": num(lcol),
                    "accessions": (r.get(acc_col) or ""),
                }
            )
    best = {}
    for r in out:
        prev = best.get(r["peptide"])
        if prev is None or (np.isfinite(r["wt_abundance"]) and not np.isfinite(prev["wt_abundance"])):
            best[r["peptide"]] = r
    return list(best.values()), path.name


def orientation_check(rows):
    hits = [r for r in rows if any(a in r["accessions"] for a in ERAP2_ACCESSIONS)]
    return {
        "n_erap2_peptides": len(hits),
        "median_y": float(np.median([r["y"] for r in hits])) if hits else None,
        "peptides": [(r["peptide"], round(r["y"], 3)) for r in hits],
    }


def fit_all(rows, weights, rng):
    y = np.array([r["y"] for r in rows])
    length = np.array([r["length"] for r in rows], dtype=float)
    log_wt = np.array([r["log_wt"] for r in rows])
    G = np.array([r["G"] for r in rows], dtype=float)
    p1 = [r["p1"] for r in rows]

    def design(d_values, with_d=True):
        cols = [G, length, log_wt]
        names = ["G", "length", "log_wt"]
        if with_d:
            cols = [np.array(d_values)] + cols
            names = ["D"] + names
        return sm.add_constant(np.column_stack(cols)), ["const"] + names

    out = {
        "G_count": int(G.sum()),
        "G_fraction": float(G.mean()),
        "rk_fraction_p1": float(np.mean([a in ("R", "K") for a in p1])),
    }
    for enc in ("erap2_class", "erap2_continuous", "erap1_continuous"):
        w = weights[enc]
        X, names = design([w[a] for a in p1])
        fit = sm.OLS(y, X).fit(cov_type="HC1")
        out[enc] = {
            "names": names,
            "beta": fit.params.tolist(),
            "se": fit.bse.tolist(),
            "t": fit.tvalues.tolist(),
            "p_two_sided": fit.pvalues.tolist(),
            "r2": float(fit.rsquared),
            "beta_D": float(fit.params[1]),
            "p_one_sided_D_positive": float(fit.pvalues[1] / 2 if fit.params[1] > 0 else 1 - fit.pvalues[1] / 2),
            "beta_G": float(fit.params[2]),
            "p_one_sided_G_negative": float(fit.pvalues[2] / 2 if fit.params[2] < 0 else 1 - fit.pvalues[2] / 2),
        }

    w_rk = {a: (1.0 if a in ("R", "K") else 0.0) for a in F.AASET}
    fit_rk = sm.OLS(y, design([w_rk[a] for a in p1])[0]).fit(cov_type="HC1")
    rk_obs = float(fit_rk.params[1])
    rk_perms = [
        float(sm.OLS(y, design([1.0 if a in pair else 0.0 for a in p1])[0]).fit().params[1])
        for pair in combinations(sorted(F.AASET), 2)
    ]
    out["erap2_rk_binary"] = {
        "beta_D": rk_obs,
        "se_D": float(fit_rk.bse[1]),
        "r2": float(fit_rk.rsquared),
        "exact_two_residue_p_right": float(sum(1 for b in rk_perms if b >= rk_obs - 1e-12) / len(rk_perms)),
        "n_two_residue_sets": len(rk_perms),
    }

    X0, names0 = design(None, with_d=False)
    flat = sm.OLS(y, X0).fit(cov_type="HC1")
    out["flat_no_D"] = {
        "names": names0,
        "beta": flat.params.tolist(),
        "se": flat.bse.tolist(),
        "r2": float(flat.rsquared),
        "beta_G": float(flat.params[1]),
        "p_one_sided_G_negative": float(flat.pvalues[1] / 2 if flat.params[1] < 0 else 1 - flat.pvalues[1] / 2),
    }
    out["delta_r2_measured_vs_flat"] = out["erap2_class"]["r2"] - flat.rsquared

    residues = sorted(F.AASET)
    base = weights["erap2_class"]
    observed = out["erap2_class"]["beta_D"]
    shuffled = []
    for _ in range(N_SHUFFLE):
        vals = [base[a] for a in residues]
        rng.shuffle(vals)
        wmap = dict(zip(residues, vals))
        shuffled.append(sm.OLS(y, design([wmap[a] for a in p1])[0]).fit().params[1])
    shuffled = np.array(shuffled)
    out["n4_weight_shuffle"] = {
        "observed_beta_D": observed,
        "shuffle_mean": float(shuffled.mean()),
        "shuffle_sd": float(shuffled.std()),
        "p_right_tail": float((np.sum(shuffled >= observed) + 1) / (len(shuffled) + 1)),
        "p_two_sided_abs": float((np.sum(np.abs(shuffled) >= abs(observed)) + 1) / (len(shuffled) + 1)),
    }

    out["scalefree_shuffle"] = {
        enc: SH.weight_shuffle(
            y,
            p1,
            weights[enc],
            lambda d: design(d)[0],
            random.Random(SEED_SCALEFREE + offset),
            n_draws=N_SHUFFLE,
            keep_draws=enc.startswith("erap2"),
        )
        for offset, enc in enumerate(("erap2_class", "erap2_continuous", "erap1_continuous"))
    }
    return out


def deconvolve(usable, weights):
    counts = Counter(r["allele"] for r in usable)
    assigned = [r for r in usable if r["allele"] in VALIDATED]

    def rk(rows):
        return float(np.mean([r["p1"] in ("R", "K") for r in rows])) if rows else float("nan")

    out = {
        "genotype": GENOTYPE,
        "validated": sorted(VALIDATED),
        "per_allele_counts": {str(k): v for k, v in counts.items()},
        "n_assigned_validated": len(assigned),
        "rk_fraction_all_ligands": rk(usable),
        "rk_fraction_by_allele": {h: rk([r for r in usable if r["allele"] == h]) for h in GENOTYPE},
        "fits": {},
    }

    def one(rows, label, with_allele_fe):
        if len(rows) < 60:
            out["fits"][label] = {"n": len(rows), "skipped": "fewer than 60 ligands"}
            return
        y = np.array([r["y"] for r in rows])
        G = np.array([r["G_assigned"] for r in rows], dtype=float)
        L = np.array([r["length"] for r in rows], dtype=float)
        lw = np.array([r["log_wt"] for r in rows])
        others = [G, L, lw]
        names = ["G_assigned", "length", "log_wt"]
        if with_allele_fe:
            for h in sorted({r["allele"] for r in rows})[1:]:
                others.append(np.array([1.0 if r["allele"] == h else 0.0 for r in rows]))
                names.append(f"is_{h}")
        design = SH.design_from_columns(others)
        fit = sm.OLS(y, design(np.array([weights["erap2_class"][r["p1"]] for r in rows]))).fit(cov_type="HC1")
        fit_cont = sm.OLS(y, design(np.array([weights["erap2_continuous"][r["p1"]] for r in rows]))).fit(cov_type="HC1")
        out["fits"][label] = {
            "n": len(rows),
            "names": ["const", "D"] + names,
            "beta": fit.params.tolist(),
            "se": fit.bse.tolist(),
            "beta_D": float(fit.params[1]),
            "se_D": float(fit.bse[1]),
            "beta_D_continuous": float(fit_cont.params[1]),
            "se_D_continuous": float(fit_cont.bse[1]),
            "median_y": float(np.median(y)),
            "median_abs_y": float(np.median(np.abs(y))),
            "p_one_sided_D_positive": float(fit.pvalues[1] / 2 if fit.params[1] > 0 else 1 - fit.pvalues[1] / 2),
            "r2": float(fit.rsquared),
            "r2_continuous": float(fit_cont.rsquared),
            "rk_fraction": rk(rows),
            "shuffle": {
                enc: SH.weight_shuffle(
                    y, [r["p1"] for r in rows], weights[enc], design, random.Random(SEED_SCALEFREE + 50 + off), n_draws=N_SHUFFLE
                )
                for off, enc in enumerate(("erap2_class", "erap2_continuous"))
            },
        }

    one(assigned, "assigned_validated_allele_fe", True)
    one([r for r in usable if r["allele"] == "HLA-A*29:02"], "A2902_only", False)
    for h in sorted(VALIDATED):
        key = "per_allele_" + h.replace("HLA-", "").replace("*", "").replace(":", "")
        one([r for r in usable if r["allele"] == h], key, False)
    return out


def per_residue(usable):
    out = {}
    for a in sorted(F.AASET):
        vals = np.array([r["y"] for r in usable if r["p1"] == a])
        if len(vals) == 0:
            continue
        out[a] = {
            "n": int(len(vals)),
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
            "se": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else float("nan"),
        }
    by_mean = sorted(out, key=lambda a: -out[a]["mean"])
    by_median = sorted(out, key=lambda a: -out[a]["median"])
    for i, a in enumerate(by_mean, 1):
        out[a]["rank_by_mean"] = i
    for i, a in enumerate(by_median, 1):
        out[a]["rank_by_median"] = i
    return {
        "n_residues_observed": len(out),
        "order_by_mean_descending": by_mean,
        "order_by_median_descending": by_median,
        "by_residue": out,
    }


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    weights = F.load_weights()
    proteome = F.read_proteome(data_dir=data_dir)
    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    log = {"arms": {}}

    for arm, (folder, allele) in arm_dirs(data_dir).items():
        rows, fname = read_arm(folder)
        hits = F.locate_peptides([r["peptide"] for r in rows], proteome)
        precursor = {}
        for r in rows:
            placements = hits.get(r["peptide"], [])
            if len({(acc, start) for acc, start, _ in placements}) == 1 and placements[0][2] is not None:
                precursor[r["peptide"]] = placements[0][2] + r["peptide"]
        ranks = {}
        if precursor:
            df = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [allele]}, verbose=0)
            ranks = dict(zip(df.peptide, df.presentation_percentile))

        mature = sorted({r["peptide"] for r in rows})
        mature_ranks, prec_ranks = {}, {}
        for h in GENOTYPE:
            df_m = predictor.predict(peptides=mature, alleles={"s": [h]}, verbose=0)
            mature_ranks[h] = dict(zip(df_m.peptide, df_m.presentation_percentile))
            if precursor:
                df_p = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [h]}, verbose=0)
                prec_ranks[h] = dict(zip(df_p.peptide, df_p.presentation_percentile))

        def assign(pep):
            scored = sorted((mature_ranks[h].get(pep, 100.0), h) for h in GENOTYPE)
            (r1, h1), (r2, _) = scored[0], scored[1]
            return h1 if (r1 <= RANK_THRESHOLD and r2 >= MARGIN * r1) else None

        usable = []
        for r in rows:
            ext = precursor.get(r["peptide"])
            if ext is None or not np.isfinite(r["wt_abundance"]) or r["wt_abundance"] <= 0:
                continue
            rank = ranks.get(ext, 100.0)
            h = assign(r["peptide"])
            rank_h = prec_ranks.get(h, {}).get(ext, 100.0) if h else 100.0
            usable.append(
                {
                    **r,
                    "p1": r["peptide"][0],
                    "length": len(r["peptide"]),
                    "precursor_binder": int(rank <= RANK_THRESHOLD),
                    "G": int(rank > RANK_THRESHOLD and len(r["peptide"]) >= 9),
                    "allele": h,
                    "G_assigned": int(rank_h > RANK_THRESHOLD and len(r["peptide"]) >= 9),
                    "low_complexity": int(is_low_complexity(r["peptide"])),
                    "log_wt": float(np.log10(r["wt_abundance"])),
                }
            )

        res = {
            "file": fname,
            "n_rows_after_filters": len(rows),
            "n_usable": len(usable),
            "orientation_check_erap2_peptides": orientation_check(rows),
        }
        for mask_name, keep in (("unmasked", lambda r: True), ("masked", lambda r: not r["low_complexity"])):
            sub = [r for r in usable if keep(r)]
            res[mask_name] = fit_all(sub, weights, rng)
            res[mask_name]["n"] = len(sub)
        res["deconvolution"] = deconvolve(usable, weights)
        res["per_residue"] = per_residue(usable)
        log["arms"][arm] = res
        e = res["unmasked"]["erap2_continuous"]
        print(f"[SILAC {arm}] n={res['n_usable']} beta_D_cont={e['beta_D']:+.3f}")

    out_path = results_dir / "h1_silac_ko.json"
    out_path.write_text(json.dumps(log, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

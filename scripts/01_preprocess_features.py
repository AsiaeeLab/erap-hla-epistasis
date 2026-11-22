#!/usr/bin/env python3
"""Preprocess mono-allelic reference atlas: ligand features, allele scores T(h), and resampling nulls.

Usage:
    python3 scripts/01_preprocess_features.py --data-dir ./data/external --results-dir ./results
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import random
import statistics as st
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import features as F  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402

RANK_THRESHOLD = 2.0
B_BOOT = 500
B_DEPTH = 100
SEED = 20261023


def is_low_complexity(p: str) -> bool:
    """Flag homopolymers, >=50% single-residue dominance, >=4-mer runs, or >=60% 1-2-mer repeats."""
    n = len(p)
    counts = {a: p.count(a) for a in set(p)}
    if max(counts.values()) / n >= 0.5:
        return True
    run = best = 1
    for a, b in zip(p, p[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    if best >= 4:
        return True
    for period in (1, 2):
        for start in range(n - 2 * period + 1):
            motif = p[start : start + period]
            covered, j = 0, start
            while j + period <= n and p[j : j + period] == motif:
                covered += period
                j += period
            if covered / n >= 0.6:
                return True
    return False


def build_ligand_and_allele_tables(data_dir: Path, results_dir: Path) -> tuple[Path, Path]:
    t0 = time.time()
    weights = F.load_weights()
    mono = F.load_monoallelic(data_dir=data_dir)
    alleles = sorted(a for a in mono if not a.startswith("HLA-G"))
    proteome = F.read_proteome(data_dir=data_dir)
    all_peps = sorted({p for a in alleles for p in mono[a]})
    hits = F.locate_peptides(all_peps, proteome)
    print(f"Located {len(hits)}/{len(all_peps)} mono-allelic peptides ({time.time() - t0:.1f}s)", flush=True)

    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    ligand_rows = []
    allele_rows = []
    for i, allele in enumerate(alleles, 1):
        peps = mono[allele]
        precursor = {}
        for p in peps:
            placements = hits.get(p, [])
            if len({(acc, start) for acc, start, _ in placements}) == 1 and placements[0][2] is not None:
                precursor[p] = placements[0][2] + p
        ranks = {}
        if precursor:
            df = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [allele]}, verbose=0)
            ranks = dict(zip(df.peptide, df.presentation_percentile))
        prec_list = [precursor[p] for p in peps if p in precursor]
        n_binders = sum(1 for ext in prec_list if ranks.get(ext, 100.0) <= RANK_THRESHOLD)
        rho = n_binders / len(prec_list) if prec_list else float("nan")
        allele_rows.append(
            {
                "allele": allele,
                "n_ligands": len(peps),
                "pi_erap1": F.pi_h(peps, weights["erap1_continuous"]),
                "pi_erap1_class": F.pi_h(peps, weights["erap1_class"]),
                "pi_erap2_class": F.pi_h(peps, weights["erap2_class"]),
                "pi_erap2_continuous": F.pi_h(peps, weights["erap2_continuous"]),
                "pi_flat": F.pi_h(peps, weights["flat"]),
                "lambda": F.lambda_h(peps),
                "rho": rho,
                "rho_denominator": len(prec_list),
                "kappa": F.kappa_h(peps, weights["cterm"]),
            }
        )
        for p in peps:
            ext = precursor.get(p)
            rank = ranks.get(ext) if ext else None
            ligand_rows.append(
                {
                    "allele": allele,
                    "peptide": p,
                    "length": len(p),
                    "p1": p[0],
                    "pomega": p[-1],
                    "w_erap1": weights["erap1_continuous"][p[0]],
                    "w_erap1_class": weights["erap1_class"][p[0]],
                    "w_erap2_class": weights["erap2_class"][p[0]],
                    "w_erap2_cont": weights["erap2_continuous"][p[0]],
                    "v_cterm": weights["cterm"][p[-1]],
                    "precursor": ext or "",
                    "precursor_rank": "" if rank is None else f"{rank:.5f}",
                    "precursor_binder": "" if rank is None else int(rank <= RANK_THRESHOLD),
                    "low_complexity": int(is_low_complexity(p)),
                }
            )
        if i % 20 == 0 or i == len(alleles):
            print(f"  processed {i}/{len(alleles)} alleles ({time.time() - t0:.1f}s)", flush=True)

    for enzyme in ("erap1", "erap2"):
        key = "pi_erap1" if enzyme == "erap1" else "pi_erap2_class"
        fs = [F.AlleleFeatures(r["allele"], r["n_ligands"], r[key], r["lambda"], r["rho"], r["rho_denominator"]) for r in allele_rows]
        t_primary = F.combine(fs)
        t_sens = F.combine(fs, lambda_sign=-1.0)
        t_sec = F.combine_secondary(fs, {r["allele"]: r["kappa"] for r in allele_rows})
        for r in allele_rows:
            r[f"T_{enzyme}"] = t_primary[r["allele"]]
            r[f"T_{enzyme}_lambda_neg"] = t_sens[r["allele"]]
            r[f"Tprime_{enzyme}"] = t_sec[r["allele"]]

    lig_out = results_dir / "ligand_features.tsv.gz"
    with gzip.open(lig_out, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ligand_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(ligand_rows)

    all_out = results_dir / "allele_features.tsv"
    with open(all_out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(allele_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(allele_rows)

    print(f"Wrote {lig_out.name} ({len(ligand_rows)} rows) and {all_out.name} ({len(allele_rows)} alleles)")
    return lig_out, all_out


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def run_feature_nulls(lig_path: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    by_allele = {}
    with gzip.open(lig_path, "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            by_allele.setdefault(r["allele"], []).append(
                (
                    float(r["w_erap1"]),
                    float(r["w_erap2_class"]),
                    int(r["length"]),
                    None if r["precursor_binder"] == "" else int(r["precursor_binder"]),
                    int(r["low_complexity"]),
                )
            )
    alleles = sorted(by_allele)

    def t_of(sample, w_index):
        feats = []
        for a, ligs in sample.items():
            n = len(ligs)
            pi = sum(x[w_index] for x in ligs) / n
            lam = sum(1 for x in ligs if x[2] >= 10) / n
            res = [x[3] for x in ligs if x[3] is not None]
            rho = (sum(res) / len(res)) if res else float("nan")
            feats.append(F.AlleleFeatures(a, n, pi, lam, rho, n))
        return F.combine(feats)

    out = {}
    for enzyme, w_index in (("erap1", 0), ("erap2", 1)):
        observed = t_of(by_allele, w_index)
        boots = {a: [] for a in alleles}
        for _ in range(B_BOOT):
            sample = {a: [by_allele[a][rng.randrange(len(by_allele[a]))] for _ in range(len(by_allele[a]))] for a in alleles}
            t = t_of(sample, w_index)
            for a in alleles:
                boots[a].append(t[a])
        boot_se = {a: st.pstdev(boots[a]) for a in alleles}
        spread_sd = st.pstdev([observed[a] for a in alleles])
        spread_iqr = st.quantiles([observed[a] for a in alleles], n=4)[2] - st.quantiles([observed[a] for a in alleles], n=4)[0]
        ratio = spread_sd / st.median(list(boot_se.values()))

        n_floor = min(len(by_allele[a]) for a in alleles)
        depth_corrs, depth_t = [], {a: [] for a in alleles}
        for _ in range(B_DEPTH):
            sample = {a: rng.sample(by_allele[a], n_floor) for a in alleles}
            t = t_of(sample, w_index)
            for a in alleles:
                depth_t[a].append(t[a])
            depth_corrs.append(spearman([observed[a] for a in alleles], [t[a] for a in alleles]))

        out[enzyme] = {
            "observed_T": observed,
            "across_allele_sd": spread_sd,
            "across_allele_iqr": spread_iqr,
            "median_within_allele_bootstrap_se": st.median(list(boot_se.values())),
            "max_within_allele_bootstrap_se": max(boot_se.values()),
            "spread_to_noise_ratio": ratio,
            "bootstrap_se": boot_se,
            "depth_floor_n": n_floor,
            "depth_spearman_median": st.median(depth_corrs),
            "depth_spearman_min": min(depth_corrs),
            "depth_matched_T_median": {a: st.median(depth_t[a]) for a in alleles},
        }
        print(f"[{enzyme}] SNR={ratio:.1f}, depth_rho={st.median(depth_corrs):.3f} (floor n={n_floor})")

    out_path = results_dir / "feature_nulls.json"
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    results_dir = resolve_results_dir(args.results_dir)
    lig_path, _ = build_ligand_and_allele_tables(data_dir, results_dir)
    run_feature_nulls(lig_path, results_dir)


if __name__ == "__main__":
    main()

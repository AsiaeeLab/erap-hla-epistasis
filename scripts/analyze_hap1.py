#!/usr/bin/env python3
"""Shapiro HAP1 isogenic ERAP1-knockout vs. wild-type DIA immunopeptidome + B2M-KO sensitivity."""

from __future__ import annotations

import csv
import importlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openpyxl
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import shuffle as SH  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402

GENOTYPE = ["HLA-A*02:01", "HLA-B*40:01", "HLA-C*03:04"]
Q_MAX = 0.01
RANK_THRESHOLD, MARGIN = 2.0, 2.0
N_SHUFFLE = 1000
SEED = 20261023
SEED_SCALEFREE = 20261024

SAMPLES = {
    "ERAP1_KO": [
        "20201211_DIA_COL032-00407_00408-HLAIp_R04",
        "20201211_DIA_COL032-00407_00408-HLAIp_R03",
        "20201211_DIA_COL032-00409_00410-HLAIp_R03",
        "20201211_DIA_COL032-00409_00410-HLAIp_R04",
        "20201211_DIA_COL032-00411_00412-HLAIp_R03",
        "20201211_DIA_COL032-00411_00412-HLAIp_R04",
    ],
    "WT": [
        "20201127_DIA_COL032-00274_00275_00276_00277_00278-HLAIp_R03",
        "20201127_DIA_COL032-00274_00275_00276_00277_00278-HLAIp_R04",
        "20201127_DIA_COL032-00284_00285_00286_00287_00288-HLAIp_R04",
        "20201127_DIA_COL032-00284_00285_00286_00287_00288-HLAIp_R03",
        "20201127_DIA_COL032-00279_00280_00281_00282_00283-HLAIp_R04",
        "20201127_DIA_COL032-00279_00280_00281_00282_00283-HLAIp_R03",
    ],
}


def is_low_complexity(p: str) -> bool:
    return importlib.import_module("01_preprocess_features").is_low_complexity(p)


def biological(run_name: str) -> str:
    return run_name.rsplit("_R", 1)[0] if "_R" in run_name else run_name


def load_b2m_runs(raw_xlsx: Path) -> set[str]:
    wb = openpyxl.load_workbook(raw_xlsx, read_only=True)
    ws = wb["immunopep_library_search"] if "immunopep_library_search" in wb.sheetnames else wb.active
    b2m = set()
    for row in ws.iter_rows(values_only=True):
        if row and str(row[0]).strip().upper() == "B2M" and len(row) >= 3 and row[2]:
            b2m.add(str(row[2]).strip())
    return b2m


def load(dia_path: Path, raw_xlsx: Path):
    wanted = {r: g for g, rs in SAMPLES.items() for r in rs}
    b2m_runs = load_b2m_runs(raw_xlsx)
    per = defaultdict(lambda: defaultdict(float))
    b2m_peptides = set()
    with open(dia_path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            run = row["Run"]
            try:
                if float(row["Q.Value"]) > Q_MAX:
                    continue
                q = float(row["Precursor.Normalised"])
            except (TypeError, ValueError):
                continue
            seq = row["Stripped.Sequence"].strip().upper()
            if not (8 <= len(seq) <= 14) or set(seq) - F.AASET or q <= 0:
                continue
            if any(run == b or run.startswith(b) for b in b2m_runs):
                b2m_peptides.add(seq)
            group = wanted.get(run)
            if group is None:
                hit = [r for r in wanted if run.startswith(r) or r.startswith(run)]
                if len(hit) != 1:
                    continue
                group = wanted[hit[0]]
            per[seq][run] += q
    return per, wanted, b2m_peptides


def fit(rows, rng, w, with_allele_fe):
    y = np.array([r["y"] for r in rows])
    D = np.array([r["D"] for r in rows])
    G = np.array([r["G_star"] for r in rows])
    L = np.array([r["length"] for r in rows], dtype=float)
    ab = np.array([np.log10(r["wt_abundance"]) for r in rows])
    dep = np.array([np.log10(r["n_obs"]) for r in rows])
    cols, names = [D, G, L, ab], ["D", "G_star", "length", "log_wt"]
    if with_allele_fe:
        for a in sorted({r["allele"] for r in rows if r["allele"]})[1:]:
            cols.append(np.array([1.0 if r["allele"] == a else 0.0 for r in rows]))
            names.append(f"is_{a}")
    f = sm.OLS(y, sm.add_constant(np.column_stack(cols))).fit(cov_type="HC1")
    fd = sm.OLS(y, sm.add_constant(np.column_stack(cols + [dep]))).fit(cov_type="HC1")

    residues = sorted(F.AASET)
    sh = []
    for _ in range(N_SHUFFLE):
        vals = [w["erap1_continuous"][a] for a in residues]
        rng.shuffle(vals)
        wm = dict(zip(residues, vals))
        sh.append(sm.OLS(y, sm.add_constant(np.column_stack([np.array([wm[r["peptide"][0]] for r in rows])] + cols[1:]))).fit().params[1])
    sh = np.array(sh)
    scalefree = SH.weight_shuffle(
        y, [r["peptide"][0] for r in rows], w["erap1_continuous"], SH.design_from_columns(cols[1:]), random.Random(SEED_SCALEFREE), n_draws=N_SHUFFLE
    )
    masked = [r for r in rows if not r["low_complexity"]]
    beta_masked = None
    if len(masked) >= 60:
        colsm = [
            np.array([r["D"] for r in masked]),
            np.array([r["G_star"] for r in masked]),
            np.array([r["length"] for r in masked], dtype=float),
            np.array([np.log10(r["wt_abundance"]) for r in masked]),
        ]
        if with_allele_fe:
            for a in sorted({r["allele"] for r in masked if r["allele"]})[1:]:
                colsm.append(np.array([1.0 if r["allele"] == a else 0.0 for r in masked]))
        beta_masked = float(sm.OLS(np.array([r["y"] for r in masked]), sm.add_constant(np.column_stack(colsm))).fit().params[1])

    return {
        "n": len(rows),
        "scalefree_shuffle": scalefree,
        "shuffle_p_right_tail": float((np.sum(sh >= f.params[1]) + 1) / (len(sh) + 1)),
        "names": ["const"] + names,
        "beta": f.params.tolist(),
        "beta_D": float(f.params[1]),
        "se_D": float(f.bse[1]),
        "p_two_sided_D": float(f.pvalues[1]),
        "beta_G_star": float(f.params[2]),
        "se_G_star": float(f.bse[2]),
        "r2": float(f.rsquared),
        "shuffle_p_two_sided": float((np.sum(np.abs(sh) >= abs(f.params[1])) + 1) / (len(sh) + 1)),
        "depth_adjusted_beta_D": float(fd.params[1]),
        "beta_D_masked": beta_masked,
        "median_y": float(np.median(y)),
        "median_abs_y": float(np.median(np.abs(y))),
    }


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    w = F.load_weights()
    per, wanted, b2m_peps = load(data_dir / "PXD056426" / "Search_results_DIA.tsv", data_dir / "PXD056426" / "Raw_file_list.xlsx")
    used_runs = sorted({r for d in per.values() for r in d})
    complete = [p for p, d in per.items() if all(r in d for r in used_runs)]
    totals = {r: sum(per[p][r] for p in complete) for r in used_runs}
    med = np.median(list(totals.values()))
    scale = {r: med / totals[r] for r in used_runs}

    proteome = F.read_proteome(data_dir=data_dir)
    hits = F.locate_peptides(sorted(per), proteome)
    upstream = {
        p: hits[p][0][2]
        for p in per
        if len({(a, s) for a, s, _ in hits.get(p, [])}) == 1 and hits[p][0][2] is not None
    }

    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    peps = sorted(per)
    ranks = {
        allele: dict(zip(*(lambda d: (d.peptide, d.presentation_percentile))(predictor.predict(peptides=peps, alleles={"s": [allele]}, verbose=0))))
        for allele in GENOTYPE
    }

    def assign(p):
        scored = sorted((ranks[a].get(p, 100.0), a) for a in GENOTYPE)
        (r1, h1), (r2, _) = scored[0], scored[1]
        return h1 if (r1 <= RANK_THRESHOLD and r2 >= MARGIN * r1) else None

    def grp(run_name):
        g = wanted.get(run_name)
        if g:
            return g
        for gg, rs in SAMPLES.items():
            if any(run_name.startswith(x) or x.startswith(run_name) for x in rs):
                return gg
        return None

    rows = []
    for p, d in per.items():
        ko = [v * scale[r] for r, v in d.items() if grp(r) == "ERAP1_KO"]
        wt = [v * scale[r] for r, v in d.items() if grp(r) == "WT"]
        if len(ko) < 2 or len(wt) < 2 or p not in upstream:
            continue
        rows.append(
            {
                "peptide": p,
                "y": float(np.log2(np.mean(ko) / np.mean(wt))),
                "wt_abundance": float(np.mean(wt)),
                "allele": assign(p),
                "n_bio_ko": len({biological(r) for r in d if grp(r) == "ERAP1_KO"}),
                "n_bio_wt": len({biological(r) for r in d if grp(r) == "WT"}),
                "D": w["erap1_continuous"][p[0]],
                "G_star": w["erap1_continuous"][upstream[p]],
                "length": len(p),
                "low_complexity": int(is_low_complexity(p)),
                "n_obs": len(ko) + len(wt),
                "in_b2m_ko": int(p in b2m_peps),
            }
        )

    Dv = np.array([r["D"] for r in rows])
    out = {
        "n_rows": len(rows),
        "n_study_peptides": len(per),
        "n_b2m_ko_overlap_study": len(set(per) & b2m_peps),
        "testability": {"sd": float(Dv.std()), "frac_ge_0.5": float(np.mean(Dv >= 0.5)), "passes": bool(Dv.std() >= 0.15 and np.mean(Dv >= 0.5) >= 0.05)},
        "per_allele_counts": {str(k): v for k, v in Counter(r["allele"] for r in rows).items()},
        "fits": {},
    }
    sets = {"pooled": [r for r in rows if r["allele"]], "pooled_all_peptides": rows}
    for a in GENOTYPE:
        sets[a] = [r for r in rows if r["allele"] == a]
    for label, sub in sets.items():
        out["fits"][label] = fit(sub, rng, w, with_allele_fe=label.startswith("pooled")) if len(sub) >= 60 else {"n": len(sub), "skipped": "fewer than 60 ligands"}

    bio = [r for r in rows if r["n_bio_ko"] >= 2 and r["n_bio_wt"] >= 2]
    bio_assigned = [r for r in bio if r["allele"]]
    out["biological_replicate_filter"] = {
        "rule": "at least two distinct biological preparations quantified in each arm",
        "n_all_runs_rule": len(rows),
        "n_all_biological_rule": len(bio),
        "n_assigned_runs_rule": len([r for r in rows if r["allele"]]),
        "n_assigned_biological_rule": len(bio_assigned),
    }
    for label, sub in (("pooled_biological", bio_assigned), ("pooled_all_peptides_biological", bio)):
        out["fits"][label] = fit(sub, rng, w, with_allele_fe=True) if len(sub) >= 60 else {"n": len(sub), "skipped": "fewer than 60 ligands"}

    no_b2m_assigned = [r for r in rows if r["allele"] and not r["in_b2m_ko"]]
    no_b2m_b40 = [r for r in no_b2m_assigned if r["allele"] == "HLA-B*40:01"]
    out["b2m_exclusion"] = {
        "n_study_peptides": len(per),
        "n_b2m_ko_overlap": len(set(per) & b2m_peps),
        "pooled": fit(no_b2m_assigned, random.Random(SEED), w, with_allele_fe=True),
        "HLA-B*40:01": fit(no_b2m_b40, random.Random(SEED), w, with_allele_fe=False),
    }
    print(f"[HAP1] pooled n={out['fits']['pooled']['n']} beta_D={out['fits']['pooled']['beta_D']:+.3f}; B2M-excl n={out['b2m_exclusion']['pooled']['n']} beta_D={out['b2m_exclusion']['pooled']['beta_D']:+.3f}")

    out_path = results_dir / "h7_hap1.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

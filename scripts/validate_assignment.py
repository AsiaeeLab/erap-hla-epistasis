#!/usr/bin/env python3
"""Hidden-label mono-allelic mixture resampling to benchmark HLA-I allele assignment."""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import features as F  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402

RANK_THRESHOLD = 2.0
MARGIN = 2.0
B = 100
SEED = 20261023

GENOTYPES = {
    "KO_donor": ["HLA-A*29:02", "HLA-A*03:01", "HLA-B*40:01", "HLA-B*44:03", "HLA-C*16:01", "HLA-C*03:04"],
    "A375": ["HLA-A*01:01", "HLA-A*02:01", "HLA-B*44:03", "HLA-B*57:01", "HLA-C*06:02", "HLA-C*16:02"],
    "HAP1": ["HLA-A*02:01", "HLA-B*40:01", "HLA-C*03:04"],
    "PF97387": ["HLA-A*29:02", "HLA-B*44:03", "HLA-C*16:01"],
}


def observed_yields(results_dir: Path):
    def load(name):
        p = results_dir / name
        return json.loads(p.read_text()) if p.exists() else None

    def clean(counts):
        return {k: int(v) for k, v in (counts or {}).items() if k and k != "None"}

    out = {}
    silac = load("h1_silac_ko.json")
    if silac:
        a29, w632 = Counter(), Counter()
        for arm_name, arm in silac.get("arms", {}).items():
            cnts = clean(arm.get("deconvolution", {}).get("per_allele_counts"))
            if arm_name.startswith("A29_"):
                a29.update(cnts)
            elif arm_name.startswith("W632_"):
                w632.update(cnts)
        if a29:
            out["KO_donor"] = dict(a29)
        if w632:
            out["KO_donor_W632"] = dict(w632)
    for key, fname, getter in (
        ("A375", "h5_a375.json", lambda d: d.get("per_allele_counts")),
        ("HAP1", "h7_hap1.json", lambda d: d.get("per_allele_counts")),
        ("PF97387", "pf_transduction.json", lambda d: d.get("contrasts", {}).get("mock_over_erap2", {}).get("per_allele_counts")),
    ):
        d = load(fname)
        if d:
            c = clean(getter(d))
            if c:
                out[key] = c
    return out


def measure(covered, mono, assign, draw_n, rng):
    per_allele = defaultdict(lambda: {"tp": [], "assigned": [], "truth": [], "unassigned": []})
    confusion = Counter()
    for _ in range(B):
        truth = {}
        for a in covered:
            if draw_n[a] <= 0:
                continue
            for p in rng.sample(mono[a], draw_n[a]):
                truth.setdefault(p, []).append(a)
        calls = {p: assign(p) for p in truth}
        tp, assigned, truth_n, unassigned = Counter(), Counter(), Counter(), Counter()
        for p, true_alleles in truth.items():
            call = calls[p]
            for a in true_alleles:
                truth_n[a] += 1
            if call is None:
                for a in true_alleles:
                    unassigned[a] += 1
                confusion[(true_alleles[0], "unassigned")] += 1
                continue
            assigned[call] += 1
            if call in true_alleles:
                tp[call] += 1
            confusion[(true_alleles[0], call)] += 1
        for a in covered:
            per_allele[a]["tp"].append(tp[a])
            per_allele[a]["assigned"].append(assigned[a])
            per_allele[a]["truth"].append(truth_n[a])
            per_allele[a]["unassigned"].append(unassigned[a])

    res = {"alleles": {}}
    for a in covered:
        d = per_allele[a]
        prec = [t / s if s else float("nan") for t, s in zip(d["tp"], d["assigned"])]
        rec = [t / n if n else float("nan") for t, n in zip(d["tp"], d["truth"])]
        res["alleles"][a] = {
            "precision_median": st.median(prec),
            "recall_median": st.median(rec),
            "unassigned_fraction_median": st.median([u / n if n else float("nan") for u, n in zip(d["unassigned"], d["truth"])]),
            "passes_0.50_rule": bool(st.median(prec) >= 0.50 and st.median(rec) >= 0.50),
        }
    res["confusion"] = {f"{k[0]}->{k[1]}": v for k, v in sorted(confusion.items())}
    return res


def run(data_dir: Path, results_dir: Path) -> Path:
    rng = random.Random(SEED)
    mono = F.load_monoallelic(data_dir=data_dir)
    obs_yields = observed_yields(results_dir)
    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    out = {}

    for name, genotype in GENOTYPES.items():
        covered = [a for a in genotype if a in mono]
        missing = [a for a in genotype if a not in mono]
        peptides = sorted({p for a in covered for p in mono[a]})
        ranks = {
            allele: dict(zip(*(lambda d: (d.peptide, d.presentation_percentile))(predictor.predict(peptides=peptides, alleles={"s": [allele]}, verbose=0))))
            for allele in genotype
        }

        def assign(pep):
            scored = sorted((ranks[a].get(pep, 100.0), a) for a in genotype)
            (r1, h1), (r2, _) = scored[0], scored[1]
            return h1 if (r1 <= RANK_THRESHOLD and r2 >= MARGIN * r1) else None

        n_floor = min(len(mono[a]) for a in covered)
        regimes = {"equal": {a: n_floor for a in covered}}
        obs_map = {"matched": obs_yields.get(name)}
        if name == "KO_donor" and "KO_donor_W632" in obs_yields:
            obs_map["matched_w632"] = obs_yields["KO_donor_W632"]
        for reg_name, observed in obs_map.items():
            if not observed:
                continue
            denom = sum(observed.get(a, 0) for a in covered)
            if denom > 0:
                max_total = min(int(len(mono[a]) * denom / observed[a]) for a in covered if observed.get(a, 0) > 0)
                target_total = min(n_floor * len(covered), max_total)
                regimes[reg_name] = {a: min(len(mono[a]), int(round(target_total * observed.get(a, 0) / denom))) for a in covered}
        res_by_regime = {}
        for regime, draw_n in regimes.items():
            res_by_regime[regime] = measure(covered, mono, assign, draw_n, rng)
            res_by_regime[regime]["draw_n"] = draw_n
        out[name] = {
            "genotype": genotype,
            "alleles_without_reference_set": missing,
            "n_per_allele": n_floor,
            "regimes": res_by_regime,
            "alleles": res_by_regime["equal"]["alleles"],
            "confusion_counts_summed_over_resamples": res_by_regime["equal"]["confusion"],
        }
        print(f"[Deconv] {name} (floor={n_floor}) validated={sum(1 for a in covered if out[name]['alleles'][a]['passes_0.50_rule'])}/{len(covered)}")

    out_path = results_dir / "assignment_validation.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_data_dir(), resolve_results_dir())


if __name__ == "__main__":
    main()

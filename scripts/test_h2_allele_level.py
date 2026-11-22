#!/usr/bin/env python3
"""Exact permutation tests of T(h) vs. per-allele perturbation response in multi-allelic lines."""

from __future__ import annotations

import csv
import json
import sys
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import resolve_results_dir  # noqa: E402

SYSTEMS = {
    "KO_donor_W632_rep1_ERAP2": {
        "file": "h1_silac_ko.json",
        "enzyme": "erap2",
        "get_fit": lambda d, key: d["arms"]["W632_rep1"]["deconvolution"]["fits"][key],
        "beta_key": "beta_D_continuous",
        "alleles": {
            "HLA-A*29:02": "per_allele_A2902",
            "HLA-A*03:01": "per_allele_A0301",
            "HLA-B*40:01": "per_allele_B4001",
            "HLA-B*44:03": "per_allele_B4403",
        },
    },
    "KO_donor_W632_rep2_ERAP2": {
        "file": "h1_silac_ko.json",
        "enzyme": "erap2",
        "get_fit": lambda d, key: d["arms"]["W632_rep2"]["deconvolution"]["fits"][key],
        "beta_key": "beta_D_continuous",
        "alleles": {
            "HLA-A*29:02": "per_allele_A2902",
            "HLA-A*03:01": "per_allele_A0301",
            "HLA-B*40:01": "per_allele_B4001",
            "HLA-B*44:03": "per_allele_B4403",
        },
    },
    "HAP1_ERAP1_knockout": {
        "file": "h7_hap1.json",
        "enzyme": "erap1",
        "get_fit": lambda d, key: d["fits"][key],
        "beta_key": "beta_D",
        "alleles": {"HLA-A*02:01": "HLA-A*02:01", "HLA-B*40:01": "HLA-B*40:01", "HLA-C*03:04": "HLA-C*03:04"},
    },
    "A375_ERAP1_allotype": {
        "file": "h5_a375.json",
        "enzyme": "erap1",
        "get_fit": lambda d, key: d["fits"][key],
        "beta_key": "beta_D_star",
        "alleles": {
            "HLA-A*01:01": "per_allele_A0101",
            "HLA-A*02:01": "per_allele_A0201",
            "HLA-B*44:03": "per_allele_B4403",
            "HLA-B*57:01": "per_allele_B5701",
        },
    },
}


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
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def exact_permutation_p(xs, ys):
    obs = spearman(xs, ys)
    perms = list(permutations(range(len(ys))))
    rhos = [spearman(xs, [ys[i] for i in p]) for p in perms]
    at_least = sum(1 for r in rhos if r >= obs - 1e-12)
    return {
        "rho": obs,
        "n_labelings": len(perms),
        "n_at_least_observed": at_least,
        "p_exact_one_sided": at_least / len(perms),
        "smallest_attainable_p": 1 / len(perms),
        "can_reach_0.05": bool(1 / len(perms) <= 0.05),
    }


def run(results_dir: Path) -> Path:
    feats = {row["allele"]: row for row in csv.DictReader((results_dir / "allele_features.tsv").open(), delimiter="\t")}
    out = {"what": "Allele-level correspondence between T(h) and per-allele perturbation response", "systems": {}}
    for name, cfg in SYSTEMS.items():
        d = json.loads((results_dir / cfg["file"]).read_text())
        rows = []
        for allele, key in cfg["alleles"].items():
            try:
                fit_obj = cfg["get_fit"](d, key)
                beta = fit_obj[cfg["beta_key"]]
                med_abs = fit_obj["median_abs_y"]
                n_lig = fit_obj["n"]
            except (KeyError, TypeError):
                continue
            f = feats.get(allele)
            if f is None or beta is None or med_abs is None:
                continue
            rows.append({"allele": allele, "n": int(n_lig), "T": float(f[f"T_{cfg['enzyme']}"]), "R_median_abs_y": float(med_abs), "beta_D": float(beta)})
        res = {"enzyme": cfg["enzyme"], "n_alleles_with_both": len(rows), "alleles": rows}
        if len(rows) >= 3:
            ts = [r["T"] for r in rows]
            by_r = exact_permutation_p(ts, [r["R_median_abs_y"] for r in rows])
            by_b = exact_permutation_p(ts, [r["beta_D"] for r in rows])
            res["endpoint_R_median_abs_y"] = by_r
            res["endpoint_beta_D"] = by_b
            res.update(by_b)
        out["systems"][name] = res
        if "endpoint_R_median_abs_y" in res:
            print(f"[H2 {name}] R_rho={res['endpoint_R_median_abs_y']['rho']:+.3f} (p={res['endpoint_R_median_abs_y']['p_exact_one_sided']:.3f})")
    out_path = results_dir / "h2_allele_level.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_results_dir())


if __name__ == "__main__":
    main()

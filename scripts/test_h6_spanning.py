#!/usr/bin/env python3
"""Repertoire P1 spanning across 92 classical HLA-I alleles and 7 curated allele-enzyme pairs."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DEFAULT_WEIGHTS, resolve_results_dir  # noqa: E402

PAIRS = [
    ("HLA-B*27:05", "erap1", True),
    ("HLA-B*51:01", "erap1", True),
    ("HLA-C*06:02", "erap1", True),
    ("HLA-A*29:02", "erap2", True),
    ("HLA-B*51:01", "erap2", False),
    ("HLA-B*52:01", "erap1", False),
    ("HLA-B*52:01", "erap2", False),
]


def favorable_sets():
    sets = {"erap1": set(), "erap2": set()}
    rows = [l.rstrip("\n").split("\t") for l in DEFAULT_WEIGHTS.open() if not l.startswith("#")]
    hdr, body = rows[0], rows[1:]
    for r in body:
        d = dict(zip(hdr, r))
        for e in ("erap1", "erap2"):
            if d[f"class_{e}"] == "favorable":
                sets[e].add(d["residue"])
    return sets


def run(results_dir: Path) -> Path:
    fav = favorable_sets()
    p1 = {}
    with gzip.open(results_dir / "ligand_features.tsv.gz", "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            p1.setdefault(r["allele"], Counter())[r["p1"]] += 1

    S = {e: {} for e in fav}
    for allele, counts in p1.items():
        n = sum(counts.values())
        for e, s in fav.items():
            S[e][allele] = sum(counts[a] for a in s) / n

    pct = {}
    for e in fav:
        vals = sorted(S[e].values())
        for allele, v in S[e].items():
            pct[(allele, e)] = 100.0 * sum(1 for x in vals if x <= v) / len(vals)

    rows = [
        {"allele": allele, "enzyme": enzyme, "reported": reported, "S": S[enzyme][allele], "percentile": pct[(allele, enzyme)]}
        for allele, enzyme, reported in PAIRS
    ]
    rows.sort(key=lambda r: -r["percentile"])
    obs = sum(r["percentile"] for r in rows if r["reported"])
    stats = [sum(c) for c in itertools.combinations([r["percentile"] for r in rows], 4)]
    p = sum(1 for s in stats if s >= obs) / len(stats)

    b51_e1, b51_e2 = pct[("HLA-B*51:01", "erap1")], pct[("HLA-B*51:01", "erap2")]
    b52 = {e: pct[("HLA-B*52:01", e)] for e in fav}
    out = {
        "pairs": rows,
        "observed_sum_of_positive_percentiles": obs,
        "exact_permutation_p_one_sided": p,
        "n_labelings": len(stats),
        "top4_are_the_reported_pairs": all(r["reported"] for r in rows[:4]),
        "within_allele_B5101_erap1_gt_erap2": {"erap1_pct": b51_e1, "erap2_pct": b51_e2, "passes": b51_e1 > b51_e2},
        "B5201_below_median": {e: {"pct": b52[e], "passes": b52[e] < 50.0} for e in fav},
        "verdict": "PASS" if (p <= 0.05 and b51_e1 > b51_e2 and all(v < 50.0 for v in b52.values())) else "INCONCLUSIVE",
    }
    print(f"[Spanning] p={p:.3f} (reported mean {sum(r['percentile'] for r in rows if r['reported'])/4:.1f} vs unrep {sum(r['percentile'] for r in rows if not r['reported'])/3:.1f})")
    out_path = results_dir / "h6_spanning.json"
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out_path


def main() -> None:
    run(resolve_results_dir())


if __name__ == "__main__":
    main()

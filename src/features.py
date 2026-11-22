"""Allele-level and ligand-level ERAP trimming features and reference sequence indexing.

Three allele-level components computed solely from mono-allelic reference repertoires
and the reviewed human proteome:

    pi_h      destruction susceptibility: P1 frequencies weighted by enzyme cleavage rate
    lambda_h  length headroom: fraction of ligands with length >= 10 amino acids
    rho_h     precursor self-sufficiency: fraction whose +1 N-extended precursor binds h

T(h) combines these three standardized components with fixed signs (+, +, -) and equal weights.
"""

from __future__ import annotations

import bz2
import csv
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from config import DEFAULT_WEIGHTS, resolve_monoallelic_path, resolve_proteome_path

AA = "ACDEFGHIKLMNPQRSTVWY"
AASET = frozenset(AA)
MIN_LEN, MAX_LEN = 8, 14
CLASS_VALUE = {"favorable": 1.0, "neutral": 0.5, "refractory": 0.0}


def load_monoallelic(
    path: Path | None = None,
    min_len: int = MIN_LEN,
    max_len: int = MAX_LEN,
    data_dir: Path | None = None,
):
    """Mono-allelic ligands per allele, deduplicated, length- and alphabet-filtered."""
    src = path or resolve_monoallelic_path(data_dir)
    out: dict[str, set[str]] = defaultdict(set)
    with bz2.open(src, "rt") as fh:
        for row in csv.DictReader(fh):
            if row["format"] != "MONOALLELIC" or row["mhc_class"] != "I":
                continue
            pep = row["peptide"].strip().upper()
            if not (min_len <= len(pep) <= max_len) or set(pep) - AASET:
                continue
            out[row["hla"].strip()].add(pep)
    return {allele: sorted(peps) for allele, peps in out.items()}


def read_proteome(path: Path | None = None, data_dir: Path | None = None):
    """Read [(accession, sequence)] tuples from a UniProt FASTA."""
    src = path or resolve_proteome_path(data_dir)
    entries, acc, chunks = [], None, []
    with open(src) as fh:
        for line in fh:
            if line.startswith(">"):
                if acc is not None:
                    entries.append((acc, "".join(chunks)))
                parts = line[1:].split("|")
                acc = parts[1] if len(parts) > 2 else line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
    if acc is not None:
        entries.append((acc, "".join(chunks)))
    return entries


def build_prefix_index(peptides, k: int = MIN_LEN):
    """Build prefix index of length k for single-pass proteome matching."""
    return {p[:k] for p in peptides if len(p) >= k}


def locate_peptides(peptides, proteome, k: int = MIN_LEN):
    """Map peptide -> [(accession, start, upstream_residue)] by a single proteome pass.

    `start` is 0-based; `upstream_residue` is None when the peptide starts at position 0.
    """
    wanted = set(peptides)
    by_prefix: dict[str, list[str]] = defaultdict(list)
    for p in wanted:
        by_prefix[p[:k]].append(p)
    hits: dict[str, list[tuple[str, int, str | None]]] = defaultdict(list)
    for acc, seq in proteome:
        n = len(seq)
        for i in range(n - k + 1):
            cands = by_prefix.get(seq[i : i + k])
            if not cands:
                continue
            for pep in cands:
                end = i + len(pep)
                if end <= n and seq[i:end] == pep:
                    hits[pep].append((acc, i, seq[i - 1] if i > 0 else None))
    return hits


def p1_frequencies(peptides) -> dict[str, float]:
    counts = Counter(p[0] for p in peptides)
    total = sum(counts.values())
    return {a: counts.get(a, 0) / total for a in AA} if total else {a: 0.0 for a in AA}


def pi_h(peptides, weights: dict[str, float]) -> float:
    """Mean P1 destruction weight over ligands of allele h."""
    freqs = p1_frequencies(peptides)
    return sum(freqs[a] * weights[a] for a in AA)


def lambda_h(peptides, threshold: int = 10) -> float:
    """Fraction of ligands with length >= threshold."""
    if not peptides:
        return float("nan")
    return sum(1 for p in peptides if len(p) >= threshold) / len(peptides)


def rho_h(peptides, hits, precursor_is_binder) -> tuple[float, int]:
    """Fraction of uniquely mapped ligands whose +1 N-extended precursor binds h."""
    resolvable, binders = 0, 0
    for pep in peptides:
        placements = hits.get(pep, [])
        if len(placements) == 0 or len({(a, s) for a, s, _ in placements}) != 1:
            continue
        _, _, upstream = placements[0]
        if upstream is None:
            continue
        resolvable += 1
        if precursor_is_binder(upstream + pep):
            binders += 1
    return (binders / resolvable if resolvable else float("nan")), resolvable


def robust_z(values: dict[str, float]) -> dict[str, float]:
    """Median/IQR standardization across classical HLA-I alleles."""
    xs = [v for v in values.values() if v == v]
    med = statistics.median(xs)
    q1, q3 = (statistics.quantiles(xs, n=4)[0], statistics.quantiles(xs, n=4)[2])
    iqr = q3 - q1
    scale = iqr if iqr > 0 else (statistics.pstdev(xs) or 1.0)
    return {k: (v - med) / scale for k, v in values.items()}


@dataclass(frozen=True)
class AlleleFeatures:
    allele: str
    n_ligands: int
    pi: float
    lam: float
    rho: float
    rho_denominator: int


def combine(features: list[AlleleFeatures], lambda_sign: float = 1.0) -> dict[str, float]:
    """Composite trimming score T(h) = (z(pi) + lambda_sign * z(lambda) - z(rho)) / 3."""
    zp = robust_z({f.allele: f.pi for f in features})
    zl = robust_z({f.allele: f.lam for f in features})
    zr = robust_z({f.allele: f.rho for f in features})
    return {
        f.allele: (zp[f.allele] + lambda_sign * zl[f.allele] - zr[f.allele]) / 3
        for f in features
    }


def load_weights(path: Path = DEFAULT_WEIGHTS):
    """Load purified ERAP1/ERAP2 continuous, binned, and C-terminal weights."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                rows.append(line.rstrip("\n").split("\t"))
    header, body = rows[0], rows[1:]
    recs = [dict(zip(header, r)) for r in body]
    if {r["residue"] for r in recs} != AASET:
        raise ValueError("weight table must cover exactly the 20 standard residues")
    return {
        "erap1_continuous": {r["residue"]: float(r["w_erap1"]) for r in recs},
        "erap2_continuous": {r["residue"]: float(r["w_erap2"]) for r in recs},
        "erap1_class": {r["residue"]: CLASS_VALUE[r["class_erap1"]] for r in recs},
        "erap2_class": {r["residue"]: CLASS_VALUE[r["class_erap2"]] for r in recs},
        "cterm": {r["residue"]: float(r["v_cterm"]) for r in recs},
        "flat": {r["residue"]: 1.0 for r in recs},
    }


def kappa_h(peptides, cterm_weights: dict[str, float]) -> float:
    """Mean C-terminal anchor trimming modulation weight v_cterm."""
    if not peptides:
        return float("nan")
    counts = Counter(p[-1] for p in peptides)
    total = sum(counts.values())
    return sum(n / total * cterm_weights[a] for a, n in counts.items())


def combine_secondary(
    features: list[AlleleFeatures], kappa: dict[str, float], lambda_sign: float = 1.0
) -> dict[str, float]:
    """Four-term sensitivity score T'(h) incorporating C-terminal trimming weight."""
    zp = robust_z({f.allele: f.pi for f in features})
    zl = robust_z({f.allele: f.lam for f in features})
    zr = robust_z({f.allele: f.rho for f in features})
    zk = robust_z(kappa)
    return {
        f.allele: (zp[f.allele] + lambda_sign * zl[f.allele] - zr[f.allele] + zk[f.allele]) / 4
        for f in features
    }

"""Runtime path resolution via environment variables and CLI arguments."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "data" / "erap_weights.tsv"


def resolve_data_dir(explicit: str | Path | None = None) -> Path:
    """Resolve input dataset root from argument or DATA_DIR/DATA_CACHE env vars."""
    raw = explicit or os.environ.get("DATA_DIR") or os.environ.get("DATA_CACHE")
    if raw:
        return Path(raw).expanduser().resolve()
    return (REPO_ROOT / "data" / "external").resolve()


def resolve_results_dir(explicit: str | Path | None = None) -> Path:
    """Resolve output JSON/TSV results root from argument or RESULTS_DIR/RESULTS_CACHE."""
    raw = explicit or os.environ.get("RESULTS_DIR") or os.environ.get("RESULTS_CACHE")
    if raw:
        out = Path(raw).expanduser().resolve()
    else:
        out = (REPO_ROOT / "results").resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_fig_dir(explicit: str | Path | None = None) -> Path:
    """Resolve figure output directory from argument or FIG_DIR."""
    raw = explicit or os.environ.get("FIG_DIR")
    out = Path(raw).expanduser().resolve() if raw else (REPO_ROOT / "figures").resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_proteome_path(data_dir: Path | None = None) -> Path:
    """Locate reviewed canonical human Swiss-Prot FASTA."""
    env = os.environ.get("UNIPROT_FASTA")
    if env:
        p = Path(env).expanduser().resolve()
        if p.exists():
            return p
    base = data_dir or resolve_data_dir()
    candidates = [
        base / "reference" / "human_reviewed_canonical.fasta",
        base / "human_reviewed_canonical.fasta",
        REPO_ROOT / "data" / "reference" / "human_reviewed_canonical.fasta",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Human proteome FASTA not found. Run scripts/00_download_data.py or set UNIPROT_FASTA."
    )


def resolve_monoallelic_path(data_dir: Path | None = None) -> Path:
    """Locate curated MHCflurry mono-allelic reference atlas CSV (bz2)."""
    env = os.environ.get("MONOALLELIC_CSV")
    if env:
        p = Path(env).expanduser().resolve()
        if p.exists():
            return p
    base = data_dir or resolve_data_dir()
    for p in (
        base / "reference" / "ms.by_pmid.csv.bz2",
        base / "ms.by_pmid.csv.bz2",
    ):
        if p.exists():
            return p
    try:
        from mhcflurry import downloads

        return Path(downloads.get_path("data_curated", "ms.by_pmid.csv.bz2", test_exists=True))
    except Exception as exc:
        raise FileNotFoundError(
            "Mono-allelic MS dataset not found. Run scripts/00_download_data.py "
            "or `mhcflurry-downloads fetch data_curated`."
        ) from exc

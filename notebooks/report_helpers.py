"""Shared path resolution and JSON loader for standalone RMarkdown reports."""
from __future__ import annotations

import json
import os
from pathlib import Path


def resolve_roots():
    nb_dir = Path(__file__).resolve().parent
    repo_root = Path(os.environ.get("ERAP_REPO_ROOT", "") or nb_dir.parent)
    if not (repo_root / "src").exists() and (nb_dir.parent.parent / "src").exists():
        repo_root = nb_dir.parent.parent

    def _first_existing(env_keys, candidates):
        for k in env_keys:
            v = os.environ.get(k, "")
            if v and Path(v).exists():
                return Path(v)
        for c in candidates:
            if c.exists():
                return c
        return candidates[0]

    results_dir = _first_existing(
        ("RESULTS_CACHE", "RESULTS_DIR"),
        [nb_dir / "../results", repo_root / "results", repo_root / "code" / "data"],
    ).resolve()
    r1_dir = _first_existing(
        ("R1_RESULTS_DIR",),
        [repo_root / "code" / "data", results_dir],
    ).resolve()
    data_dir = _first_existing(
        ("DATA_CACHE", "DATA_DIR"),
        [nb_dir / "../data/external", repo_root / "data" / "external", repo_root / "data"],
    ).resolve()
    fig_dir = _first_existing(
        ("FIGURES_CACHE", "FIG_ROOT", "FIG_DIR"),
        [nb_dir / "../figures", repo_root / "figures", repo_root / "paper" / "figures"],
    ).resolve()
    tables_dir = _first_existing(
        ("TABLES_ROOT",),
        [nb_dir / "../tables", repo_root / "tables", repo_root / "paper" / "tables"],
    ).resolve()
    return {
        "repo": repo_root,
        "results": results_dir,
        "r1": r1_dir,
        "data": data_dir,
        "figures": fig_dir,
        "tables": tables_dir,
    }


def res_json(name: str) -> dict:
    roots = resolve_roots()
    search_dirs = [
        roots["r1"],
        roots["results"],
        roots["repo"] / "results",
        roots["repo"] / "code" / "data",
    ]
    for base in search_dirs:
        p = base / name
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"Result JSON not found: {name}")

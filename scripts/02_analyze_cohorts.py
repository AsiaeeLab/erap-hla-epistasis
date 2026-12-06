#!/usr/bin/env python3
"""Master cohort analysis runner for all 18 contrasts, deconvolution benchmarks, and sensitivities.

Usage:
    python3 scripts/02_analyze_cohorts.py --data-dir ./data/external --results-dir ./results
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_a375_allotype  # noqa: E402
import analyze_b27_haplotypes  # noqa: E402
import analyze_b51_ko  # noqa: E402
import analyze_gm_erap2  # noqa: E402
import analyze_hap1  # noqa: E402
import analyze_pf_transduction  # noqa: E402
import analyze_silac_ko  # noqa: E402
import sensitivity_checks  # noqa: E402
import test_h2_allele_level  # noqa: E402
import test_h6_spanning  # noqa: E402
import validate_assignment  # noqa: E402
from config import resolve_data_dir, resolve_results_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    results_dir = resolve_results_dir(args.results_dir)

    analyze_silac_ko.run(data_dir, results_dir)
    analyze_b51_ko.run(data_dir, results_dir)
    analyze_a375_allotype.run(data_dir, results_dir)
    analyze_hap1.run(data_dir, results_dir)
    analyze_pf_transduction.run(data_dir, results_dir)
    analyze_b27_haplotypes.run(data_dir, results_dir)
    analyze_gm_erap2.run(data_dir, results_dir)
    validate_assignment.run(data_dir, results_dir)
    test_h2_allele_level.run(results_dir)
    test_h6_spanning.run(results_dir)
    sensitivity_checks.run(data_dir, results_dir)
    # These entry points read their paths on import. Propagate this invocation's
    # resolved inputs and outputs, including when a new results directory is used.
    env = dict(os.environ, DATA_DIR=str(data_dir), RESULTS_DIR=str(results_dir), ERAP_OUT_DIR=str(results_dir))
    scripts = Path(__file__).resolve().parent
    for script in ("aranha_validation.py", "b51_submotif_and_sensitivities.py", "silac_tobit_and_dedup.py",
                   "build_authoritative_ledger.py", "05_coauthor_revision_analyses.py",
                   "discovery_sensitivities.py", "atlas_sensitivities.py"):
        subprocess.run([sys.executable, str(scripts / script)], env=env, check=True)


if __name__ == "__main__":
    main()

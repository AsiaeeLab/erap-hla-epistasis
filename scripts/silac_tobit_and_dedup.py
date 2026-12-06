#!/usr/bin/env python3
"""SILAC Tobit (left- and two-limit censored) sensitivity and WT>0 deduplication check
on DK1G8 and W6/32 captures.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import features as F  # noqa: E402
import erap_stats as ES  # noqa: E402
from config import resolve_data_dir
import analyze_silac_ko as SILAC  # noqa: E402

OUT = Path(os.environ.get("ERAP_OUT_DIR", "") or (REPO / "results"))


def read_arm_dedup_variants(folder: Path):
    """Return raw high-confidence 8-14-mer rows and compare buggy vs fixed WT>0 dedup."""
    path = next(folder.glob("*.txt"))
    raw = []
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t", quotechar='"')
        rcol = next(c for c in reader.fieldnames if c.strip().startswith("Abundance Ratio Light"))
        hcol = next(c for c in reader.fieldnames if c.strip().startswith("Abundances Grouped Heavy"))
        lcol = next(c for c in reader.fieldnames if c.strip().startswith("Abundances Grouped Light"))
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

            raw.append({
                "peptide": seq,
                "ratio": ratio,
                "y": float(np.log2(ratio)),
                "wt": num(hcol),
                "ko": num(lcol),
            })

    # Buggy Report 01 order: sort wt ascending (NaN last), deduplicate, THEN filter wt > 0
    buggy_sorted = sorted(raw, key=lambda r: (np.isnan(r["wt"]), r["wt"] if np.isfinite(r["wt"]) else 0.0))
    seen = {}
    for r in buggy_sorted:
        if r["peptide"] not in seen:
            seen[r["peptide"]] = r
    buggy_kept = [r for r in seen.values() if np.isfinite(r["wt"]) and r["wt"] > 0]

    # Fixed order: filter wt > 0 BEFORE ascending sort + deduplication
    wt_pos = [r for r in raw if np.isfinite(r["wt"]) and r["wt"] > 0]
    wt_pos_sorted = sorted(wt_pos, key=lambda r: r["wt"])
    fixed_kept = {}
    for r in wt_pos_sorted:
        if r["peptide"] not in fixed_kept:
            fixed_kept[r["peptide"]] = r

    # Primary script rule (prefers first finite wt_abundance, then filters wt > 0)
    prim = {}
    for r in raw:
        prev = prim.get(r["peptide"])
        if prev is None or (np.isfinite(r["wt"]) and not np.isfinite(prev["wt"])):
            prim[r["peptide"]] = r
    prim_kept = [r for r in prim.values() if np.isfinite(r["wt"]) and r["wt"] > 0]

    # Also build all-ratio deduplicated set (including heavy-missing ceiling=100) for 2-limit Tobit
    # Prefer finite both-channel > finite wt > finite ko
    two_lim = {}
    for r in raw:
        prev = two_lim.get(r["peptide"])
        score_r = (int(np.isfinite(r["wt"]) and r["wt"] > 0), int(np.isfinite(r["ko"]) and r["ko"] > 0))
        if prev is None:
            two_lim[r["peptide"]] = r
        else:
            score_p = (int(np.isfinite(prev["wt"]) and prev["wt"] > 0), int(np.isfinite(prev["ko"]) and prev["ko"] > 0))
            if score_r > score_p:
                two_lim[r["peptide"]] = r

    return {
        "n_raw_rows": len(raw),
        "n_unique_peptides_any_ratio": len(two_lim),
        "n_buggy_wt_pos": len(buggy_kept),
        "n_fixed_wt_pos": len(fixed_kept),
        "n_primary_wt_pos": len(prim_kept),
        "n_diff_buggy_vs_fixed": len(set(fixed_kept) ^ {r["peptide"] for r in buggy_kept}),
        "n_diff_primary_vs_fixed": len(set(fixed_kept) ^ {r["peptide"] for r in prim_kept}),
        "primary_rows": prim_kept,
        "two_limit_rows": list(two_lim.values()),
    }


def main():
    weights = F.load_weights()
    proteome = F.read_proteome()
    from mhcflurry import Class1PresentationPredictor
    predictor = Class1PresentationPredictor.load()

    out = {"arms": {}}
    for arm, (folder, allele) in SILAC.arm_dirs(resolve_data_dir()).items():
        info = read_arm_dedup_variants(folder)
        all_peps = sorted({r["peptide"] for r in info["two_limit_rows"]})
        hits = F.locate_peptides(all_peps, proteome)
        precursor = {}
        for p in all_peps:
            pl = hits.get(p, [])
            if len({(a, s) for a, s, _ in pl}) == 1 and pl[0][2] is not None:
                precursor[p] = pl[0][2] + p
        df = predictor.predict(peptides=sorted(set(precursor.values())), alleles={"s": [allele]}, verbose=0)
        ranks = dict(zip(df.peptide, df.presentation_percentile))

        def prep(rows_in, require_wt=True):
            res = []
            for r in rows_in:
                ext = precursor.get(r["peptide"])
                if ext is None:
                    continue
                if require_wt and (not np.isfinite(r["wt"]) or r["wt"] <= 0):
                    continue
                rk = ranks.get(ext, 100.0)
                res.append({
                    **r,
                    "p1": r["peptide"][0],
                    "length": len(r["peptide"]),
                    "G": int(rk > SILAC.RANK_THRESHOLD and len(r["peptide"]) >= 9),
                })
            return res

        prim_u = prep(info["primary_rows"], require_wt=True)
        both_u = [r for r in prim_u if np.isfinite(r["ko"]) and r["ko"] > 0]
        twolim_u = prep(info["two_limit_rows"], require_wt=False)

        arm_res = {
            "dedup_audit": {k: v for k, v in info.items() if not k.endswith("_rows")},
            "n_primary_usable": len(prim_u),
            "n_both_channel_usable": len(both_u),
            "n_floor_in_primary": sum(1 for r in prim_u if not (np.isfinite(r["ko"]) and r["ko"] > 0)),
            "n_two_limit_usable": len(twolim_u),
            "n_left_censored_2lim": sum(1 for r in twolim_u if not (np.isfinite(r["ko"]) and r["ko"] > 0) or r["ratio"] <= 0.01 + 1e-9),
            "n_right_censored_2lim": sum(1 for r in twolim_u if not (np.isfinite(r["wt"]) and r["wt"] > 0) or r["ratio"] >= 100.0 - 1e-9),
            "encodings": {},
        }

        for enc in ("erap2_continuous", "erap2_class"):
            w = weights[enc]
            # 1) With log_wt: Primary OLS vs Left-censored Tobit vs Both-channel OLS
            y_p = np.array([r["y"] for r in prim_u])
            D_p = np.array([w[r["p1"]] for r in prim_u])
            Z_p = np.column_stack([[r["G"] for r in prim_u], [r["length"] for r in prim_u],
                                   [np.log10(r["wt"]) for r in prim_u]])
            left_p = np.array([not (np.isfinite(r["ko"]) and r["ko"] > 0) for r in prim_u])
            ols_p = ES.fit_with_information(y_p, D_p, Z_p)
            tob_left_p = ES.tobit(y_p, ES.design(D_p, Z_p), left=left_p)

            y_b = np.array([r["y"] for r in both_u])
            D_b = np.array([w[r["p1"]] for r in both_u])
            Z_b = np.column_stack([[r["G"] for r in both_u], [r["length"] for r in both_u],
                                   [np.log10(r["wt"]) for r in both_u]])
            ols_b = ES.fit_with_information(y_b, D_b, Z_b)

            # 2) Without log_wt (needed for right-censored ceiling=100 where wt is missing):
            #    Two-limit Tobit vs Left-censored Tobit vs Both-channel OLS (all without log_wt)
            y_2 = np.array([r["y"] for r in twolim_u])
            D_2 = np.array([w[r["p1"]] for r in twolim_u])
            Z_2 = np.column_stack([[r["G"] for r in twolim_u], [r["length"] for r in twolim_u]])
            left_2 = np.array([r["ratio"] <= 0.01 + 1e-9 for r in twolim_u])
            right_2 = np.array([r["ratio"] >= 100.0 - 1e-9 for r in twolim_u])
            tob_2lim = ES.tobit(y_2, ES.design(D_2, Z_2), left=left_2, right=right_2)
            ols_2lim_naive = ES.fit_with_information(y_2, D_2, Z_2)
            tob_left_nolw = ES.tobit(y_p, ES.design(D_p, Z_p[:, :2]), left=left_p)
            ols_both_nolw = ES.fit_with_information(y_b, D_b, Z_b[:, :2])

            arm_res["encodings"][enc] = {
                "with_log_wt": {
                    "primary_ols": {"n": len(y_p), "beta_D": ols_p["beta_D"], "se_D": ols_p["se_D"],
                                    "delta_r2": ols_p["delta_r2"], "partial_r2": ols_p["partial_r2"]},
                    "primary_left_tobit": {"n": len(y_p), "n_left": tob_left_p["n_left"],
                                           "beta_D": tob_left_p["beta"][1], "se_D": tob_left_p["se"][1],
                                           "sigma": tob_left_p["sigma"], "converged": tob_left_p["converged"]},
                    "both_channel_ols": {"n": len(y_b), "beta_D": ols_b["beta_D"], "se_D": ols_b["se_D"],
                                         "delta_r2": ols_b["delta_r2"], "partial_r2": ols_b["partial_r2"]},
                },
                "without_log_wt": {
                    "two_limit_tobit": {"n": len(y_2), "n_left": tob_2lim["n_left"], "n_right": tob_2lim["n_right"],
                                        "beta_D": tob_2lim["beta"][1], "se_D": tob_2lim["se"][1],
                                        "sigma": tob_2lim["sigma"], "converged": tob_2lim["converged"]},
                    "two_limit_ols_naive": {"n": len(y_2), "beta_D": ols_2lim_naive["beta_D"], "se_D": ols_2lim_naive["se_D"]},
                    "left_censored_tobit_nolw": {"n": len(y_p), "n_left": tob_left_nolw["n_left"],
                                                 "beta_D": tob_left_nolw["beta"][1], "se_D": tob_left_nolw["se"][1]},
                    "both_channel_ols_nolw": {"n": len(y_b), "beta_D": ols_both_nolw["beta_D"], "se_D": ols_both_nolw["se_D"]},
                },
            }
        out["arms"][arm] = arm_res
        e = arm_res["encodings"]["erap2_continuous"]
        print(f"[{arm:9s}] dedup diff buggy/fixed={arm_res['dedup_audit']['n_diff_buggy_vs_fixed']} | "
              f"prim={e['with_log_wt']['primary_ols']['beta_D']:+.3f} "
              f"leftTobit={e['with_log_wt']['primary_left_tobit']['beta_D']:+.3f} "
              f"bothOLS={e['with_log_wt']['both_channel_ols']['beta_D']:+.3f} | "
              f"no_lw: 2limTobit={e['without_log_wt']['two_limit_tobit']['beta_D']:+.3f} "
              f"bothOLS={e['without_log_wt']['both_channel_ols_nolw']['beta_D']:+.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "silac_tobit_and_dedup.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", OUT / "silac_tobit_and_dedup.json")


if __name__ == "__main__":
    main()

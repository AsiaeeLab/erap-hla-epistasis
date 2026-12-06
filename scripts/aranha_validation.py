#!/usr/bin/env python3
"""Apply fixed residue weights and refit regression coefficients to the Aranha 2026 HAP1 panel (PXD085470).

Arms: WT and ERAP1 KO, each untreated (UNT) and with IFN-gamma (IFNG); three replicates each.
Input: PEAKS spectral counts per replicate. No parameter is fitted to choose the model.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import statsmodels.api as sm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import features as F  # noqa: E402

DATA_ROOT = Path(os.environ.get("DATA_DIR", REPO / "data" / "external"))
RAW = Path(os.environ.get("ERAP_RAW_DIR", "") or (DATA_ROOT / "PXD085470_aranha2026"))
OUT = Path(os.environ.get("ERAP_OUT_DIR", "") or (REPO / "results"))
FILES = {
    ("WT", "UNT"): "HAP1_WT_Untreated.csv",
    ("WT", "IFNG"): "HAP1_WT_IFNg.csv",
    ("KO", "UNT"): "ERAPKO_untreated.csv",
    ("KO", "IFNG"): "ERAPKO_IFNg.csv",
}
GENOTYPE = ["HLA-A*02:01", "HLA-B*40:01", "HLA-C*03:04"]
RANK_THRESHOLD, MARGIN, MIN_REPS = 2.0, 2.0, 2
SEED = 20261120
N_DRAWS = 1000


def read_counts(path):
    """peptide -> replicate spectral counts; unmodified canonical 8-14-mers only."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            seq = (r["Peptide"] or "").strip().upper()
            if (r.get("PTM") or "").strip():
                continue
            if not (8 <= len(seq) <= 14) or set(seq) - F.AASET:
                continue
            reps = np.array([float(r["#Spec Replicate %d" % i] or 0) for i in (1, 2, 3)])
            out[seq] = out[seq] + reps if seq in out else reps
    return out


def normalized_table(counts):
    """DataFrame peptide x 12 replicate columns, scaled by totals over fully observed peptides."""
    import pandas as pd

    frames = []
    for (geno, state), table in counts.items():
        df = pd.DataFrame.from_dict(table, orient="index",
                                    columns=[f"{geno}_{state}_{i}" for i in (1, 2, 3)])
        frames.append(df)
    mat = pd.concat(frames, axis=1).fillna(0.0)
    full = mat[(mat > 0).all(axis=1)]
    totals = full.sum(axis=0)
    scale = totals.median() / totals
    return mat * scale, int(len(full)), scale.to_dict()


def contrast_rows(mat, state, upstream, assign, w1):
    """Rows for KO over WT within one state, using the two-of-three replicate rule."""
    ko = mat[[f"KO_{state}_{i}" for i in (1, 2, 3)]].to_numpy()
    wt = mat[[f"WT_{state}_{i}" for i in (1, 2, 3)]].to_numpy()
    rows = []
    for pep, a, b in zip(mat.index, ko, wt):
        a_pos, b_pos = a[a > 0], b[b > 0]
        if len(a_pos) < MIN_REPS or len(b_pos) < MIN_REPS or pep not in upstream:
            continue
        rows.append({
            "peptide": pep,
            "state": state,
            "y": float(np.log2(a_pos.mean() / b_pos.mean())),
            "wt_abundance": float(b_pos.mean()),
            "allele": assign(pep),
            "D": w1[pep[0]],
            "G_star": w1[upstream[pep]],
            "length": len(pep),
            "p1": pep[0],
            "p2": pep[1],
            "n_obs": int(len(a_pos) + len(b_pos)),
        })
    return rows


def covariates(rows, with_fe):
    G = np.array([r["G_star"] for r in rows], dtype=float)
    L = np.array([r["length"] for r in rows], dtype=float)
    A = np.log10(np.array([r["wt_abundance"] for r in rows], dtype=float))
    cols, names = [G, L, A], ["G_star", "length", "log10_wt"]
    if with_fe:
        present = sorted({r["allele"] for r in rows if r["allele"]})
        for h in present[1:]:
            cols.append(np.array([1.0 if r["allele"] == h else 0.0 for r in rows]))
            names.append("is_" + h)
    # Within 9-mers, length is constant and belongs in the intercept.
    varying = [(c, name) for c, name in zip(cols, names) if np.ptp(c) > 0]
    return np.column_stack([c for c, _ in varying]), [name for _, name in varying]


def one_fit(rows, with_fe, seed, w1=None):
    import erap_stats as ES

    if w1 is None:
        w1 = F.load_weights()["erap1_continuous"]
    y = np.array([r["y"] for r in rows])
    D = np.array([r["D"] for r in rows])
    Z, names = covariates(rows, with_fe)
    res = ES.fit_with_information(y, D, Z)
    perm = ES.residue_permutation(y, [r["p1"] for r in rows], w1, Z, seed, N_DRAWS)
    res["permutation_seed"] = seed
    res["n_shuffle_residues"] = len(w1)
    res["covariates"] = names
    res["perm"] = {k: {kk: perm["null"][k][kk] for kk in ("p_right", "p_two_sided_abs")}
                   for k in perm["null"]}
    res["spread_ratio"] = perm["sd_D_observed"] / perm["sd_D_permuted_median"]
    res["beta_G_star"] = res["params"][2]
    res["se_G_star"] = res["bse"][2]
    res["median_y"] = float(np.median(y))
    res["frac_D_ge_0.5"] = float(np.mean(D >= 0.5))
    return res


def map_upstream(peps):
    proteome = F.read_proteome()
    hits = F.locate_peptides(peps, proteome)
    up = {}
    for p in peps:
        pl = hits.get(p, [])
        if len({(a, s) for a, s, _ in pl}) == 1 and pl[0][2] is not None:
            up[p] = pl[0][2]
    return up


def make_assigner(peps):
    from mhcflurry import Class1PresentationPredictor

    predictor = Class1PresentationPredictor.load()
    ranks = {}
    for h in GENOTYPE:
        df = predictor.predict(peptides=peps, alleles={"s": [h]}, verbose=0)
        ranks[h] = dict(zip(df.peptide, df.presentation_percentile))

    def assign(p):
        scored = sorted((ranks[h].get(p, 100.0), h) for h in GENOTYPE)
        (r1, h1), (r2, _) = scored[0], scored[1]
        return h1 if (r1 <= RANK_THRESHOLD and r2 >= MARGIN * r1) else None

    return assign


def summarize(fit):
    keep = ("n", "beta_D", "se_D", "t_D", "r2_full", "r2_without_D", "delta_r2", "partial_r2",
            "sd_D", "sd_D_residualized", "info_DtMzD", "beta_G_star", "se_G_star",
            "spread_ratio", "median_y", "frac_D_ge_0.5", "perm", "covariates", "permutation_seed", "n_shuffle_residues")
    return {k: fit[k] for k in keep if k in fit}


def build_rows():
    w1 = F.load_weights()["erap1_continuous"]
    counts = {k: read_counts(RAW / v) for k, v in FILES.items()}
    mat, n_full, scale = normalized_table(counts)
    peps = sorted(mat.index)
    upstream = map_upstream(peps)
    assign = make_assigner(peps)
    by_state = {}
    for state in ("UNT", "IFNG"):
        by_state[state] = contrast_rows(mat, state, upstream, assign, w1)
    meta = {"n_peptides_any_arm": int(len(mat)), "n_seen_all_12_replicates": n_full,
            "n_unique_upstream": int(len(upstream)), "replicate_scale": scale}
    return by_state, meta, mat


def state_fits(rows, base_seed):
    assigned = [r for r in rows if r["allele"]]
    fits = {"pooled_allele_fe": summarize(one_fit(assigned, True, base_seed)),
            "all_peptides": summarize(one_fit(rows, False, base_seed + 1))}
    for j, h in enumerate(GENOTYPE):
        sub = [r for r in rows if r["allele"] == h]
        fits[h] = summarize(one_fit(sub, False, base_seed + 2 + j)) if len(sub) >= 60 else {"n": len(sub)}
    return fits


def stratified_fits(rows, base_seed, discovery_beta):
    """Keep the assignment fixed. Vary length or measured P1 membership separately."""
    import erap_stats as ES

    assigned = [r for r in rows if r["allele"]]
    weights = F.load_weights()["erap1_continuous"]
    with (REPO / "data" / "erap_weights.tsv").open() as handle:
        records = csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")
        measured = {r["residue"]: weights[r["residue"]] for r in records if r["basis_erap1"] == "measured"}
    fits = {}
    for name, selected, w in [
        ("9mer", [r for r in assigned if r["length"] == 9], weights),
        ("non9mer", [r for r in assigned if r["length"] != 9], weights),
        ("measured_P1", [r for r in assigned if r["p1"] in measured], measured),
    ]:
        fits[name] = {}
        for key, seed in [("pooled_allele_fe", base_seed)] + [(h, base_seed+2+j) for j,h in enumerate(GENOTYPE)]:
            pooled = key == "pooled_allele_fe"
            subset = selected if pooled else [r for r in selected if r["allele"] == key]
            fits[name][key] = summarize(one_fit(subset, pooled, seed, w))

    # Block-specific nuisance coefficients. Length varies only outside the 9-mer block.
    b40 = [r for r in assigned if r["allele"] == "HLA-B*40:01"]
    d = np.array([r["D"] for r in b40])
    non9 = np.array([r["length"] != 9 for r in b40], dtype=float)
    z, _ = covariates(b40, False)
    x = np.column_stack([np.ones(len(d)), d, non9, d*non9, z[:, [0, 2]],
                         z[:, [0, 2]]*non9[:, None], (z[:, 1]-9)*non9])
    fit = sm.OLS([r["y"] for r in b40], x).fit(cov_type="HC1")
    interaction = dict(n=len(d), delta=float(fit.params[3]), se=float(fit.bse[3]),
                       p_two_sided=float(fit.pvalues[3]))
    np.testing.assert_allclose(interaction["delta"], fits["non9mer"]["HLA-B*40:01"]["beta_D"]
                               - fits["9mer"]["HLA-B*40:01"]["beta_D"])

    d = np.array([r["D"] for r in assigned])
    y = np.array([r["y"] for r in assigned])
    z, _ = covariates(assigned, True)
    null = ES.residualize(y, z)
    residual = ES.residualize(y - discovery_beta*d, z)
    transfer = {"shapiro_beta_D": discovery_beta,
                "fixed_beta_delta_r2": float((null @ null - residual @ residual) / ((y-y.mean())**2).sum())}
    return fits, interaction, transfer


def state_interaction(rows_unt, rows_ifn, allele=None):
    """Test ERAP1-KO x IFN-gamma state interaction with peptide-clustered SE."""
    import interaction_model as IM

    a = [r for r in rows_unt if r["allele"] and (allele is None or r["allele"] == allele)]
    b = [r for r in rows_ifn if r["allele"] and (allele is None or r["allele"] == allele)]
    both = a + b
    with_fe = allele is None
    Z, _ = covariates(both, with_fe)
    y = np.array([r["y"] for r in both], dtype=float)
    D = np.array([r["D"] for r in both], dtype=float)
    cond = np.array([0.0] * len(a) + [1.0] * len(b), dtype=float)
    groups = [r["peptide"] for r in both]
    return IM.two_condition_fit(y, D, Z, cond, groups)


def main():
    import pandas as pd

    by_state, meta, mat = build_rows()
    out = {
        "source": "Aranha et al. Cells Oct 2026, PRIDE PXD085470 (PEAKS spectral counts)",
        "genotype": GENOTYPE,
        "seed": SEED,
        "n_draws": N_DRAWS,
        "meta": meta,
        "states": {},
        "state_interactions": {},
    }
    discovery = Path(os.environ.get("RESULTS_DIR", REPO / "results")) / "h7_hap1.json"
    discovery_beta = json.loads(discovery.read_text())["fits"]["pooled"]["beta_D"]
    design_dir = OUT / "design"
    design_dir.mkdir(parents=True, exist_ok=True)
    for k, (state, rows) in enumerate(by_state.items()):
        pd.DataFrame(rows).to_csv(design_dir / f"aranha2026_{state}.tsv.gz", sep="\t", index=False)
        assigned = [r for r in rows if r["allele"]]
        strata, interaction, transfer = stratified_fits(rows, SEED + 20*k, discovery_beta)
        out["states"][state] = {
            "stratified_fits": strata, "B4001_length_interaction_HC1": interaction,
            "fixed_coefficient_transfer": transfer,
            "n_all": len(rows),
            "n_assigned": len(assigned),
            "per_allele_counts": dict(Counter(str(r["allele"]) for r in rows)),
            "fits": state_fits(rows, SEED + 20 * k),
        }
    out["state_interactions"]["pooled_allele_fe"] = state_interaction(by_state["UNT"], by_state["IFNG"], None)
    for h in GENOTYPE:
        out["state_interactions"][h] = state_interaction(by_state["UNT"], by_state["IFNG"], h)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "aranha2026_validation.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", OUT / "aranha2026_validation.json", flush=True)
    for st in ("UNT", "IFNG"):
        for k, f in out["states"][st]["fits"].items():
            if "beta_D" in f:
                print(f"[{st:4s} {k:16s}] n={f['n']:4d} beta_D={f['beta_D']:+.4f} (SE {f['se_D']:.4f}) "
                      f"p_right(beta/t/bsd)=({f['perm']['beta']['p_right']:.3f}/{f['perm']['t']['p_right']:.3f}/{f['perm']['beta_sd']['p_right']:.3f}) "
                      f"beta_G*={f['beta_G_star']:+.4f} (SE {f['se_G_star']:.4f}) dR2={f['delta_r2']:.4f}")
    for k, v in out["state_interactions"].items():
        print(f"[interaction {k:16s}] b_UNT={v['beta_D_condition0']:+.4f} b_IFNG={v['beta_D_condition1']:+.4f} "
              f"delta={v['delta_beta_D_condition1']:+.4f} (SE {v['se_delta']:.4f}, p={v['p_delta_two_sided']:.4f})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Co-author revision analyses on frozen designs and locally deposited abundances.

Run from any directory with python3. The only persistent output is the revision JSON.
"""
from __future__ import annotations

import csv
import importlib
import itertools
import json
import os
import random
import re
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np
import pandas as pd
import statsmodels.api as sm

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
PROJECT = Path(os.environ.get("PROJECT_DIR", str(ROOT)))
RESULTS = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results")))
R1 = Path(os.environ.get("R1_RESULTS_DIR", str(ROOT / "data" / "revision_designs")))
RAW = Path(os.environ.get("DATA_DIR", str(ROOT / "data" / "external")))
ARANHA_RAW = RAW / "PXD085470_aranha2026"
OUTPUT = Path(os.environ.get("ERAP_OUT_DIR", RESULTS)) / "coauthor_revision_analyses.json"
sys.path[:0] = [str(CODE), str(ROOT / "scripts"), str(ROOT / "src")]
# aranha_validation resolves its output path at import. Only its read helpers are used.
os.environ.setdefault("ERAP_OUT_DIR", str(OUTPUT.parent))

import analyze_a375_allotype as A375
import analyze_b27_haplotypes as B27
import analyze_b51_ko as B51
import analyze_gm_erap2 as GM
import analyze_hap1 as SHAPIRO
import analyze_pf_transduction as PF
import analyze_silac_ko as SILAC
from revision_capture import load_capture
import aranha_validation as AR
import erap_stats as ES
import features as F
import shuffle as SH
from test_h2_allele_level import exact_permutation_p
from test_h6_spanning import PAIRS

AA = list(F.AA)
W = F.load_weights(ROOT / "data" / "erap_weights.tsv")
E1, E2, EC = "erap1_continuous", "erap2_continuous", "erap2_class"
SEED = 20261121
N_DRAWS = 1000
CLASSES = {"basic": "RKH", "acidic": "DE", "polar": "STNQCGP", "hydrophobic": "AVILMFYW"}
COMMON_STATS = ("n", "beta_D", "se_D", "t_D", "p_wald_two_sided", "r2_full", "r2_without_D",
                "delta_r2", "partial_r2", "sd_D", "sd_D_residualized", "info_DtMzD")


def read_json(path):
    return json.loads(path.read_text())


@lru_cache(None)
def captures(module):
    name = "analyze_hap1_h7" if module is SHAPIRO else module.__name__
    return load_capture(R1 / "capture" / f"{name}.capture.pkl")


def select(module, n=None, **labels):
    hits = [r for r in captures(module) if (n is None or r["n"] == n)
            and all(r["labels"].get(k) == v for k, v in labels.items())]
    if len(hits) != 1:
        raise ValueError(f"{module.__name__} {n=} {labels=} matched {len(hits)} captures")
    return hits[0]


def weights_for(p1, w):
    return np.array([w[a] for a in p1])


def stats(y, d, z):
    f = ES.fit_with_information(y, d, z)
    np.testing.assert_allclose(f["beta_D"], f["beta_D_fwl_check"], rtol=1e-8, atol=1e-10)
    return {k: f[k] for k in COMMON_STATS} | standardized(f)


def standardized(f):
    return {"beta_D_times_sd_D": f["beta_D"] * f["sd_D"],
            "se_D_times_sd_D": f["se_D"] * f["sd_D"]}


def captured_stats(r):
    f = stats(r["y"], weights_for(r["p1"], r["wmap"]), r["others"])
    np.testing.assert_allclose(f["beta_D_times_sd_D"], r["result"]["observed"]["beta_sd"])
    return f


def b51_weights():
    e1, ec, e2 = (weights_for(AA, W[key]) for key in (E1, EC, E2))
    vectors = {"w_erap1_cont": e1, "w_erap2_class": ec, "w_max": np.maximum(e1, ec),
               "w_sum_class_raw": e1 + ec, "w_sum_class": (e1 + ec) / max(e1 + ec),
               "w_sum_cont": (e1 + e2) / max(e1 + e2), "w_prod_class": e1 * ec,
               "w_prod_cont": e1 * e2}
    return {k: dict(zip(AA, v)) for k, v in vectors.items()}


@lru_cache(None)
def guasp_data():
    rows, runs = B51.load(RAW / "PXD012348" / "peptides.txt")
    n_shared, scale = B51.normalize(rows, runs)
    return rows, n_shared, scale


def motif_masks(peps, other=True):
    p2 = np.array([p[1] for p in peps])
    masks = {"All": np.ones(len(p2), bool), "Pro2": p2 == "P", "Ala2": p2 == "A"}
    if other:
        masks["Other"] = ~np.isin(p2, ["A", "P"])
    return masks


def task1_b51_dko_and_2x2_interaction():
    rows, n_shared, scale = guasp_data()
    vectors = b51_weights()
    direct, interactions = {}, {}
    clones = ["DOUBLE_KO_c1", "DOUBLE_KO_c19"]
    wt_contrasts = {}
    for group in ["ERAP1_KO", "ERAP2_KO"] + clones:
        df = pd.DataFrame(B51.contrast(rows, group)).set_index("peptide", verify_integrity=True)
        wt_contrasts[group] = df
    for name, num, den, n in [(clones[0], clones[0], "WT", 1085), (clones[1], clones[1], "WT", 1138),
                               ("DOUBLE_KO_c1_vs_c19", *clones, 1406)]:
        r = select(B51, n=n, e="max")
        raw = (wt_contrasts[num] if den == "WT" else
               pd.DataFrame(B51.contrast(rows, num, den)).set_index("peptide", verify_integrity=True))
        peps = [row["peptide"] for row in r["rows"]]
        if list(raw.index) != peps:
            raise ValueError(f"Peptide order differs for {name}")
        y, z = r["y"], r["others"]
        np.testing.assert_allclose(y, raw.y, atol=1e-12)
        np.testing.assert_allclose(z[:, 2], np.log10(raw.wt_abundance), atol=1e-12)
        x = pd.DataFrame({k: weights_for(r["p1"], w) for k, w in vectors.items()})
        direct[name] = {}
        for motif, m in motif_masks(peps).items():
            fits = {k: stats(y[m], x.loc[m, k], z[m]) for k in
                    ("w_max", "w_sum_class", "w_sum_class_raw", "w_sum_cont", "w_prod_class", "w_prod_cont")}
            # Treat each predictor in turn as the added term in the SAME joint model.
            joint = {}
            for term, adjust in [("w_erap1_cont", "w_erap2_class"), ("w_erap2_class", "w_erap1_cont")]:
                joint[term] = stats(y[m], x.loc[m, term], np.column_stack([x.loc[m, adjust], z[m]]))
            fits["joint_two_vectors"] = joint
            direct[name][motif] = fits
        np.testing.assert_allclose(direct[name]["All"]["w_max"]["beta_D"], r["result"]["observed"]["beta"])
        if den != "WT":
            continue
        # Each contrast independently requires >=2 positive runs per arm. The
        # intersection gives the four-arm rule and preserves the DKO capture order.
        mask = raw.index.isin(wt_contrasts["ERAP1_KO"].index) & raw.index.isin(wt_contrasts["ERAP2_KO"].index)
        ids = raw.index[mask]
        y_int = y[mask].copy()
        for enzyme in ("ERAP1_KO", "ERAP2_KO"):
            single = wt_contrasts[enzyme].loc[ids]
            np.testing.assert_allclose(single.wt_abundance, raw.loc[ids, "wt_abundance"])
            y_int -= single.y.to_numpy()
        interactions[name] = {}
        for motif, m in motif_masks(ids, other=False).items():
            interactions[name][motif] = {k: stats(y_int[m], x.loc[mask, k].to_numpy()[m], z[mask][m])
                for k in ("w_max", "w_erap1_cont", "w_erap2_class", "w_sum_class", "w_prod_class")}
    return {"weights_by_P1": vectors, "normalization": {"n_complete": n_shared, "run_scale": scale},
            "covariates": ["G", "length", "log10_reference_abundance"],
            "interaction_definition": "log2(DKO/WT) - log2(ERAP1_KO/WT) - log2(ERAP2_KO/WT)",
            "contrasts": direct, "four_arm_interactions": interactions}


def normalize_matrix(mat):
    mat = mat.where(mat > 0)
    complete = mat.dropna()
    if complete.empty or not mat.index.is_unique:
        raise ValueError("Expected complete normalization peptides and unique peptide keys")
    totals = complete.sum()
    scale = totals.median() / totals
    return mat * scale, len(complete), scale.to_dict()


def captured_map(records, g_name, with_fe=False):
    entries = []
    for r in records:
        for row, z in zip(r["rows"], r["others"]):
            item = {"peptide": row["peptide"], g_name: z[0]}
            if with_fe:
                item["allele"] = row["allele"]
            entries.append(item)
    return unique_covariates(pd.DataFrame(entries))


def unique_covariates(df):
    # A peptide can occur in several contrasts. Its fixed covariates must agree.
    return df.drop_duplicates().set_index("peptide", verify_integrity=True)


def pf_matrix():
    runs = sum(PF.GROUPS.values(), [])
    df = pd.read_csv(RAW / "PXD007679_txt_transduction" / "peptides.txt", sep="\t", usecols=["Sequence", "Reverse", "Potential contaminant"] + runs)
    ok = df.Sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{8,14}") & df.Reverse.ne("+")
    return normalize_matrix(df.loc[ok & df["Potential contaminant"].ne("+")].set_index("Sequence")[runs])


def pf_covariates(mat):
    # PF's capture saved aligned P1, y and Z but no peptide IDs. Match on both
    # normalized arm outcomes, P1 and length; require a unique match for EVERY row.
    entries = []
    for arm in ["mock", "untransduced"]:
        label = arm + "_over_erap2"
        r = select(PF, label=label, gen="G_binary", with_allele_fe=True, enc=EC)
        a, b = mat[PF.GROUPS[arm]], mat[PF.GROUPS["erap2"]]
        valid = (a.count(axis=1) >= 2) & (b.count(axis=1) >= 2)
        ref = b[valid].mean(axis=1)
        ys = np.log2(a[valid].mean(axis=1) / ref)
        def key(p1, length, logref, y):
            return p1, int(length), round(float(logref), 9), round(float(y), 9)
        keys = {}
        for p, logref, y in zip(ref.index, np.log10(ref), ys):
            keys.setdefault(key(p[0], len(p), logref, y), []).append(p)
        alleles = sorted(PF.VALIDATED)
        assert len(alleles) == 2 and r["others"].shape[1] == 4
        matched = []
        for p1, y, (g, length, ab, fe) in zip(r["p1"], r["y"], r["others"]):
            (pep,) = keys[key(p1, length, ab, y)]
            matched.append(pep)
            entries.append({"peptide": pep, "G": g, "allele": alleles[int(fe)]})
        assert len(set(matched)) == r["n"]
        np.testing.assert_allclose(ys.loc[matched], r["y"], atol=1e-12)
    return unique_covariates(pd.DataFrame(entries))


@lru_cache(None)
def aranha_designs():
    return {state: pd.read_csv(R1 / "design" / f"aranha2026_{state}.tsv.gz", sep="\t",
                               float_precision="round_trip") for state in ("UNT", "IFNG")}


def split_inputs():
    """Yield normalized injection matrices, three biological groups per arm and fixed covariates."""
    rows, n, scale = guasp_data()
    mat = pd.DataFrame(rows).set_index("peptide", verify_integrity=True)
    cov = captured_map(captures(B51), "G")
    yield "PXD012348", mat, B51.GROUPS, None, cov, {"WT": E1, **B51.ENCODING}, n, scale

    data, runs, groups = A375.load_matrix(RAW / "PXD066752" / "report.pr_matrix.tsv")
    mat, n, scale = normalize_matrix(pd.DataFrame.from_dict(data, orient="index")[runs])
    cov = captured_map([select(A375, n=1494, with_allele_fe=True)], "G_star", True)
    yield "PXD066752", mat, groups, A375.sample_of, cov, E1, n, scale

    mat, n, scale = pf_matrix()
    yield "PXD007679_txt_transduction", mat, PF.GROUPS, None, pf_covariates(mat), EC, n, scale

    data, _, _ = SHAPIRO.load(RAW / "PXD056426" / "Search_results_DIA.tsv", RAW / "PXD056426" / "Raw_file_list.xlsx")
    mat, n, scale = normalize_matrix(pd.DataFrame.from_dict(data, orient="index"))
    cov = captured_map([select(SHAPIRO, label="pooled")], "G_star", True)
    yield "PXD056426", mat, SHAPIRO.SAMPLES, SHAPIRO.biological, cov, E1, n, scale

    counts = {k: AR.read_counts(ARANHA_RAW / v) for k, v in AR.FILES.items()}
    mat, n, scale = AR.normalized_table(counts)
    groups = {f"{g}_{s}": [f"{g}_{s}_{i}" for i in (1, 2, 3)] for g, s in counts}
    cov = unique_covariates(pd.concat(aranha_designs().values())[["peptide", "G_star", "allele"]].dropna())
    yield "PXD085470_aranha2026", mat, groups, None, cov, E1, n, scale

    rows, runs = B27.load(RAW / "PXD008500_txt" / "peptides.txt")
    n, scale = B27.normalize(rows, runs)
    cov = captured_map(captures(B27), "G")
    yield "PXD008500_txt", pd.DataFrame(rows).set_index("peptide"), B27.GROUPS, None, cov, E1, n, scale

    rows, runs, _ = GM.load(RAW / "PXD007679_txt" / "peptides.txt")
    mat, n, scale = normalize_matrix(pd.DataFrame(rows).set_index("peptide")[runs])
    # The GM primary model uses only length and abundance, known for every raw peptide.
    yield "PXD007679_txt", mat, GM.GROUPS, None, pd.DataFrame(index=mat.index), EC, n, scale


def rep_groups(groups, cohort, group_injections):
    if group_injections is None:
        return {arm: [[c] for c in cols] for arm, cols in groups.items()}
    out = {}
    for arm, cols in groups.items():
        # Shapiro's SAMPLES order follows the biological_replicate values in the workbook.
        prep_ids = list(dict.fromkeys(map(group_injections, cols)))
        if cohort == "PXD066752":
            prep_ids = A375.ALLOTYPE2 if arm == "allotype2" else A375.ALLOTYPE10
        out[arm] = [[c for c in cols if group_injections(c) == p] for p in prep_ids]
        assert [len(cs) for cs in out[arm]] == [2, 2, 2]
    return out


def split_summary(records):
    summary = {}
    for spec in ("denominator", "pair_mean", "omit"):
        b = np.array([r["fits"][spec]["beta_D"] for r in records])
        t = np.abs([r["fits"][spec]["t_D"] for r in records])
        summary[spec] = {"n_splits": len(b), "mean_beta_D": b.mean(), "sd_beta_D": b.std(ddof=1),
                         "median_abs_beta_D": np.median(abs(b)), "p95_abs_beta_D": np.quantile(abs(b), .95),
                         "median_abs_t_D": np.median(t), "p95_abs_t_D": np.quantile(t, .95)}
    return summary


def fit_split(a, b, cov, w):
    p = a.index
    y = np.log2(a / b)
    d = weights_for(p.str[0], w)
    z = cov.drop(columns="allele", errors="ignore").copy()
    z["length"] = p.str.len()
    fe = pd.DataFrame(index=p)
    if "allele" in cov:
        fe = pd.get_dummies(cov.allele, prefix="is", drop_first=True, dtype=float)
    out = {}
    for spec, ab in [("denominator", b), ("pair_mean", (a + b) / 2), ("omit", None)]:
        cols = z.copy()
        if ab is not None:
            cols["log10_abundance"] = np.log10(ab)
        cols = cols.join(fe)
        out[spec] = stats(y, d, cols) | {"covariates": list(cols)}
    return out


def task2_within_arm_replicate_splits():
    cohorts, all_splits = {}, []
    wmaps = W | {"max": b51_weights()["w_max"]}
    for cohort, mat, groups, bio, cov, enc, n, scale in split_inputs():
        if not cov.index.isin(mat.index).all() or not mat.index.is_unique:
            raise ValueError(f"Raw/covariate peptide keys disagree in {cohort}")
        record_list = []
        by_arm = rep_groups(groups, cohort, bio)
        for arm, preps in by_arm.items():
            assert len(preps) == 3
            reps = [mat[cols].where(mat[cols] > 0).mean(axis=1) for cols in preps]
            predictor = enc[arm] if isinstance(enc, dict) else enc
            for i, j in itertools.combinations(range(3), 2):
                a, b = reps[i], reps[j]
                positive = (a > 0) & (b > 0)
                use = positive & mat.index.isin(cov.index)
                ids = mat.index[use]
                r = {"arm": arm, "i": i + 1, "j": j + 1, "encoding": predictor,
                     "n_both_positive": int(positive.sum()), "n_in_model": len(ids),
                     "fits": fit_split(a.loc[ids], b.loc[ids], cov.loc[ids], wmaps[predictor])}
                # WT is the shared reference for the three Guasp encodings.
                if cohort == "PXD012348" and arm == "WT":
                    r["other_WT_reference_encodings"] = {e: fit_split(a.loc[ids], b.loc[ids], cov.loc[ids], wmaps[e])
                                                          for e in (EC, "max")}
                record_list.append(r)
        cohorts[cohort] = {"n_raw_peptides": len(mat), "n_covariate_map": len(cov),
                           "n_normalization_complete": n, "run_scale": scale, "replicate_runs": by_arm,
                           "splits": record_list, "summary": split_summary(record_list)}
        all_splits.extend(record_list)
    assert len(all_splits) == 69
    return {"cohorts": cohorts, "summary": split_summary(all_splits),
            "methods": "Positive normalized runs averaged over available injections per biological prep. "
                       "G/allele covariates use the union of eligible saved cohort designs; GM needs only sequence length. "
                       "Guasp WT uses continuous ERAP1 in the summaries; other WT encodings are provided separately. "
                       "Each distinct arm/pair contributes once per abundance specification. Sample SD and linear "
                       "95th percentiles across splits; splits sharing preparations are dependent."}


@lru_cache(None)
def allele_features():
    df = pd.read_csv(RESULTS / "allele_features.tsv", sep="\t", float_precision="round_trip")
    assert len(df) == 92
    return df.set_index("allele", verify_integrity=True)


@lru_cache(None)
def ligands():
    df = pd.read_csv(RESULTS / "ligand_features.tsv.gz", sep="\t",
                     usecols=["allele", "peptide", "p1", "pomega", "w_erap1", "w_erap1_class",
                              "w_erap2_class", "w_erap2_cont"])
    af = allele_features()
    assert not df.duplicated(["allele", "peptide"]).any()
    assert set(df.allele) == set(af.index)
    np.testing.assert_array_equal(df.groupby("allele").size().loc[af.index], af.n_ligands)
    return df


def adjusted_means(r, subset):
    p1, y, z = np.array(r["p1"]), r["y"], r["others"]
    indicators = np.column_stack([p1 == a for a in AA])
    x = np.column_stack([indicators, z - z.mean(axis=0)])
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Unidentified adjusted residue means")
    full = sm.OLS(y, x, hasconst=True).fit(cov_type="HC1")
    frame = pd.DataFrame({"residue": AA, "n": indicators.sum(axis=0),
                          "unadjusted_mean": [y[p1 == a].mean() for a in AA],
                          "adjusted_mean": full.params[:20], "adjusted_se_HC1": full.bse[:20]})
    for spec in ["unadjusted", "adjusted"]:
        frame[spec + "_rank"] = frame[spec + "_mean"].rank(method="min", ascending=False).astype(int)
    frame["adjusted_minus_unadjusted"] = frame.adjusted_mean - frame.unadjusted_mean
    frame["rank_change"] = frame.adjusted_rank - frame.unadjusted_rank
    np.testing.assert_allclose(np.average(frame.adjusted_mean, weights=frame.n), y.mean())
    g = "G" if subset == "whole" else "G_assigned"
    names = [g, "length", "log10_wt"]
    if subset == "assigned_validated_allele_fe":
        names += ["is_" + h for h in sorted({v["allele"] for v in r["rows"]})[1:]]
    assert len(names) == z.shape[1]
    return {"n": len(y), "centered_covariate_means": dict(zip(names, z.mean(axis=0))),
            "residues": frame.set_index("residue").to_dict("index")}


def footprint():
    df = ligands()
    indicators = pd.DataFrame({"any_FY": df.peptide.str.contains("[FY]"),
                               "Pomega_FY": df.pomega.isin(["F", "Y"]),
                               "internal_FY": df.peptide.str.slice(1, -1).str.contains("[FY]"),
                               "P1_FY": df.p1.isin(["F", "Y"])})
    assert indicators.any_FY.equals(indicators.iloc[:, 1:].any(axis=1))
    def summarize(group):
        return {"n_ligands": len(group), "counts": group.sum().astype(int).to_dict(),
                "fractions": group.mean().to_dict()}
    by_allele = {h: summarize(g) for h, g in indicators.groupby(df.allele)}
    return {"denominator": "Allele-peptide observations, unique within allele. All position flags may overlap. "
                           "Internal = positions 2 through length-1. Fractions use all ligands in the group.",
            "A2902": by_allele["HLA-A*29:02"], "birdshot_alleles": SILAC.GENOTYPE,
            "birdshot_six_pooled": summarize(indicators.loc[df.allele.isin(SILAC.GENOTYPE)]),
            "all_92_pooled": summarize(indicators), "per_allele": by_allele}


def task3_silac_adjusted_per_residue_and_fy_footprint():
    out = {}
    for arm in ["A29_rep1", "A29_rep2"]:
        out[arm] = {}
        for subset in ["whole", "assigned_validated_allele_fe", "A2902_only"]:
            labels = {"mask_name": "unmasked"} if subset == "whole" else {"label": subset}
            out[arm][subset] = adjusted_means(select(SILAC, arm=arm, enc=E2, **labels), subset)
    return {"mean_shift_units": "log2(KO/WT); rank 1 is the largest mean",
            "adjusted_per_residue": out, "fy_footprint": footprint()}


def task4_a375_per_allele_information():
    source = read_json(RESULTS / "h5_a375.json")["fits"]
    out = {}
    for h in ["HLA-B*44:03", "HLA-A*02:01", "HLA-A*01:01", "HLA-B*57:01", "HLA-C*16:02"]:
        key = "per_allele_" + re.sub(r"[*:]", "", h.removeprefix("HLA-"))
        r = select(A375, key=key)
        ref = source[key]
        d = weights_for(r["p1"], r["wmap"])
        fit = ES.fit_with_information(r["y"], d, r["others"])
        observed, null = r["result"], r["result"]["null"]["beta"]
        np.testing.assert_allclose([fit["beta_D"], fit["se_D"], fit["params"][2], fit["bse"][2]],
                                   [ref[k] for k in ("beta_D_star", "se_D_star", "beta_G_star", "se_G_star")])
        np.testing.assert_allclose([null[k] for k in ("p_right", "p_two_sided_abs")],
                                   [ref["scalefree_shuffle"]["null"]["beta"][k] for k in ("p_right", "p_two_sided_abs")])
        out[h] = {k: fit[k] for k in COMMON_STATS} | {
            "beta_G_star": fit["params"][2], "se_G_star": fit["bse"][2],
            "spread_ratio": fit["sd_D"] / observed["sd_D_permuted_median"],
            "perm_p_right": null["p_right"], "perm_p_two_sided": null["p_two_sided_abs"],
            "benchmark_eligible": h in A375.VALIDATED, "permutation_seed": r["seed"],
            "n_permutations": observed["n_draws"]}
    return out


def task5_T_erap2_length_sign_sensitivity():
    af = allele_features()
    systems = read_json(RESULTS / "h2_allele_level.json")["systems"]
    zl, zr = ES.robust_z_type6(af["lambda"]), ES.robust_z_type6(af.rho)
    scores = pd.DataFrame(index=af.index)
    for column, suffix in [("pi_erap2_class", ""), ("pi_erap2_continuous", "_continuous")]:
        zp = ES.robust_z_type6(af[column])
        scores["T_erap2" + suffix] = (zp + zl - zr) / 3
        scores["T_erap2_lambda_neg" + suffix] = (zp - zl - zr) / 3
        scores["Tprime_erap2" + suffix] = (zp - zr) / 2
    for col in ("T_erap2", "T_erap2_lambda_neg"):
        np.testing.assert_allclose(scores[col], af[col], atol=1e-14)
    out = {}
    for arm in ["W632_rep1", "W632_rep2"]:
        primary = systems[f"KO_donor_{arm}_ERAP2"]
        rows = pd.DataFrame(primary["alleles"]).set_index("allele")
        assert len(rows) == 4
        out[arm] = {"alleles": rows.drop(columns="T").join(scores).to_dict("index"), "tests": {}}
        for col in scores:
            x = scores.loc[rows.index, col].tolist()
            out[arm]["tests"][col] = {
                k: exact_permutation_p(x, rows[k].tolist()) for k in ("R_median_abs_y", "beta_D")}
        for k in ("R_median_abs_y", "beta_D"):
            assert out[arm]["tests"]["T_erap2"][k] == primary["endpoint_" + k]
    return {"reference_n": len(af), "z": "(x - median) / type-6 IQR over all reference alleles",
            "Tprime_definition": "(z(pi) - z(rho))/2 as requested; the archived Tprime column uses four terms.",
            "replicates": out}


def spanning_test(pairs, values, ranks):
    rows = []
    for h, e, reported in pairs:
        rank = int(ranks[e][h])
        rows.append({"allele": h, "enzyme": e, "reported": reported, "score": values[e][h],
                     "rank_out_of_92": rank, "percentile": 100 * rank / 92})
    pos = [r["rank_out_of_92"] for r in rows if r["reported"]]
    neg = [r["rank_out_of_92"] for r in rows if not r["reported"]]
    # Integer rank sums retain exact ties between labelings.
    observed = sum(pos)
    null = [sum(c) for c in itertools.combinations(pos + neg, len(pos))]
    exceed = sum(s >= observed for s in null)
    return {"pairs": sorted(rows, key=lambda r: -r["percentile"]),
            "n_reported": len(pos), "n_comparator": len(neg), "n_labelings": len(null),
            "reported_mean_percentile": 100 * np.mean(pos) / 92,
            "comparator_mean_percentile": 100 * np.mean(neg) / 92,
            "observed_sum_reported_percentiles": 100 * observed / 92,
            "n_at_least_observed": exceed, "exact_p_right": exceed / len(null)}


def task6_spanning_sensitivities():
    df, af = ligands(), allele_features()
    group = df.groupby("allele")
    measured = ~df.p1.isin(list("AFCQ"))
    cols = {"erap1": "w_erap1_class", "erap2": "w_erap2_class"}
    threshold = {e: df[c].eq(1).groupby(df.allele).mean() for e, c in cols.items()}
    class_means = {e: af["pi_" + e + "_class"] for e in cols}
    cont = {"erap1": af.pi_erap1, "erap2": af.pi_erap2_continuous}
    # Check that the allele and ligand sources cover the same observations.
    for e, c in cols.items():
        np.testing.assert_allclose(group[c].mean().loc[af.index], class_means[e])
    for e, c in [("erap1", "w_erap1"), ("erap2", "w_erap2_cont")]:
        np.testing.assert_allclose(group[c].mean().loc[af.index], cont[e])
    only = df[measured].groupby("allele").w_erap1.mean()
    zero = df.w_erap1.where(measured, 0).groupby(df.allele).mean()
    scores = {"thresholded_favorable": threshold, "three_class_pi": class_means, "continuous_pi": cont,
              "erap1_measured_only_exclude": cont | {"erap1": only},
              "erap1_measured_only_zero": cont | {"erap1": zero}}
    out = {}
    for name, values in scores.items():
        ranks = {e: v.rank(method="max") for e, v in values.items()}
        assert all(len(v.dropna()) == 92 for v in ranks.values())
        out[name] = {"original_7": spanning_test(PAIRS, values, ranks),
                     "expanded_8": spanning_test(PAIRS + [("HLA-B*57:01", "erap1", True)], values, ranks)}
    ref = read_json(RESULTS / "h6_spanning.json")
    calc = out["thresholded_favorable"]["original_7"]
    np.testing.assert_allclose(calc["exact_p_right"], ref["exact_permutation_p_one_sided"])
    return {"n_reference_alleles": 92,
            "percentile": "100 * count(reference scores <= pair score) / 92, within enzyme",
            "definitions": {"thresholded_favorable": "Fraction of P1 with class weight 1 (published S).",
                            "three_class_pi": "Archived pi_erap1_class and pi_erap2_class, neutral = 0.5.",
                            "continuous_pi": "Mean continuous cleavage weight over all ligands.",
                            "erap1_measured_only_exclude": "ERAP1 mean among ligands with measured P1 (exclude A,F,C,Q); continuous ERAP2.",
                            "erap1_measured_only_zero": "ERAP1 sets A,F,C,Q to 0 and retains all ligands in denominator; continuous ERAP2."},
            "comparisons": out}


class WithinGroups:
    """Shuffle the sorted 20 weight labels within each block for SH.weight_shuffle."""

    def __init__(self, blocks):
        residues = sorted(F.AASET)
        assert sorted("".join(blocks)) == residues
        self.indices = [[i for i, aa in enumerate(residues) if aa in block] for block in blocks]
        self.rng = random.Random(SEED)

    def shuffle(self, values):
        for ix in self.indices:
            sub = [values[i] for i in ix]
            self.rng.shuffle(sub)
            for i, v in zip(ix, sub):
                values[i] = v


def permutation_fit(y, p1, w, z, blocks):
    fit = stats(y, weights_for(p1, w), z)
    perm = SH.weight_shuffle(y, p1, w, lambda d: ES.design(d, z), WithinGroups(blocks), n_draws=N_DRAWS)
    np.testing.assert_allclose([fit["beta_D"], fit["t_D"], fit["beta_D_times_sd_D"]],
                               [perm["observed"][k] for k in SH.STATISTICS])
    return {"fit": fit, "permutation": {k: {s: perm["null"][k][s] for s in
            ("p_right", "p_two_sided_abs", "n_distinct_draws")} for k in SH.STATISTICS}}


def task7_physicochemical_and_rk_controlled_permutations():
    blocks = list(CLASSES.values())
    birdshot, erap1 = {}, {}
    for arm in SILAC.arm_dirs(RAW):
        r = select(SILAC, arm=arm, mask_name="unmasked", enc=E2)
        p1, y, z, w = r["p1"], r["y"], r["others"], r["wmap"]
        rk = np.isin(p1, ["R", "K"]).astype(float)
        z_rk = np.column_stack([z, rk])
        controlled = permutation_fit(y, p1, w, z_rk, ["RK", "".join(a for a in AA if a not in "RK")])
        joint = ES.fit_with_information(y, weights_for(p1, w), z_rk)
        controlled.update(beta_RK=joint["params"][-1], se_RK=joint["bse"][-1])
        birdshot[arm] = {"within_physicochemical": permutation_fit(y, p1, w, z, blocks),
                         "RK_adjusted_within_RK_status": controlled,
                         "RK_adjusted_unrestricted": permutation_fit(y, p1, w, z_rk, [F.AA])}

    def add_erap1(label, r, mask=None):
        sel = slice(None) if mask is None else mask
        erap1[label] = permutation_fit(r["y"][sel], np.asarray(r["p1"])[sel], W[E1], r["others"][sel], blocks)
    add_erap1("A375_FE", select(A375, n=1494, with_allele_fe=True))
    add_erap1("Shapiro_HAP1_FE", select(SHAPIRO, label="pooled"))
    add_erap1("Shapiro_HAP1_B4001", select(SHAPIRO, label="HLA-B*40:01"))
    for state, frame in aranha_designs().items():
        refs = read_json(RESULTS / "aranha2026_validation.json")["states"][state]["fits"]
        for label, mask, fe, ref_key in [
                ("FE", frame.allele.notna(), True, "pooled_allele_fe"),
                ("B4001", frame.allele.eq("HLA-B*40:01"), False, "HLA-B*40:01")]:
            rows = frame.loc[mask].to_dict("records")
            z, _ = AR.covariates(rows, fe)
            res = permutation_fit(frame.y[mask].to_numpy(), frame.p1[mask].tolist(), W[E1], z, blocks)
            np.testing.assert_allclose([res["fit"][k] for k in ("n", "beta_D", "se_D")],
                                       [refs[ref_key][k] for k in ("n", "beta_D", "se_D")])
            erap1[f"Aranha_HAP1_{state}_{label}"] = res
    r = select(B51, n=1317, e=E1)
    add_erap1("Guasp_B5101_ERAP1_KO_Pro2", r, np.array([v["peptide"][1] == "P" for v in r["rows"]]))
    return {"seed": SEED, "n_draws_per_fit": N_DRAWS, "classes": CLASSES,
            "method": "Shuffle residue weights within each block, sorted by residue within block. "
                      "Start random.Random(seed) anew for every fit. Outcomes and nuisance covariates stay fixed. "
                      "HC1 t and beta*population SD(D) are recomputed for each draw. "
                      "Right and absolute two-sided tails include ties and use the plus-one correction.",
            "RK_models": "Both models add I(P1 in {R,K}) to Z. The within-RK-status test shuffles separately "
                         "among R,K and the other eighteen residues; the unrestricted test shuffles all 20 labels.",
            "birdshot_continuous_erap2": birdshot, "primary_erap1": erap1}


def table_s2_values():
    # S2 displays n, beta and HC1 SE to three decimals; require a one-to-one match.
    manuscript = PROJECT / "paper" / "supplement.tex"
    if not manuscript.exists():
        with (ROOT / "data" / "revision_designs" / "table_s2_printed.csv").open() as handle:
            return [(int(r["n"]), float(r["beta"]), float(r["se"]), r["system"], r["contrast"])
                    for r in csv.DictReader(handle)]
    tex = manuscript.read_text()
    heading = r"\caption{\textbf{Reconciled terminal-residue score slopes"
    table = tex.split(heading, 1)[1].split(r"\end{tabular}", 1)[0]
    rows = []
    for line in table.splitlines():
        cells = [c.strip() for c in line.split("&")]
        if len(cells) != 10:
            continue
        n = re.fullmatch(r"\\num\{(\d+)\}", cells[3])
        if n is not None:
            slope = re.fullmatch(r"\$([+-]?\d+\.\d+)\$ \((\d+\.\d+)\)", cells[4])
            beta, se = map(float, slope.groups())
            rows.append((int(n[1]), beta, se, cells[0], cells[1]))
    assert len(rows) == 22
    return rows


def task8_table_s2_figure3_standardized_slopes():
    figure3_rows = importlib.import_module("03_make_figures_tables").direction_groups

    ledger = read_json(RESULTS / "authoritative_ledger.json")["primary_22_contrasts"]
    s2 = table_s2_values()
    plotted = [item for _, group in figure3_rows(RESULTS) for item in group]
    assert len(ledger) == len(s2)
    main = []
    for row in ledger:
        n, beta, se = (row[k] for k in ("n", "beta_D", "se_D"))
        [(s2n, s2b, s2se, system, contrast)] = [
            x for x in s2 if x[:3] == (n, round(beta, 3), round(se, 3))]
        figure_hits = [label for label, b, s in plotted if np.allclose([b, s], [beta, se], rtol=1e-8, atol=1e-12)]
        assert len(figure_hits) <= 1
        main.append({k: row[k] for k in ("cohort", "contrast", "encoding", "n", "beta_D", "se_D", "sd_D")}
                    | standardized(row) | {"table_s2": {"system_tex": system, "contrast_tex": contrast,
                                                        "n": s2n, "beta_printed": s2b, "se_printed": s2se},
                                          "figure3_label": next(iter(figure_hits), None)})
    assert len({tuple(r["table_s2"].values()) for r in main}) == 22
    assert len({r["figure3_label"] for r in main if r["figure3_label"]}) == len(plotted)

    second = {}
    for name, module, primary, continuous in [
            ("mock_over_erap2", PF, {"label": "mock_over_erap2", "with_allele_fe": True, "enc": EC},
             {"label": "mock_over_erap2", "with_allele_fe": True, "enc": E2}),
            ("ERAP2_KO", B51, {"n": 1382, "e": EC}, {"n": 1382, "e": E2}),
            ("GM19397_vs_GM19452", GM, {"seed_offset": 0, "enc": EC}, {"seed_offset": 2, "enc": E2})]:
        old, new = select(module, **primary), select(module, **continuous)
        for key in ("y", "p1", "others"):
            np.testing.assert_array_equal(old[key], new[key])
        (primary_row,) = [r for r in main if r["contrast"] == name and r["encoding"] == EC]
        assert primary_row["figure3_label"]
        np.testing.assert_allclose(captured_stats(old)["beta_D"], primary_row["beta_D"])
        second[name] = {"cohort": primary_row["cohort"], "encoding": E2, **captured_stats(new)}
    return {"standardization": "Predictor-only: beta_D and HC1 SE multiplied by marginal SD(D), ddof=0; y in log2 units.",
            "n_table_s2_model_rows": len(s2), "n_figure3_points": len(plotted),
            "primary_22_ledger_rows": main, "continuous_erap2_same_design": second}


def main():
    output = {"methods": {"capture_dir": str(R1 / "capture"), "results_dir": str(RESULTS),
                          "raw_dir": str(RAW), "aranha_raw_dir": str(ARANHA_RAW),
                          "aranha_design_dir": str(R1 / "design"), "standard_errors": "HC1",
                          "threads": {k: os.environ[k] for k in
                                      ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}}
    for task in (task1_b51_dko_and_2x2_interaction, task2_within_arm_replicate_splits,
                 task3_silac_adjusted_per_residue_and_fy_footprint, task4_a375_per_allele_information,
                 task5_T_erap2_length_sign_sensitivity, task6_spanning_sensitivities,
                 task7_physicochemical_and_rk_controlled_permutations, task8_table_s2_figure3_standardized_slopes):
        print(task.__name__, flush=True)
        output[task.__name__] = task()
    # Never leave a truncated result at OUTPUT if a fit or serialization fails.
    payload = json.dumps(output, indent=2, allow_nan=False) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=OUTPUT.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.replace(temp, OUTPUT)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

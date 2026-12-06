"""Refit the discovery restrictions and summarize same-genotype variability on frozen designs."""
import importlib
import numpy as np
import pandas as pd

revision = importlib.import_module("05_coauthor_revision_analyses")
from erap_stats import fit_with_information, residue_permutation


def fit_record(record, mask, *, motif_adjustment=None, shuffle_seed=None):
    p1 = np.asarray(record["p1"])[mask]
    weights = record["wmap"]
    d = np.array([weights[a] for a in p1])
    y, z = record["y"][mask], record["others"][mask]
    if motif_adjustment is not None:
        z = np.column_stack([z, pd.get_dummies(motif_adjustment[mask], drop_first=True)])
    z = z[:, np.ptp(z, axis=0) > 0]
    f = fit_with_information(y, d, z)
    row = {k: f[k] for k in ("n", "beta_D", "se_D", "p_wald_two_sided")}
    if shuffle_seed is not None:
        p = residue_permutation(y, p1, weights, z, shuffle_seed, revision.N_DRAWS)
        row.update(seed=shuffle_seed, p_beta=p["null"]["beta"]["p_right"],
                   p_HC1_t=p["null"]["t"]["p_right"], p_beta_sd=p["null"]["beta_sd"]["p_right"])
    return row


def main():
    r = revision
    selections = [
        ("DK1G8_R1", r.SILAC, {"arm":"A29_rep1", "mask_name":"unmasked", "enc":r.E2}),
        ("DK1G8_R2", r.SILAC, {"arm":"A29_rep2", "mask_name":"unmasked", "enc":r.E2}),
        ("PF97387", r.PF, {"label":"mock_over_erap2", "with_allele_fe":True, "enc":r.EC}),
        ("A375", r.A375, {"with_allele_fe":True, "n":1494}),
        ("Shapiro", r.SHAPIRO, {"label":"pooled"}),
        ("B5101_ERAP1_KO", r.B51, {"group":"ERAP1_KO", "n":1317, "e":r.E1}),
        ("B5101_ERAP2_KO", r.B51, {"group":"ERAP2_KO", "n":1382, "e":r.EC}),
    ]
    rows = []
    for cohort, module, labels in selections:
        rec = r.select(module, **labels)
        z = rec["others"]
        masks = {"all": np.ones(len(z), bool), "9mer": z[:,1] == 9,
                 "above_median_reference": z[:,2] > np.median(z[:,2])}
        for name, mask in masks.items():
            seed = rec["seed"] if cohort.startswith("DK1G8") else None
            rows.append(dict(cohort=cohort, subset=name, model="pooled", **fit_record(rec, mask, shuffle_seed=seed)))
        if cohort.startswith("DK1G8"):
            both = np.array([row["ko_abundance"] > 0 for row in rec["rows"]])
            rows.append(dict(cohort=cohort, subset="both_channels", model="pooled",
                             **fit_record(rec, both, shuffle_seed=r.SILAC.SEED_SCALEFREE+1)))
        if cohort == "B5101_ERAP1_KO":
            peptides = np.array([row["peptide"] for row in rec["rows"]])
            raw = pd.DataFrame(r.B51.contrast(r.guasp_data()[0], "ERAP1_KO"))
            np.testing.assert_array_equal(raw.peptide, peptides)
            np.testing.assert_allclose(raw.y, rec["y"], atol=1e-12)
            wt = raw.wt_abundance.to_numpy()
            ko = wt * 2**raw.y.to_numpy()
            masks["at_or_above_both_medians"] = (wt >= np.median(wt)) & (ko >= np.median(ko))
            p2 = np.array([p[1] for p in peptides])
            motif = np.select([p2 == "P", p2 == "A"], ["Pro2", "Ala2"], default="Other")
            for name in ("all", "9mer", "at_or_above_both_medians"):
                mask = masks[name]
                if name == "at_or_above_both_medians":
                    rows.append(dict(cohort=cohort, subset=name, model="pooled", **fit_record(rec, mask)))
                for model, sub, adjustment in [("P2_motif_FE", mask, motif), ("Pro2", mask & (p2 == "P"), None)]:
                    rows.append(dict(cohort=cohort, subset=name, model=model,
                                     **fit_record(rec, sub, motif_adjustment=adjustment)))
            for name, mask, adjustment in [("all", masks["all"], p2),
                                           ("Pro2_or_Ala2", np.isin(p2, ["P","A"]), motif)]:
                rows.append(dict(cohort=cohort, subset=name, model="P2_residue_FE",
                                 **fit_record(rec, mask, motif_adjustment=adjustment)))
    out = pd.DataFrame(rows)
    out.to_csv(r.RESULTS / "table_discovery_sensitivities.csv", index=False)
    print(out.to_string(index=False))
    splits = r.read_json(r.RESULTS / "coauthor_revision_analyses.json")["task2_within_arm_replicate_splits"]
    rows = []
    for cohort, records in [(c, v["splits"]) for c,v in splits["cohorts"].items()] + [
        ("all", [x for v in splits["cohorts"].values() for x in v["splits"]])]:
        fits = [x["fits"]["pair_mean"] for x in records]
        rows.append(dict(cohort=cohort, n=len(fits), n_abs_HC1_t_gt_1_96=sum(abs(f["t_D"]) > 1.96 for f in fits),
                         median_abs_beta_D=np.median([abs(f["beta_D"]) for f in fits])))
    df = pd.DataFrame(rows)
    df.to_csv(r.RESULTS / "table_replicate_precision.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

"""Reconcile the class-I atlas against its source records and score all C*03:04 ligands."""
import argparse
import bz2
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from validate_assignment import F, GENOTYPES, MARGIN, RANK_THRESHOLD
from config import resolve_monoallelic_path, resolve_results_dir

TARGET = "HLA-C*03:04"


def atlas_table(atlas, source):
    pairs = set(zip(atlas.allele, atlas.peptide))
    if len(pairs) != len(atlas) or not (atlas.peptide.str[0] == atlas.p1).all():
        raise ValueError("Atlas keys or P1 disagree with deposited peptide records")
    sources, backgrounds, allele_pmids = defaultdict(set), defaultdict(set), defaultdict(set)
    with bz2.open(source, "rt") as handle:
        for row in csv.DictReader(handle):
            if row["format"] != "MONOALLELIC" or row["mhc_class"] != "I":
                continue
            h, p = row["hla"].strip(), row["peptide"].strip().upper()
            if not h.startswith(("HLA-A*", "HLA-B*", "HLA-C*")) or not 8 <= len(p) <= 14 or set(p) - F.AASET:
                continue
            pmid = row["pmid"]
            sources[pmid].add((h, p))
            backgrounds[pmid].add(row["expression_dataset"])
            allele_pmids[h].add(pmid)
    if set.union(*sources.values()) != pairs:
        raise ValueError("Filtered source union differs from deposited atlas")
    multiplicity = Counter(atlas.peptide)
    rows = []
    for h, group in atlas.groupby("allele"):
        basic = group.p1.isin(["R", "K"])
        exclusive = group.peptide.map(multiplicity).eq(1)
        rows.append(dict(allele=h, n=len(group), n_basic=int(basic.sum()),
                         pct_basic=100 * basic.mean(), n_exclusive=int(exclusive.sum()),
                         n_exclusive_basic=int((exclusive & basic).sum()),
                         source_pmids="|".join(sorted(allele_pmids[h]))))
    df = pd.DataFrame(rows).sort_values(["pct_basic", "allele"])
    src = {p: dict(n_pairs=len(ps), n_alleles=len({h for h, _ in ps}), backgrounds=sorted(backgrounds[p]))
           for p, ps in sorted(sources.items())}
    print("sources", json.dumps(src), "overlapping pairs", len(set.intersection(*sources.values())),
          "shared alleles", sum(len(ids) > 1 for ids in allele_pmids.values()))
    print("atlas", len(df), len(pairs), len(multiplicity), int(df.n_basic.sum()))
    for scope, ends in [("atlas extrema", df.iloc[[0, -1]]),
                        ("named pair", df.set_index("allele", drop=False).loc[["HLA-B*51:01", "HLA-A*03:01"]])]:
        print(scope, ends[["allele", "n_basic", "n", "pct_basic"]].values.tolist(),
              "fold", ends.pct_basic.iloc[1] / ends.pct_basic.iloc[0])
    return df


def recall_table(atlas):
    from mhcflurry import Class1PresentationPredictor
    from mhcflurry.downloads import get_path

    peptides = sorted(atlas.loc[atlas.allele.eq(TARGET), "peptide"])
    predictor = Class1PresentationPredictor.load()
    panels = {"Birdshot": GENOTYPES["KO_donor"], "HAP1": GENOTYPES["HAP1"],
              "HAP1_plus_C1601": GENOTYPES["HAP1"] + ["HLA-C*16:01"]}
    scores = {}
    for h in sorted(set().union(*panels.values())):
        pred = predictor.predict(peptides=peptides, alleles={"sample": [h]}, include_affinity_percentile=True, verbose=0)
        scores[h] = pred.set_index("peptide", verify_integrity=True).loc[peptides]
    rows = []
    training_path = get_path("models_class1_presentation", "models/affinity_predictor_train_data.csv.bz2")
    training = set()
    for chunk in pd.read_csv(training_path, usecols=["allele", "peptide"], chunksize=100000):
        training.update(chunk.loc[chunk.allele.eq(TARGET), "peptide"])
    overlap = len(set(peptides) & training)
    for panel, alleles in panels.items():
        for score, margin in [("presentation_percentile", MARGIN), ("presentation_percentile", 1.0),
                              ("affinity_percentile", MARGIN)]:
            if panel == "HAP1_plus_C1601" and (score, margin) != ("presentation_percentile", MARGIN):
                continue
            # The benchmark sorts (rank, allele); panel-order argmin is a distinct
            # convention on exact ties, including two zero ranks at the 2x margin.
            for tie_rule, ranked in [("panel_order", alleles), ("allele_name", sorted(alleles))]:
                ranks = np.column_stack([scores[h][score] for h in ranked])
                if not np.isfinite(ranks).all():
                    raise ValueError(f"Non-finite {score} for {panel}")
                best_two = np.argsort(ranks, axis=1, kind="stable")[:, :2]
                best, second = np.take_along_axis(ranks, best_two, axis=1).T
                eligible = (best <= RANK_THRESHOLD) & (second >= margin * best)
                called = (best_two[:, 0] == ranked.index(TARGET)) & eligible
                rows.append(dict(panel=panel, score=score, rank_cutoff=RANK_THRESHOLD, margin=margin,
                                 tie_rule=tie_rule, n_reference=len(peptides), n_correct=int(called.sum()),
                                 recall_pct=100*called.mean(), n_eligible_best_ties=int(((best == second) & eligible).sum()),
                                 n_in_affinity_training=overlap))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    out = resolve_results_dir(args.results_dir)
    atlas = pd.read_csv(out / "ligand_features.tsv.gz", sep="\t", usecols=["allele", "peptide", "p1"])
    atlas_table(atlas, resolve_monoallelic_path()).to_csv(out / "table_atlas_basic_p1.csv", index=False)
    recall = recall_table(atlas)
    recall.to_csv(out / "table_c0304_assignment_sensitivity.csv", index=False)
    print(recall.to_string(index=False))

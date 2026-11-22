# HLA class I anchor architecture determines which ERAP1 and ERAP2 trimming preferences reach the cellular peptide repertoire

**Authors:** Amir Asiaee<sup>1,*</sup>, Matthew S. Krantz<sup>2</sup>, Simon A. Mallal<sup>3,5</sup>, and Elizabeth J. Phillips<sup>4,5,*</sup>  
<sup>1</sup>Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN 37203, USA  
<sup>2</sup>Division of Allergy, Pulmonary and Critical Care Medicine, Department of Medicine, Vanderbilt University Medical Center, Nashville, TN 37232, USA  
<sup>3</sup>Division of Infectious Diseases, Department of Medicine, Vanderbilt University Medical Center, Nashville, TN 37232, USA  
<sup>4</sup>Center for Drug Safety and Immunology, Vanderbilt University Medical Center, Nashville, TN 37232, USA  
<sup>5</sup>Institute for Immunology and Infectious Diseases, Murdoch University, Perth, WA 6150, Australia  
<sup>*</sup>Correspondence: `amir.asiaeetaheri@vumc.org` (A.A.), `elizabeth.j.phillips@vumc.org` (E.J.P.)

---

## Overview

Endoplasmic reticulum (ER) aminopeptidases ERAP1 and ERAP2 trim N-terminal (P1) residues from peptide precursors before presentation by major histocompatibility complex (MHC) class I molecules. This repository reproduces every quantitative analysis, figure, supplemental table (`Tables S1–S11`), and interactive R Markdown walkthrough benchmarking purified in vitro ERAP1 (*X*-SIINFEKL) and ERAP2 (*X*-ACC) cleavage kinetics against **20 cellular immunopeptidome contrasts** spanning **12 cell lines**, **7 public mass spectrometry cohorts**, and **200,801 mono-allelic HLA class I reference ligands across 92 alleles**.

Key findings reproduced by this code and the 5-report R Markdown suite:
1. **Continuous ERAP2 specificity vs. coumarin-peptide divergence (`Report 02`, `Figures 1–2`, `Tables 2, S1, S11B`):** Continuous fluorogenic ERAP2 cleavage rates track P1 ligand accumulation beyond 20-residue weight permutations in anti-HLA-A29 (`DK1G8`, `beta_D = +1.165, p = 0.004` and `+1.202, p = 0.009`) and deconvolved pan-HLA (`W6/32`, `+1.058, p = 0.029` and `+1.083, p = 0.032`) captures of isogenic *ERAP2*-knockout cells (`Venema Birdshot SILAC panel`). Prespecified 3-bin discretization dilutes the signal by over-weighting depleted leucine (`0.028 -> 0.50`), whereas cellular alanine ligands accumulate strongly (`#2` by unadjusted and covariate/allele-adjusted mean, `#1` by median) despite sitting at the single-residue coumarin assay floor (`0.005`), lifting Sanz-Bravo's `{A, K, M, R, Q}` classification to `R^2 = 8.0%–8.3%` (`p = 5.8e-4` and `1.4e-3`).
2. **Cross-cohort concordance & locked out-of-sample transfer (`Report 03`, `Figures 3–4`, `Tables S2, S3, S6, S9`):** Single-enzyme perturbations agree in positive trimming direction across 5 of 6 discovery arms (`Venema Birdshot` DK1G8 & W6/32, `Guasp HLA-B*51:01` *ERAP2* KO, `Nikopaschou A-375` ERAP1 allotypes, `Sanz-Bravo PF97387` *ERAP2* rescue, `Shapiro HAP1` *ERAP1* KO), and locked ERAP1 weights transfer out of sample to independent `Aranha et al. (2026)` `HAP1` *ERAP1*-KO cells across basal (`+0.244 +/- 0.058`) and IFN-$\gamma$-stimulated (`+0.264 +/- 0.042`) states while preserving the `HLA-B*40:01 > HLA-A*02:01 > HLA-C*03:04` allele ordering.
3. **Submotif resolution of the `HLA-B*51:01` Simpson's paradox & $2\times 2$ factorial interaction (`Reports 03–04`, `Figure 4`, `Table S10`):** Stratifying `721.221--HLA-B*51:01` by its P2 anchor (`Pro2` vs. `Ala2`) or adding P2-submotif fixed effects reverses the negative pooled *ERAP1*-KO slope (`-0.327 -> +0.425` within `Pro2`, `+0.208` with submotif FE; double-KO clones `+0.594` and `+0.593` within `Pro2`). Symmetric Kitagawa–Oaxaca decompositions and $2\times 2$ factorial interaction tests confirm that `Pro2 -> Ala2` compositional redistribution drives the pooled sign reversal while basic-residue scarcity (`<1%` Arg/Lys, $D^\top M_Z D \le 0.24$) prevents identifying multiplicative ERAP1–ERAP2 synergy on `HLA-B*51:01`.
4. **Biological replicate splits, deconvolution bounds & P1 coverage (`Reports 03–04`, `Figure 5`, `Figure S1`, `Tables S4, S5, S7, S11A`):** Across 69 pairwise within-genotype biological replicate splits (23 multi-replicate arms), median $|\beta_D|$ is `0.150` overall and `0.044–0.133` in normalized DIA/spectral-count cohorts (`5.3–6.7x` below enzyme perturbation slopes). Hidden-label mono-allelic mixture resampling reveals a 12-fold genotype-dependent swing in `HLA-C*03:04` assignment recall (`0.067` in 6-allele Birdshot vs. `0.810` in 3-allele HAP1).

---

## Public Datasets (100% Publicly Available)

No proprietary data are required. All 7 mass-spectrometry cohorts and the 92-allele reference atlas are fetched automatically by `scripts/00_download_data.py` (or by setting `AUTO_DOWNLOAD_PUBLIC_DATA=1` when knitting `notebooks/01_data_loading_and_qc.Rmd`), and compact derived JSON/CSV/TSV tables are bundled under `results/` so the R Markdown reports run out-of-the-box.

| Narrative Cohort Name | Public Accession | Primary Study | Cellular System & Design |
|---|---|---|---|
| **Venema Birdshot SILAC panel** | `PXD024109`; Zenodo `3833697`, `3833784`, `3833778`, `3833791`, `4268347` | Venema et al. (2021) | Birdshot EBV-LCL (`HLA-A*29:02+`), isogenic CRISPR *ERAP2* KO vs. WT, pre-lysis Phe/Tyr SILAC, serial `DK1G8` & `W6/32` IPs |
| **Guasp HLA-B*51:01 knockout panel** | `PXD012348` | Guasp et al. (2019) | `721.221--HLA-B*51:01` transfectant (WT, *ERAP1* KO, *ERAP2* KO, double-KO clones `#1` & `#19`, $2\times 2$ factorial) |
| **Nikopaschou A-375 allotype panel** | `PXD066752` | Nikopaschou et al. (2026) | *ERAP1*-KO `A-375` melanoma reconstituted with hypoactive allotype 10 vs. allotype 2, 3 bio x 2 tech DIA runs |
| **Sanz-Bravo PF97387 rescue panel** | `PXD007679` (9-run) | Sanz-Bravo et al. (2018b) | *ERAP2*-deficient `PF97387` LCL transduced with GFP-*ERAP2* vs. GFP mock & parental (`mAb 108-2C5`) |
| **Shapiro HAP1 knockout panel** | `PXD056426` | Shapiro et al. (2025) | Near-haploid `HAP1` *ERAP1* KO vs. WT (3 bio x 2 tech DIA runs plus `B2M`-KO contamination check) |
| **Aranha HAP1 basal & IFN-$\gamma$ panel** | `PXD085470` | Aranha et al. (2026) | Independent `HAP1` *ERAP1* KO vs. WT under basal (`UNT`) and IFN-$\gamma$ (`IFNG`) states (3 bio reps/arm, PEAKS spectral counts) |
| **Sanz-Bravo HLA-B*27:05 haplotype panel** | `PXD008500` | Sanz-Bravo et al. (2018a) | Four homozygous `HLA-B*27:05+` LCLs (`6370` Hap2, `LG2` Hap3, `C1R05` Hap8, `P50` Hap10 across two MS batches) |
| **Sanz-Bravo GM donor pair** | `PXD007679` (6-run) | Sanz-Bravo et al. (2018b) | `GM19397` (*ERAP2*-) vs. `GM19452` (*ERAP2*+) matched at *ERAP1* `Hap2/Hap2` |
| **Sarkizova-Abelin mono-allelic atlas** | MHCflurry `2.2.0` (`data_curated`) | Sarkizova et al. (2020); Abelin et al. (2019) | 200,801 MS ligands (130,606 distinct 8-14-mer sequences) across 92 classical HLA-I alleles |

---

## Repository Structure & Modular R Markdown Report Suite

```text
.
├── README.md
├── LICENSE
├── environment.yml
├── requirements.txt
├── Makefile
├── run_all.sh
├── data/
│   └── erap_weights.tsv            # Purified ERAP1 (X-SIINFEKL), ERAP2 (X-ACC), and C-term rates
├── results/                        # Bundled derived JSON/CSV/TSV summaries for immediate report execution
├── figures/                        # Publication PDF/PNG figures (Figures 1-6, Figure S1, Graphical Abstract)
├── src/
│   ├── config.py                   # Environment / CLI path resolution (DATA_DIR, RESULTS_DIR, FIG_DIR)
│   ├── features.py                 # P1 rates, length exposure, upstream +1 susceptibility, T(h)
│   └── shuffle.py                  # Permutation nulls for beta, t, and beta_sd
├── scripts/
│   ├── 00_download_data.py         # PRIDE / Zenodo / UniProt / MHCflurry downloader + SHA-256 checks
│   ├── 01_preprocess_features.py   # Reference ligand table, allele T(h) scores, and bootstrap/depth nulls
│   ├── 02_analyze_cohorts.py       # Runs cohort models, deconvolution checks, spanning, & sensitivities
│   ├── 03_make_figures_tables.py   # Reproduces Figures 1-6, Graphical Abstract, and Tables S1-S11
│   ├── 04_verify_results.py        # Self-contained quantitative audit of all output tables & JSONs
│   └── 05_coauthor_revision_analyses.py # 2x2 factorial DKO, 69 replicate splits, adjusted P1, A-375 alleles, class perms
└── notebooks/
    ├── report_helpers.py           # Portable path resolution for R + Python reticulate chunks
    ├── 00_index.Rmd / .html        # Master Index, Two-Layer Formulation, 7-Cohort Inventory & Overview
    ├── 01_data_loading_and_qc.Rmd / .html # Public Data Auto-Loader, Raw Schemas, Scale Contrast & QC
    ├── 02_erap_kinetics_and_epistasis_model.Rmd / .html # Enzymology, T(h), Adjusted P1 Shifts & Class Perms
    ├── 03_multi_cohort_perturbations_and_alleles.Rmd / .html # 20 Contrasts, A-375 Alleles, Deconvolution, Aranha & B*51
    └── 04_cellular_exceptions_sensitivity_and_figures.Rmd / .html # 2x2 Interaction, 69 Rep Splits, Spanning & Verification
```

---

## Quick Start: Knitting the R Markdown Report Suite or Running the Pipeline

```bash
# 1. (Optional) Download all raw public PRIDE/Zenodo/UniProt/MHCflurry exports (~12 GB)
python3 scripts/00_download_data.py --data-dir ./data/external

# 2. Knit the 5-report R Markdown suite (set AUTO_DOWNLOAD_PUBLIC_DATA=1 to auto-fetch raw files if not cached)
cd notebooks
for rmd in 00_index.Rmd 01_data_loading_and_qc.Rmd 02_erap_kinetics_and_epistasis_model.Rmd 03_multi_cohort_perturbations_and_alleles.Rmd 04_cellular_exceptions_sensitivity_and_figures.Rmd; do
  Rscript -e "rmarkdown::render('$rmd')"
done
```

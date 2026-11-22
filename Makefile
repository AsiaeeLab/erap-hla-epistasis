PYTHON ?= python3
RSCRIPT ?= Rscript
DATA_DIR ?= ./data/external
RESULTS_DIR ?= ./results
FIG_DIR ?= ./figures

export DATA_DIR RESULTS_DIR FIG_DIR OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=

.PHONY: all download preprocess analyze figures report verify clean

all: preprocess analyze figures verify report

download:
	$(PYTHON) scripts/00_download_data.py --data-dir "$(DATA_DIR)"

preprocess:
	$(PYTHON) scripts/01_preprocess_features.py --data-dir "$(DATA_DIR)" --results-dir "$(RESULTS_DIR)"

analyze:
	$(PYTHON) scripts/02_analyze_cohorts.py --data-dir "$(DATA_DIR)" --results-dir "$(RESULTS_DIR)"

figures:
	$(PYTHON) scripts/03_make_figures_tables.py --data-dir "$(DATA_DIR)" --results-dir "$(RESULTS_DIR)" --fig-dir "$(FIG_DIR)"

verify:
	$(PYTHON) scripts/04_verify_results.py --data-dir "$(DATA_DIR)" --results-dir "$(RESULTS_DIR)" --fig-dir "$(FIG_DIR)"

report:
	DATA_CACHE="$(DATA_DIR)" RESULTS_CACHE="$(RESULTS_DIR)" $(RSCRIPT) -e "rmarkdown::render('notebooks/eda_walkthrough.Rmd', output_file='eda_walkthrough.html', quiet=TRUE)"

clean:
	rm -rf "$(RESULTS_DIR)"/*.json "$(RESULTS_DIR)"/*.tsv* "$(FIG_DIR)"/*.pdf "$(FIG_DIR)"/*.png

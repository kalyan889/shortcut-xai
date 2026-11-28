# Can SHAP Catch a Cheating Clinical Model?

High-risk project for *AI in Healthcare*. The project is a synthetic ICU cohort with **exact ground-truth
Shapley values**, into which we plant shortcuts (a single leaking column, or the same leak spread
across four workflow counts), pulse-oximetry measurement bias, and label (under-diagnosis) bias. We then
test whether SHAP explanations detect each problem and whether explanation-guided fixes repair it.

## Layout

```
src/
  simulator.py      synthetic ICU cohort; true additive log-odds risk -> exact true Shapley values
  shapley.py        interventional Shapley estimator (antithetic permutation sampling) + brute-force exact
  experiments.py    E0 estimator validation, E1 shortcuts, E2 bias + mitigations, E3 real-data check
  make_figures.py   regenerates every figure in figures/
  demo.py           a few-second live demo, writes nothing to disk
notebooks/
  demo.ipynb        walkthrough: run the demo, load the saved results, show the figures
results/            CSV outputs of the full run (all numbers in the report come from here)
figures/            PDF + PNG figures
report/             ACM sigconf LaTeX source (main.tex, references.bib) and compiled preview
script/             narration script for the recorded presentation
```

## Reproduce

Requirements: Python 3.10+ (tested on 3.13). No GPU and no SHAP package needed.

```bash
pip install -r requirements.txt
cd src
python experiments.py all     # ~7 min on 2 CPU cores; writes ../results/*.csv
python make_figures.py        # writes ../figures/*.pdf|png
python demo.py distributed    # quick demo (also: python demo.py concentrated)
```

`python experiments.py all --quick` runs a smaller version for testing. **It overwrites `results/`**,
so re-run the full command before regenerating figures.

## Report

`report/main.tex` targets the official ACM class (`\documentclass[sigconf]{acmart}`). Upload
`main.tex`, `references.bib` and the `figures/` folder (PDFs) to Overleaf and compile with pdfLaTeX +
BibTeX.

## Key results (5 seeds each)

| Finding | Number |
|---|---|
| Concentrated shortcut ranked 1st/2nd once it costs ≥2 AUROC points | 15/15 models |
| SHAP share of shortcut vs external AUROC drop | r = 0.94 |
| Distributed shortcut in top 5 at moderate strength | 27% of models (vs 100%) |
| Grouped, null-calibrated SHAP detection (ρ ≥ 0.5), false alarms at ρ = 0 | 100%, 0/10 |
| Missed true deteriorations, group G vs others (both biases) | 48% vs 28% |
| Only fix restoring equal TPR **and** calibration | 5% gold-standard chart audit |

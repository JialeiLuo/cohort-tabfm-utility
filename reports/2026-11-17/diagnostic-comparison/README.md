# Predictive diagnostic comparison: LaTeX results report

**Editable current version:** results.tex and latex_source.zip now include a detailed planned-next-analyses section, successfully compiled in the desktop editor. The existing predictive_diagnostics_results.pdf is the earlier four-page snapshot; compile the current source in the editor or Overleaf for the revised version. Slide decks remain historical/optional.

The report covers the executed design and exact diagnostics, two corruption-response figure sets with seed trajectories, all six diagnostics against expected log-loss deterioration, within-seed risk-ranking summaries with SD, diagnostic-ranking agreement, risk magnitudes, interpretation and limits. It adds no inference, new model experiment, significance test or mathematical research. Figures are vector PDFs, redrawn only from existing full-precision tables.

## Edit or compile

Upload `latex_source.zip` to Overleaf, set `results.tex` as the main file and use pdfLaTeX. All four figures and the generated table are included; Python is not required to compile. To compile locally, run twice from this folder:

```sh
pdflatex -interaction=nonstopmode -halt-on-error results.tex
```

This creates results.pdf; the delivered copy is named predictive_diagnostics_results.pdf. A standard TeX distribution with geometry, lmodern, amsmath, amssymb, booktabs, tabularx, graphicx, microtype, caption, hyperref, fancyhdr and float is required.

`make_figures.py` can optionally redraw the four vector figures and rank table using NumPy and Matplotlib. It defaults to the included data/ CSVs. `figure_manifest.json` preserves original input hashes and the figure-generation environment. The main manifest records the report hash and TeX compiler. Scientific experiment versions remain in the central ENVIRONMENT.md and historical run manifests. Do not substitute the figure-generation environment for the model-inference environment.

## Reference format and checks

Format was informed by the actual Caroline result figures, Moritz two-page update and Rupali results tables in the read-only public repository snapshot505b618485b8582f68e530be5159972d7d1a59dc. Only this project's own results appear in the report. See presentations/2026-11-17/results-focused/README.md for exact public reference links. The shared repository remains unchanged.

Original four-page PDF snapshot: compiled with pdfLaTeX; no unresolved references or overfull/underfull box warnings. All four pages were rendered and visually inspected. Report risk values were checked against the original CSV. These are document and numerical-consistency checks, not scientific-significance tests.

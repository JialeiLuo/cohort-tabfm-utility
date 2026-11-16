# Experiment index

The formal two-feature pipeline is separate from the earlier one-dimensional exploratory work. Scores from different datasets, checkpoints or test sets must not be pooled as if they were one controlled comparison.

## Current two-feature pipeline

All use Python 3.12.14, TabPFN package 6.4.1 with the explicit original V2 checkpoint. DGP: X1,X2 iid N(0,1), Y|X ~ Bernoulli(sigmoid(2X1+X2)).

| Milestone | Design | Results | Executed script |
|---|---|---|---|
| Phase 1 | Nested contexts 20/50/100; 512 common test rows; one data draw | [Explanation and plot](outputs/phase1-context-sizes-2026-11-16/EXPLANATION.md) | outputs/phase1_context_sizes.py |
| Phase 2 | 200-row reference, 2,000 independent test rows; one data seed | [Baseline report](outputs/phase2-baseline-2026-11-16/REPORT.md) | outputs/phase2_baseline.py |
| Phase 3 label noise | Independent 200-row synthetic base; six flip probabilities; ten data seeds | [Report](outputs/phase3-label-noise-2026-11-16/REPORT.md) | outputs/phase3_label_noise.py |
| Phase 3 X2 shuffle | Same bases/controls/tests; six selected-row fractions; ten data seeds | [Report and first cross-mechanism comparison](outputs/phase3-feature-shuffle-2026-11-16/REPORT.md) | outputs/phase3_feature_shuffle.py |

Analysis scripts are alongside their inference scripts with an _analysis suffix. Seed-42 Phase 2 reference inference was reused in label-noise experiments; all Phase 3 reference and clean predictions were reused for X2 shuffling. Existing result folders are protected against accidental overwrite.

## Presentation-first diagnostic comparison

[Stage D report and figure pack](outputs/diagnostic-comparison-2026-11-16/README.md) reuses all completed two-mechanism probabilities: 110 unique seed/condition combinations, six nonredundant diagnostics plus redundant binary W1, original-truth risk gaps, four inspected PNG/SVG figure sets and descriptive within-seed rank summaries. Executed script: outputs/present_diagnostic_comparison.py. Zero new model fits. Mathematical explanation is deferred. --render-only redraws the figures from saved tables.

## Earlier exploratory work and installation check

| Study | Difference from current design | Record |
|---|---|---|
| Original October pilot | One feature sigmoid(2x), 256 context rows, one seed; corruption copied reference rows | [Original record](outputs/experiment_record.md) |
| November repeated exploratory study | Same one-feature/copy-reference corruption; ten seeds | [Report](outputs/utility-study-2026-11-16/REPORT.md) |
| Iris installation example | Three classes, real built-in dataset, different TabPFN package/checkpoint | [README](cohort-tabpfn/README.md) |

Earlier proposal/meeting/theory notes in outputs/ are preserved as historical research documents, not replacements for the current user-supplied pipeline. See [the historical log](docs/RESEARCH_LOG.md) for the sequence of decisions and [PROGRESS.md](PROGRESS.md) for current status.

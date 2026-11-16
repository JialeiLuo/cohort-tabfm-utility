# Presentation notes: initial diagnostic comparison

## Purpose and setup

Compare how predictive diagnostics assess the same saved TabPFN forecasts. Data are a controlled binary DGP with two independent Gaussian features and probability sigmoid(2X1+X2). There are ten data seeds, 200-row reference and independent synthetic contexts, and 2,000 original-population test inputs per seed. The same pretrained TabPFN V2 was used throughout. This analysis adds no new model inference.

Per seed we compare 11 candidates: one clean synthetic control, five positive label-flip levels and five positive X2-shuffle levels. The clean control is shared and counted once, giving 110 seed/condition points. Seven metric values are saved, but binary unit-cost Wasserstein-1 equals TV, leaving six nonredundant diagnostic panels.

## Suggested figure order

1. **01_label_noise_response** establishes how each diagnostic responds to label corruption. Thin lines are individual data seeds; thick line is the mean. Each panel has its own units and scale: a taller raw number does not mean a better diagnostic. Zero corruption is an independent clean context, so disagreement need not be zero.
2. **02_feature_shuffle_response** changes the failure mechanism. Individual feature value collections and label counts are preserved, but X2 values are reassigned between rows. Response paths are more variable; fresh within-subset permutations across severity contribute randomness. Alpha and beta are different intervention parameters.
3. **03_diagnostics_vs_loss** is the central six-way comparison. Each panel uses one discrepancy on the horizontal axis and the SAME signed expected log-loss gap on the vertical axis. Above zero means worse than the reference-context predictor; below zero means better. Orange circles are label flips, blue triangles feature reassignment, gray circles clean synthetic controls. An association is visible, but the cloud does not define a universal acceptance threshold.
4. **04_ranking_comparison** summarises ordering. Left: Spearman correlation between diagnostic scores and separately declared risk targets, calculated across 11 candidates within each seed and then averaged over ten seeds. Right: Kendall tau-b agreement between the diagnostic orderings, also calculated within seed then averaged. Both statistics equal one for identical non-tied ordering; they can be negative for opposing order. These are rank summaries, NOT percentages of correctly predicted labels or calibrated reliability probabilities.

## Three defensible observations

- Substantial label noise produces larger mean scores across all six diagnostic families in this pilot, while individual small-severity steps need not be monotone.
- X2-reassignment responses are more variable. Both clean sampling variation and random reassignment matter; the plots alone do not isolate a mathematical cause for every wiggle.
- Diagnostics mostly agree on candidate ordering in this candidate pool. Mean within-seed correlations with signed log-loss gaps range from about 0.898 to 0.915. The small differences are descriptive; no metric-superiority test was run and no winner is established.

TV and Wasserstein are identical here by the binary unit-cost construction, not independent empirical confirmations. Brier-induced discrepancy compares two forecast probabilities; outcome Brier loss evaluates a forecast against outcomes/truth. Keep these names separate when presenting.

## Optional numeric summary

Mean and sample SD of WITHIN-SEED Spearman correlation with the signed expected log-loss gap. SD describes differences among ten seeds; it is not a confidence interval.

| Diagnostic | Mean rho | Sample SD |
|---|---:|---:|
| Reverse KL | 0.907 | 0.193 |
| Forward KL | 0.898 | 0.238 |
| JS divergence | 0.915 | 0.216 |
| Brier-induced discrepancy | 0.904 | 0.248 |
| TV (= binary W1) | 0.912 | 0.206 |
| Hellinger | 0.905 | 0.202 |

## Short spoken summary

“We compared six nonredundant predictive diagnostics on the same fixed-TabPFN forecasts under label noise and targeted feature reassignment. The same original-distribution test inputs were used for all candidates within each data seed. All diagnostics respond to substantial corruption, and their candidate orderings are broadly similar in this pilot. There are differences in individual scores and orderings, but the small average ranking differences do not establish a best method. This is an initial empirical comparison; uncertainty-based superiority claims and mathematical explanations remain future work.”

## Limits to say aloud

One DGP, one probe, two mechanisms, ten data seeds and a fixed mixed candidate pool. Strong-corruption cases and severity ordering can make associations high. Seed/condition points share controls and are not 110 independent experiments. Signed deterioration and absolute change are different targets. No universal numerical cutoff, significance claim, learned-generator validation or theoretical result is asserted. Mathematical explanation is intentionally deferred for now.

## Exports and reproducibility

Every figure has PNG and SVG versions. SVG is scalable/editable for inclusion in slides or a report; PNG is convenient for previewing. The source script is ../present_diagnostic_comparison.py. Its --render-only option redraws figures from saved CSV tables without recalculating diagnostics. Original arrays and all full-precision metric/rank tables remain in the result folder.

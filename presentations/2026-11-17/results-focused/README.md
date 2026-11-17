# Results-focused cohort presentation

**Current presentation:** predictive_diagnostics_results.pptx (12 slides: 9 main, 3 backup), with editable charts/tables and speaker notes. Use this version for the research update. The previous 16-slide deck is retained as an explanatory guide.

## Main results

1. Diagnostic responses to label flips: all six families, seed trajectories and means.
2. Responses to X2 reassignment, using the same layout and labelled scales.
3. All six diagnostic scores against signed expected log-loss deterioration.
4. Within-seed correlations with four risk targets, including signed-log correlation SD.
5. Mean Kendall agreement between metric rankings.
6. Expected log loss for candidate/reference/truth forecasts and numerical endpoint summaries.

Compact executed-design slide precedes results; interpretation/limits follows. Definitions, risk formulas and versions are backup slides. Notes explain axes, controls, sampling units and caveats. No new inference, experiments, significance tests or theory were added. SD describes the ten seed coefficients; it is not a confidence interval.

## References inspected, read only

Public repository snapshot: 505b618485b8582f68e530be5159972d7d1a59dc.

- [Caroline: classification TabPFN result figure](https://github.com/carobgt/predictive-fidelity/blob/505b618485b8582f68e530be5159972d7d1a59dc/experiments/caroline/results/clf_tabpfn.png): side-by-side metric responses to mechanisms. Read the actual saved figure rather than treating the stale README status as evidence of execution.
- [Moritz: results plots](https://github.com/carobgt/predictive-fidelity/tree/505b618485b8582f68e530be5159972d7d1a59dc/experiments/moritz/figures) and [two-page project update](https://github.com/carobgt/predictive-fidelity/blob/505b618485b8582f68e530be5159972d7d1a59dc/experiments/moritz/updates/update1/project_update1.pdf): labelled comparisons, truth/reference distinction, evidence with interpretation. Both PDF pages rendered and reviewed.
- [Rupali: replicated results](https://github.com/carobgt/predictive-fidelity/blob/505b618485b8582f68e530be5159972d7d1a59dc/experiments/rupali/classification_vs_regression/RESULTS_V2.md) and the linked task_differences figure: explicit endpoints, comparison pools, variability and bounded conclusions.

These references inform presentation structure and evidence density only. No collaborator numbers or images are reproduced. This pilot does not inherit the coverage, confidence intervals or scientific conclusions of those studies. Shared repository unchanged.

## Rebuilding

`build.mjs` and `data.json` retain the full authoring source and input tables. Use the Codex bundled artifact-tool Node runtime, set RUNTIME_NODE_MODULES and link node_modules as appropriate. COHORT_DECK_BUILD controls the private build workspace; the source defaults to the original /private/tmp path. Runtime helper import paths may need adjusting on another computer. Native chart snapshots round to14 significant digits, beyond displayed precision; scientific CSVs remain unchanged. Temporary renders and check receipts are kept out of the repository. The manifest records the output hash and check scope.

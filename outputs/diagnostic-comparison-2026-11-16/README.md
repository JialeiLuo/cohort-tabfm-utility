# Predictive diagnostics: presentation-ready pilot comparison

This milestone compares diagnostics on existing fixed-TabPFN predictions. No model inference, new datasets, perturbations or theoretical research were added. Results are descriptive for one binary DGP, two mechanisms and ten data seeds.

## Start with these figures

1. **01_label_noise_response**: six diagnostic responses to label noise. Each panel has its own scale; numerical heights across metrics are not comparable. Thin lines are seeds, thick line is their mean. Zero noise still uses an independent synthetic sample.
2. **02_feature_shuffle_response**: same diagnostic set for X2 reassignment. The selected-row fraction is not interchangeable with label-flip probability. Within-subset permutations are redrawn across levels, so wiggles also contain permutation randomness.
3. **03_diagnostics_vs_loss**: six views of the same 110 contexts. Horizontal is forecast disagreement; vertical is expected log-loss gap against the real-context predictor. Above zero means worse, below means better. A nonnegative discrepancy does not encode the direction of improvement.
4. **04_ranking_comparison**: left compares each diagnostic with separately declared signed/absolute log/Brier gaps; right compares diagnostic orderings. Each coefficient uses the same 11 candidates within a seed, then ten coefficients are averaged. Colour does not measure statistical significance.

Each figure is exported as a high-resolution PNG and editable/scalable SVG. A candidate is one supplied context, not a newly trained neural model. All refer to reference/candidate forecasts on the same original-population query inputs.

## What is being compared

| Displayed diagnostic | Meaning |
|---|---|
| Reverse KL | Candidate-weighted disagreement with reference |
| Forward KL | Reference-weighted disagreement with candidate |
| JS | Symmetric bounded divergence, natural logs |
| Brier-induced discrepancy | Mean squared class-1 probability difference; not outcome Brier loss |
| TV (= binary W1) | Mean absolute class-1 probability difference |
| Hellinger | Mean normalized square-root-probability distance, not squared distance |

Wasserstein is included numerically and verified equal to TV for the binary unit-cost outcome geometry. It is not drawn as a duplicate independent method. Vector squared discrepancy equals twice scalar Brier discrepancy. Different units and normalisations prevent direct comparison of raw score magnitudes.

## Descriptive rank summary

Mean within-seed Spearman correlation (11 mixed candidates per seed). No formal metric-superiority comparison is implied.

| Diagnostic | Signed log gap | Absolute log gap | Signed Brier gap | Absolute Brier gap |
|---|---:|---:|---:|---:|
| Reverse KL | 0.907 | 0.904 | 0.895 | 0.895 |
| Forward KL | 0.898 | 0.898 | 0.881 | 0.885 |
| JS | 0.915 | 0.910 | 0.902 | 0.902 |
| Brier discrepancy | 0.904 | 0.906 | 0.894 | 0.911 |
| TV (= W1) | 0.912 | 0.910 | 0.902 | 0.905 |
| Hellinger | 0.905 | 0.914 | 0.892 | 0.903 |

## Reading and presenting the result

These figures answer how the diagnostics respond and how their finite-grid assessments compare. They do not establish a universal best metric. The severity ladder and easy high-corruption candidates can create high rank associations; rankings within other pools or mechanisms may differ. Signed improvement versus deterioration and magnitude of utility change are different endpoints.
The figures should be used to identify visible agreements/disagreements and formulate follow-up questions. Similar rankings are a valid preliminary result. A probability-tail explanation or a general risk bound is deliberately deferred. No numerical acceptability threshold, statistical significance conclusion or real-generator validation is claimed.

## Data, calculations and reproducibility

candidate_metrics.csv contains all 110 contexts, seven metric values including redundant binary W1, original-truth risks and signed/absolute gaps. summary.csv gives ten-seed means/SDs/ranges. within_seed_spearman.csv, rank_summary.csv and within_seed_metric_agreement.csv retain every coefficient. pointwise/ contains per-query diagnostics and paired expected-loss differences, aligned by condition_names and metric_names in each NPZ.
metadata.json records numerical conventions, full input fingerprints and zero new inference. environment_snapshot.json records the installed environment. Existing source scores and gaps were reproduced below 1e-10 absolute error; transformations, identities, alignment and finite values were checked. Figure layout was inspected before publication.
Execution script: ../present_diagnostic_comparison.py. The script refuses to overwrite an existing result directory. Original experiment files are unchanged.

## Preview: comparison against predictive loss

![Six diagnostic-versus-loss panels](03_diagnostics_vs_loss.png)

All panels show the same contexts with different horizontal diagnostic scales. Dashed horizontal zero means equal expected loss to the reference predictor. Vertical position does not change across panels.

## Preview: ordering summary

![Within-seed rank comparisons](04_ranking_comparison.png)

Left: relationship with risk targets; right: agreement between diagnostics. These are descriptive averages of within-seed coefficients, not prediction accuracies or statistical superiority tests.

For captions, a short talk track and limitations, read [PRESENTATION_NOTES.md](PRESENTATION_NOTES.md). All four figures are available as PNG/SVG pairs and bundled in presentation_figures.zip. To redraw only the figure layouts, run the experiment script with --render-only; this uses the saved CSV tables.

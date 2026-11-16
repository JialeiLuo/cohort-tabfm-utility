# Research progress

Updated: 16 November 2026. Current milestone: Phase 3 second mechanism executed, recomputed and visually inspected. Previous detailed entries are preserved in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

## Pipeline checklist

- [x] Phase 1, 1.1–1.7: environment, two-feature binary example, probability inspection and 20/50/100 context comparison. Technical execution/explanation complete; independent user understanding is not assumed from running code.
- [x] Phase 2, 2.1–2.7: known-truth DGP, 200-row reference and independent 2,000-row test set, baseline proper losses and both truth-KL directions.
- [x] Phase 3, 3.1–3.6: independent 200-row synthetic base, six label-flip levels, ten data seeds, saved probabilities and inspected outputs.
- [x] Phase 3, 3.7: targeted X2 reassignment at six levels over the same ten seeds, with features/label marginals preserved and complete mappings saved.
- [x] Phase 4, 4.1–4.9 calculations/plots: log/Brier scores; signed and absolute utility gaps; both reference-KL directions and JS; truth comparison; diagnostic/severity/utility plots; seed variation, for the two chosen mechanisms.
- [ ] Phase 4 scientific completion: a general statement of diagnostic reliability is not established. Current conclusions are restricted to these two mechanisms and this DGP/probe.
- [x] Phase 5 initial exploration: compare mechanisms and describe nonmonotone paths and selected-grid rank inversions.
- [ ] Phase 5, 5.2–5.5/5.7: inspect concrete discrepancies, quantify what “small/large” means for the chosen utility target, replicate selected interventions, examine context-size dependence across draws and choose a robust finding. Another TabFM (5.6) remains optional.
- [ ] Phase 6: develop and validate an empirical-motivated proposition/counterexample with explicit assumptions. Proper-score identities are already explained and numerically checked, but no general diagnostic theorem is claimed.

## Current fixed setup

Two-feature Gaussian/logistic DGP; 200-row reference and synthetic contexts; 2,000 original-population test rows per seed; data seeds 42–51; model seed 42; TabPFN V2, two estimators, four CPU threads. Python 3.12.14 / TabPFN package 6.4.1 / PyTorch 2.2.2. Exact versions and checkpoint hashes: [ENVIRONMENT.md](ENVIRONMENT.md). Per-experiment historical metadata remains unchanged.

## Latest results

| Synthetic context | Mean expected log loss | Mean gap vs real reference | Mean reverse KL | Mean observed accuracy |
|---|---:|---:|---:|---:|
| Independent clean | 0.44430 | -0.00372 | 0.02803 | 0.79125 |
| Full X2 reassignment | 0.51200 | +0.06398 | 0.08282 | 0.74605 |
| 50% label flipping | 0.69400 | +0.24597 | 0.42917 | 0.48905 |

Means across ten data seeds; SDs/ranges are in the reports. The mechanisms' numerical severity parameters are not interchangeable. Full X2 reassignment retains X1 signal; 50% label noise removes all predictive signal in its corrupted population. The X1-only population benchmark averages expected log loss 0.49620, with converged numerical quadrature.

Each marginal feature distribution and exact label count can be preserved while predictive utility deteriorates. Predictive dependencies matter. Reverse KL also contains clean context-sampling variation and reference error; it is not identical to true risk deterioration.

Exploratory two-mechanism comparison: 110 unique seed/condition points, including each shared clean control once. On a fixed grid of 250 within-seed cross-mechanism pairs, 21 signed-gap and 28 absolute-gap rankings differ from reverse-KL rankings. Pairs share seeds and are dependent. These are descriptive ranking observations, not independent tests, calibrated thresholds or counterexamples to every possible risk bound.

Shuffle severity paths include fresh permutation randomness at each level; selected sets are nested but assignments are not. A nonmonotone path cannot be attributed solely to the diagnostic. Replicate selected permutations before making a stronger claim.

## Completed work and verification for this milestone

- Reused all ten saved reference/clean controls and original test datasets; no control inference rerun.
- Executed 50 new nonzero-shuffle contexts after inspecting seed 42.
- Reconstructed every mapping, checked feature/label preservation, fixed neural state, class probabilities and original source arrays.
- Recomputed all 60 shuffle metric rows from saved arrays and checked proper-score identities and gap decompositions.
- Numerically checked the X1-only benchmark with 40/80-node quadrature; difference below 1e-8 in probability.
- Inspected the plot and report. Refreshed versions without changing dependencies or checkpoints.
- Tidied README/navigation and separated current progress from preserved detailed history; previous result paths and scripts remain in place.
- Added a plain explanation of [implementation checks](docs/IMPLEMENTATION_CHECKS.md), following the user's question. These are correctness/bookkeeping checks, not scientific confirmation.

Results: [latest report](outputs/phase3-feature-shuffle-2026-11-16/REPORT.md). Full catalogue: [EXPERIMENTS.md](EXPERIMENTS.md).

## GitHub update policy

User preference: one push per substantial verified research milestone or coherent maintenance batch, rather than per seed/file/small step. Include code, data/results, plots, interpretation, versions and this progress file together. Notify the user after every successful push, with a link and concise description. Verify privacy and remote commit. See GITHUB_SYNC.md and AGENTS.md. If blocked, preserve local work and say it has not been uploaded.

## Next bounded milestone

Use the completed two-mechanism data to inspect within-seed diagnostic/utility ranking inversions, separately for signed deterioration and absolute utility change. Identify the role of reference error and choose a small number of cases to repeat over independent permutation draws. Record selection as exploratory. Use those replications to decide the precise empirical finding worth explaining theoretically, before enlarging the benchmark or introducing another TabFM.

## Understanding and presentation milestone — 16 November 2026

The user asked to pause interpretation of further experiments and explain the design before presenting. Added docs/EXPERIMENT_WALKTHROUGH.md with invented-feature meanings, original versus synthetic distribution, actual dataset sizes, fixed TabPFN conditioning, both corruption mechanisms, probability/loss/KL definitions, panel-by-panel plot reading, defensible conclusions and a presentation introduction. The existing reports, plots and code were checked to ensure the explanation matches executed work. No new inference, dataset generation or scientific result was added. Understanding is not claimed as assessed; further empirical expansion should wait until the user is comfortable with this material.

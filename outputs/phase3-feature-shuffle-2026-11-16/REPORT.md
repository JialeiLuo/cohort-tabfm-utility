# Phase 3 second mechanism: break the X2 relationship

## Completed milestone

Phase 3 task 3.7 is executed across ten preselected data seeds (42–51), with implementation checks and saved-data recomputation. All earlier reference and clean-synthetic predictions were reused. Five nonzero shuffle levels per seed required 50 new inference wrappers; no control inference was repeated. Phase 3 is now complete for the two chosen mechanisms.

## Why this intervention

Rather than shuffle all labels, which closely overlaps with heavy label noise in this balanced binary setting, this experiment reassigns only X2. For beta=0/0.10/0.25/0.50/0.75/1, choose round(200 beta) rows from one random row order, then uniformly permute X2 within that subset. X1 and every label are unchanged. The full collection of X2 values is unchanged, so every individual feature marginal and the exact label balance are preserved. The joint sample, including X2–Y and finite-sample X1–X2 relationships, may change.
Selected subsets are nested; their independently drawn permutations are not nested assignments. Fixed points are allowed. Beta is the fraction selected for reassignment, not a label-flip probability or the fraction whose values necessarily change. Realised changes and mappings are saved.

The reference context, synthetic base and 2,000 original-distribution test inputs per seed are exactly those from the label-noise milestone. The original pretrained V2 weights and ensemble settings are fixed. No learned synthetic-data generator is involved.

## Results

Mean ± sample SD across ten data seeds; SD is variability, not a confidence interval. Positive loss gap means deterioration. Expected loss integrates over Y under the original truth at each sampled test input.

| Selected fraction beta | Actual changed fraction | Expected log loss | Gap vs reference | Reverse KL candidate→reference | Observed accuracy |
|---|---:|---:|---:|---:|---:|
| 0.00 | 0.00000 ± 0.00000 | 0.44430 ± 0.00968 | -0.00372 ± 0.01673 | 0.02803 ± 0.01634 | 0.79125 ± 0.01076 |
| 0.10 | 0.09350 ± 0.00669 | 0.44925 ± 0.01402 | 0.00122 ± 0.02152 | 0.03332 ± 0.01775 | 0.78865 ± 0.01321 |
| 0.25 | 0.24450 ± 0.00599 | 0.45277 ± 0.01360 | 0.00475 ± 0.02049 | 0.03060 ± 0.01337 | 0.78460 ± 0.01088 |
| 0.50 | 0.49550 ± 0.00497 | 0.47516 ± 0.01906 | 0.02714 ± 0.02757 | 0.05024 ± 0.02254 | 0.77140 ± 0.01669 |
| 0.75 | 0.74500 ± 0.00471 | 0.50459 ± 0.02707 | 0.05657 ± 0.03186 | 0.07826 ± 0.04805 | 0.74970 ± 0.02690 |
| 1.00 | 0.99450 ± 0.00550 | 0.51200 ± 0.01813 | 0.06398 ± 0.02506 | 0.08282 ± 0.03817 | 0.74605 ± 0.01690 |

Expected log loss was nondecreasing across all six levels in 2/10 runs; reverse KL in 0/10. Nominal severity is not a guarantee of monotone realised damage to a finite probe.

## Interpretation

Preserving every one-dimensional marginal is not sufficient to preserve predictive utility: the pairing of feature values with labels matters. At full X2 reassignment, useful X1 information is retained. Therefore this is a targeted information-loss intervention, not an uninformative-context control.
In the ideal population limit, a fully shuffled context has conditional m(x1)=E_Z[sigmoid(2x1+Z)] for independent Z~N(0,1). This differs from the original p(x1,x2), but still predicts using X1. Finite permutations can retain self-matches and accidental correlations, so the formula is a population interpretation, not an exact conditional law of this particular 200-row dataset or a claim about TabPFN output.
The X1-only population forecast has original-test expected log loss 0.49620; full-shuffle TabPFN averages 0.51200. The benchmark is computed by 80-node Gauss–Hermite quadrature; agreement with 40 nodes was checked below 1e-8 in probability. It uses knowledge of the DGP and is not a fitted model.

Earlier 50% label flipping gave mean expected log loss 0.69400 and gap +0.24597. That intervention removes all predictive signal in its corrupted population; shuffling X2 retains X1 signal. Equal numerical severity values across the two mechanisms do not mean equal corruption strength.

## First cross-mechanism diagnostic comparison

cross_mechanism_points.csv contains 110 unique seed/condition points: ten shared clean controls, 50 positive-noise cases and 50 positive-shuffle cases. Shared clean controls are included only once. Both KL directions, JS, signed gaps and absolute gaps are available. All diagnostics are categorical divergences averaged over the same original-population inputs; signed risk gaps use proper loss under original truth.
Across the fixed grid, 21/250 within-seed cross-mechanism pairs rank differently under reverse KL and signed expected log-loss gap; 28/250 rank differently under reverse KL and absolute gap. These are exploratory descriptive counts, not independent trials or significance tests. They assess a ranking criterion; a rank inversion alone is not a counterexample to every possible small-divergence risk bound.
The mean severity trend does not establish that the diagnostic ranks utility consistently across mechanisms. The next analysis should inspect specific within-seed inversions, distinguish signed from absolute utility targets, and repeat selected permutations before treating a pattern as robust. No universal pass/fail threshold or general reliability guarantee is claimed.

## What the implementation checks mean

These checks verify that the experiment ran as specified, not that its findings are correct in general or supportive of our hypothesis. All seeds are retained. Checks include: X1 and labels unchanged; X2 values and permutations preserved/reconstructed; unselected rows unchanged; selected sets nested; model state fixed; valid class probabilities; test data and controls identical to their saved sources; proper-score identities and signed-gap decompositions recomputed. All 60 condition rows were independently recalculated from saved probability arrays. Figures were visually inspected after execution.

## Files and next stage

- seed-*/: complete contexts, mappings, masks, test data, predicted probabilities and implementation-check metadata.
- per_seed_results.csv / summary.csv: all scores, signed/absolute gaps and ten-seed summaries.
- cross_mechanism_points.csv / exploratory_cross_mechanism_rank_pairs.csv: combined diagnostic/utility observations and descriptive ranking comparisons.
- x1_only_population_benchmark.csv / x1_only_population_probabilities.npz: numerical information-restriction benchmark.
- diagnostic_and_utility.png: severity trends and cross-mechanism comparisons.
- findings.json / verification.json / environment_snapshot.json: results, implementation verification and exact version record.
Next: Phase 4/5 diagnostic assessment using the completed two-mechanism data. Inspect concrete inversions and the role of reference error before expanding context sizes or deriving a reliability claim. The earlier suggested label-permutation design was refined to X2 permutation before new inference; it was not silently treated as a different completed experiment.

Permutation-randomness caveat: because assignments are redrawn within each selected subset at each level, severity trajectories mix the effect of selecting more rows with fresh finite-permutation variation. Do not attribute all nonmonotonicity to a diagnostic defect.

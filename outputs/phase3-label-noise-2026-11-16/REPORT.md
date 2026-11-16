# Phase 3 — independent synthetic contexts and label noise

## Completed

- [x] 3.1 Independent 200-row clean synthetic base sampled from the known two-feature DGP.
- [x] 3.2 Label-flip levels 0/0.05/0.10/0.20/0.30/0.50 executed.
- [x] 3.3 Context sizes, original-population test set, checkpoint and model seed held fixed within each comparison.
- [x] 3.4–3.5 All synthetic-context inference executed and complete probability arrays saved.
- [x] 3.6 Repeated ten data seeds (42–51); seed 42 was inspected before expansion.
- [ ] 3.7 A second corruption mechanism remains pending; Phase 3 as a whole is not yet complete.

The existing Phase 2 reference data and probabilities were reused for seed 42, after exact data checks. Reference inference was newly performed only for seeds 43–51. There were 69 new fits: six candidate contexts × ten seeds plus nine new references. No earlier reference inference was repeated unnecessarily.

## Design and meaning

X1,X2 are independent standard Gaussian features and Y|X follows Bernoulli(sigmoid(2X1+X2)). Each seed has independent 200-row reference and clean synthetic contexts plus 2,000 independent test rows from the original population. The synthetic base is a controlled oracle-DGP sample, not output from a learned generator.
All corruption levels share the synthetic base features and labels. A single independent uniform per row defines nested flips, with a label flipped when U<alpha. Nominal and actual flip fractions are both saved. This pairing separates changes due to corruption from a fresh synthetic-data draw at every level.
Research environment and exact checkpoint are frozen as recorded in environment_snapshot.json and metadata.json. Every newly fitted wrapper used the same neural state hash, model seed 42, two estimators and four CPU threads. Context-dependent preprocessing may change; pretrained neural weights do not.

## Results

Mean ± sample SD across ten independent data seeds. SD describes variation across seeds, not a confidence interval. Positive loss gaps mean deterioration. Expected scores integrate Y under original truth at the common sampled test inputs.

| Flip probability | Expected log loss | Gap vs real reference | Added gap vs clean synthetic | Reverse KL candidate→reference |
|---|---:|---:|---:|---:|
| 0.00 | 0.44430 ± 0.00968 | -0.00372 ± 0.01673 | 0.00000 ± 0.00000 | 0.02803 ± 0.01634 |
| 0.05 | 0.45120 ± 0.01256 | 0.00318 ± 0.01672 | 0.00690 ± 0.01361 | 0.03569 ± 0.02306 |
| 0.10 | 0.46824 ± 0.01626 | 0.02022 ± 0.01529 | 0.02394 ± 0.01777 | 0.05725 ± 0.03914 |
| 0.20 | 0.51527 ± 0.02726 | 0.06725 ± 0.03376 | 0.07097 ± 0.03099 | 0.13829 ± 0.08629 |
| 0.30 | 0.58656 ± 0.04137 | 0.13853 ± 0.04533 | 0.14226 ± 0.04741 | 0.25301 ± 0.13083 |
| 0.50 | 0.69400 ± 0.00847 | 0.24597 ± 0.02011 | 0.24969 ± 0.01604 | 0.42917 ± 0.13544 |

Real reference expected log loss: 0.44802 ± 0.01556. Oracle expected log loss: 0.43161 ± 0.00615. Constant-0.5 expected log loss: 0.69315 ± 0.00000.

| Flip probability | Observed accuracy | Observed log loss | Expected binary Brier | Brier gap vs reference |
|---|---:|---:|---:|---:|
| 0.00 | 0.79125 ± 0.01076 | 0.44275 ± 0.01303 | 0.14417 ± 0.00338 | -0.00125 ± 0.00581 |
| 0.05 | 0.78845 ± 0.01105 | 0.45091 ± 0.01667 | 0.14620 ± 0.00423 | 0.00078 ± 0.00551 |
| 0.10 | 0.78390 ± 0.01186 | 0.46861 ± 0.01842 | 0.15148 ± 0.00580 | 0.00605 ± 0.00470 |
| 0.20 | 0.77860 ± 0.01696 | 0.51569 ± 0.02835 | 0.16805 ± 0.01141 | 0.02262 ± 0.01351 |
| 0.30 | 0.73760 ± 0.04163 | 0.58674 ± 0.04202 | 0.19897 ± 0.01927 | 0.05354 ± 0.02054 |
| 0.50 | 0.48905 ± 0.05671 | 0.69445 ± 0.00924 | 0.25042 ± 0.00421 | 0.10500 ± 0.00810 |

## Sampling variation versus corruption

For every seed, the signed loss difference is decomposed exactly as:

    L(corrupted synthetic) - L(reference)
      = [L(clean synthetic) - L(reference)]
      + [L(corrupted synthetic) - L(clean synthetic)].

The first term measures the realised effect of replacing one clean sample by another, for the fixed TabPFN. The second term measures the added effect of label corruption on that same synthetic base. The absolute utility gap is also saved, but is not additive in this way.

Clean synthetic improved expected log loss relative to the real reference in **4/10** runs, despite nonzero prediction disagreement. Both clean contexts come from the same DGP, so this is finite-sample variation, not evidence of a superior generator.
Reverse KL was nondecreasing through all six corruption levels in **7/10** runs; expected log loss was nondecreasing in **6/10**. These counts use weak monotonicity and paired severity levels, not statistical tests.

Numbers of runs in which a corrupted context improved expected loss relative to its own clean synthetic baseline:

| Flip probability | Improvement count |
|---|---:|
| 0.05 | 4/10 |
| 0.10 | 1/10 |
| 0.20 | 0/10 |
| 0.30 | 0/10 |
| 0.50 | 0/10 |

## Exploratory example

The clean context with the most negative expected log-loss gap was seed 43: gap -0.04166, reverse KL 0.05099. This case was selected after inspecting results, so it is an illustration rather than a new independent confirmation.

## What the diagnostic does and does not say

The primary diagnostic is mean_X KL(q_Dprime(.|X)||q_D(.|X)). Both KL directions, JS and squared vector probability distance are saved. This compares candidate and reference forecasts, not their empirical row distributions.
Actual log-loss regret against truth is mean_X KL(p(.|X)||q(.|X)); the signed utility gap is the difference of candidate and reference truth regrets. All expectations over X use the original-population test inputs. Smaller candidate/reference KL does not automatically imply a smaller signed risk gap, and the reference itself can be wrong.
An apparent association across corruption severities is not a calibrated guarantee: severity can drive both quantities, points within each seed are paired, and the experiment uses only one corruption mechanism. No small/large discrepancy threshold, universal diagnostic ranking or statistical significance claim is made.
Symmetric corruption changes the population conditional to alpha+(1-2alpha)p(x). For alpha<0.5 it preserves the ideal decision boundary, explaining why classification accuracy may hide probability deterioration. Finite-context TabPFN predictions may additionally change their decisions. At alpha=0.5 the synthetic population has no feature–label signal, but the original test population still does.

## Verification and saved outputs

All 90 seed/condition rows were recomputed from saved arrays; both proper-score identities, both reference KL directions and signed-gap decompositions passed. Label masks were reconstructed, their nesting verified, and context/query/prediction shapes checked. Per-fit pretrained-state and class/probability checks passed. Seed-42 baseline arrays matched Phase 2 exactly.
Each seed directory contains complete context, labels, uniforms/masks, original test data, truth and predicted probabilities, plus metrics and verification metadata. Top-level per_seed_results.csv and summary.csv collect them. diagnostic_and_utility.png shows per-seed paths and paired relationships; seed42_probabilities.png shows candidate forecasts versus truth for the reused baseline seed. Original experiments were not overwritten.

## Next milestone

Inspect these label-noise results before adding one second mechanism. A focused option is to break feature–label dependence by permuting labels among synthetic rows, preserving feature values and label counts. Include the unmodified independent synthetic context as its paired control. This tests a different intervention while keeping dataset size and marginal label balance fixed.
Permutation is a discrete operation with finite-sample chance alignments; if partial permutation is used, report its exact construction and realised changes rather than treating its severity as identical to flip probability. Do not label this second mechanism completed until executed and inspected.

Phase 4 metrics and plots have been produced for this first mechanism to interpret Phase 3; the multi-mechanism comparison, context-size replication and theoretical reliability analysis remain pending.

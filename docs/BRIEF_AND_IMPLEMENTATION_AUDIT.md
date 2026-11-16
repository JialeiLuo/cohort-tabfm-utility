# Project brief, failure types and implementation audit

Checked on 16 November 2026 against all five pages of reference/cohort_project.pdf; pages 3-4 were also visually inspected. The source PDF was not changed. No new TabPFN inference ran.

## What the brief specifies versus what we chose

The overarching question concerns whether TabFMs can assess synthetic-data predictive quality and whether reverse KL is effective. Page 2 proposes repeated synthetic datasets Dprime, including when only one reference D is available. Page 3 explicitly invites other diagnostics and names label noise, missing modes, broken dependencies, distributional shifts and spurious correlations. Page 4 lists downstream utility and theoretical justification as possible investigations, says these are examples rather than prescribed subprojects, and asks students to identify and justify their own contribution.

The brief does not prescribe log loss/Brier as the only utility, coefficients 2 and 1, context sizes 200, test sizes 2,000, seed count ten, particular permutations or numerical acceptance/significance thresholds. Those are our current design choices. Log/Brier risks are reasonable declared probability-quality targets, but alternatives can be explored with a clear task and scope. Decision utility requires an action/cost model, not merely renaming a divergence.

Controlled known-DGP experiments are specifically recommended. The purpose is diagnostic interpretation, not maximising benchmark performance. A methodological contribution can therefore be useful without a real generator benchmark, provided claims remain about the controlled setting and are not presented as practical validation.

## Additional possible failures

The new pipeline catalogues missing coverage, rare outcomes/conditional modes, broken nonlinear interactions, covariate shift, spurious correlations, measurement/coarsening errors and duplication/support concentration. A truly irrelevant feature perturbation can be a negative control. These are candidate contrasts, not all necessary experiments. Pure input shift can preserve the true conditional; class imbalance or a changed marginal is not automatically a utility failure. Diagnose utility under the declared original task, not simply the presence of an intervention.

## Exact green-line computation

The intended population forecast is

    m1(x1) = integral sigma(2x1+z) phi(z) dz.

The executed helper x1_only_probability in outputs/phase3_feature_shuffle_analysis.py uses NumPy's Hermite quadrature nodes z_j and weights w_j, with the exp(-z squared) convention, to approximate it by

    m1_80(x1) = (1/sqrt(pi)) sum_{j=1}^{80} w_j sigma(2x1 + sqrt(2) z_j).

This is 80-node deterministic Gauss-Hermite quadrature, not a symbolic closed-form evaluation, not a Monte Carlo sample of X2 and not substituting X2=0.

The implementation also computes 40-node quadrature and checks the probability difference below 1e-8 on saved test inputs. During this audit, the maximum absolute 40/80 difference over all 20,000 saved test inputs was 2.220446049250313e-15. This is excellent internal numerical agreement at these inputs, not a rigorous uniform error bound or proof of an exact integral.

For each seed the original-truth conditional expected log loss of (1-m1_80,m1_80) is averaged over its 2,000 sampled test inputs. The single horizontal green line is then the ten-seed mean, about 0.49620. Thus there are two numerical stages: quadrature over X2, and finite Monte Carlo averaging over original test X. Averaging possible Y outcomes is analytic. This benchmark is not full-information truth, not the clean TabPFN forecast, and not the value sigma(2x1).

## Exact random permutation protocol

For each data seed s, the executed code creates

    rng = numpy.random.default_rng(numpy.random.SeedSequence([20261116, s, 37]))

and one random permutation of row indices 0,...,199. That order determines nested selected subsets of sizes 0,20,50,100,150,200. At each fraction beta the code calls rng.permutation(selected) to create a fresh uniform reassignment within that subset, writes it into an otherwise identity map, and sets candidate[:,1]=original[mapping,1]. X1 and labels are untouched. Candidate/test controls are loaded from saved arrays, not regenerated or refitted.

There is no single permutation shared by all levels/seeds. Calls proceed in the listed severity order, so the seed alone plus the documented algorithm and order determine a given map. The full actual mapping arrays are stored in each seed's data_and_predictions.npz. The default generator is PCG64 for the recorded NumPy 1.26.4 environment. Fixed points are allowed; selection does not imply a value changed. Selected subsets are nested while assignments are not.

One concrete example, data seed 42 and beta=0.25 (50 selected rows), uses the following saved assignments. Row numbers below are one-based for reading; saved array indices are zero-based.

| Receiving row | Source row for new X2 | Old X2 | New X2 | Label stays |
|---:|---:|---:|---:|---:|
| 102 | 148 | -0.74442 | -0.84876 | 0 |
| 91 | 51 | -1.22062 | 0.33964 | 1 |
| 92 | 115 | 0.15186 | -2.07668 | 1 |
| 105 | 4 | 0.67757 | -0.82623 | 0 |
| 64 | 71 | -1.57520 | -1.16122 | 0 |
| 19 | 33 | 1.34512 | -0.76695 | 1 |

The complete human-readable map for this seed/severity is exported as docs/audits/seed42-beta025-permutation.csv, including unselected identity rows. It is an audit of existing saved data, not a new permutation experiment.

## A needed refinement: which expectation are we estimating?

Our plotted divergence first averages over original test inputs X. The brief explicitly highlights an expectation over repeatedly sampled synthetic datasets Dprime, potentially with D fixed. These are different averaging dimensions. Our ten-seed pilot varies D, Dprime, test inputs and corruptions together; it explores overall variation but does not give a precise conditional-on-one-D synthetic-sampling distribution.

A focused next validation design should hold reference D and test inputs fixed, sample several independent Dprime and repeat selected perturbations. Outer reference replication is then a separate axis, added only if needed. This refinement is recorded as planned, not retroactively claimed as completed.

## Approval boundary

The refined RESEARCH_PIPELINE.md is the current plan and marks the review checkpoint. Additional diagnostics on saved forecasts, X1 reassignment, new failure types and new model runs await the user's approval. This audit only reads existing data/code/PDF and updates documentation/version history.

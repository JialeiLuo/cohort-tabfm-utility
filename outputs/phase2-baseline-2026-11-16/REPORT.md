# Phase 2 — known-truth reference baseline

Executed, verified and inspected on 16 November 2026. The purpose of this phase is to quantify reference-model error before introducing synthetic data.

## Completed

- [x] 2.1 Reused the two-feature DGP: X1,X2 iid N(0,1), Y|X ~ Bernoulli(sigmoid(2X1+X2)).
- [x] 2.2 Generated and saved a 200-row labelled reference context D.
- [x] 2.3 Generated and saved an independent original-population test set with 2,000 observations.
- [x] 2.4 Calculated and saved p(1|x)=sigmoid(2x1+x2) for every test input.
- [x] 2.5 Executed TabPFN using only D as labelled context; saved both columns of q_D.
- [x] 2.6 Calculated observed and conditionally expected log loss and scalar binary Brier scores, with oracle and constant-0.5 benchmarks.
- [x] 2.7 Calculated both KL directions between q_D and p on the common test inputs.
- [x] Inspected the saved scores and figure, verified data/probability shapes and unchanged model state, and recomputed metrics from the saved arrays before updating PROGRESS.md.

## Fixed experimental setup

Python 3.12.14, TabPFN package 6.4.1, explicit original V2 checkpoint, CPU, two ensemble estimators, four threads, model seed 42. This is the same neural checkpoint and parameter state used in Phase 1. No neural fine-tuning was performed.

Data seed 42 uses separate child random streams for reference data and test data. A third independent stream is reserved for the future synthetic context. This phase does not sample that synthetic context or introduce label noise. Context and test draws are fresh; this is not a nested continuation of the Phase 1 100-row context, so comparing scores across those phases does not isolate context-size effects.

The 2,000 original-population test inputs, labels, truth probabilities and q_D are saved for direct reuse in the seed-42 synthetic-context comparisons. Later phases should load these results instead of refitting the seed-42 reference unnecessarily. Other seeds should follow the same random-stream convention.

## Results

All losses below use natural logs or scalar binary Brier. Smaller loss is better.

| Predictor | Observed accuracy | Observed log loss | Expected log loss | Observed binary Brier | Expected binary Brier |
|---|---:|---:|---:|---:|---:|
| reference_tabpfn | 78.30% | 0.44193 | 0.44182 | 0.14468 | 0.14358 |
| oracle_truth | 79.65% | 0.42595 | 0.42774 | 0.13852 | 0.13842 |
| constant_0.5 | 49.35% | 0.69315 | 0.69315 | 0.25000 | 0.25000 |

Observed scores use the realised test label y_i. Expected scores integrate Y analytically using p_i at each test input. For class-1 forecast g_i=q_D(1|x_i):

    Expected log loss = mean_i[-p_i log g_i -(1-p_i)log(1-g_i)].
    Expected binary Brier = mean_i[(g_i-p_i)^2+p_i(1-p_i)].

This removes label-sampling noise from the expected score but still approximates the original-population expectation over X with 2,000 random test inputs. The oracle expected loss is positive because Y is stochastic even when p is known exactly. The oracle is an evaluation benchmark, not information given to TabPFN.

## Reference-to-truth discrepancy

- Mean_X KL(p(.|X) || q_D(.|X)) = **0.01408357**.
- Mean_X KL(q_D(.|X) || p(.|X)) = **0.01363436**.
- Expected binary Brier regret = **0.00516339**.
- Mean absolute class-1 probability error = **0.04350**, or approximately 4.35 percentage points.
- 95th percentile absolute probability error = 0.15150; maximum = 0.49377. These are descriptive, post-run summaries, not acceptance thresholds.

Every KL is calculated over the two possible labels at each input, then averaged over test inputs sampled from the original P_X. The first direction equals expected excess log loss: 0.44182 - 0.42774 = 0.01408. The opposite direction is a different quantity even though its value is similar in this particular run. The Brier regret is 0.14358 - 0.13842 = 0.00516.

## Interpretation

The clean reference is substantially more informative than a constant 50/50 forecast, but it is imperfect. The probability plot shows broad agreement with truth and also individual deviations. A low average error must not be interpreted as every input having a small error. No passing tolerance has been chosen, and one context draw cannot establish reference reliability across datasets.

This baseline matters because the later diagnostic compares q_Dprime with q_D rather than directly with p. At Dprime=D, diagnostic KL is exactly zero although q_D still has the positive truth error measured above. An independently sampled clean synthetic context may move predictions either closer to or farther from truth. Thus nonzero reference disagreement alone is not deterioration, and zero reference disagreement alone is not correctness.

This phase does not establish whether reverse KL tracks utility gaps. There is only one context predictor, so the proposed candidate/reference diagnostic has not yet been tested here.

## Verification

Checked reference/test shapes (200,2)/(2000,2), class order [0,1], prediction shape (2000,2), finite normalised probabilities and fixed neural state before/after prediction. The loaded neural-state hash also matches Phase 1. Both proper-score regret identities passed numerical checks. Saved-array metrics were recomputed and matched metrics.json; CSV row counts were verified. The probability figure was visually inspected. Test labels and true probabilities were never passed to fit() or predict_proba().

## Next: Phase 3, initial label-noise experiment

1. Generate an independent 200-row clean synthetic base Dprime from the same DGP, using the reserved synthetic-data stream.
2. Keep its feature rows fixed and apply nested independent label flips at alpha=0,0.05,0.10,0.20,0.30,0.50. A common uniform draw per row gives paired severity comparisons; each corruption level still has independent flips across rows.
3. Reuse this seed's saved reference predictions and original-population test data. Keep the checkpoint, estimator count and model seed fixed.
4. Distinguish sampling variation (clean synthetic versus reference) from the added corruption effect (corrupted versus clean synthetic).
5. Expand to ten seeds and inspect outputs before adding a second corruption mechanism. Evaluate signed utility gaps as well as diagnostic disagreement as required in Phase 4.

## Files

- ../phase2_baseline.py: executed code, importing Phase 1's numerical/model helpers; it also exposes reusable DGP/random-stream functions.
- reference_context.csv: 200 labelled context rows and their true probabilities.
- test_predictions.csv: 2,000 test rows, realised labels, true probabilities and both q_D columns.
- data_and_predictions.npz: complete reusable arrays.
- metrics.csv / metrics.json: TabPFN, oracle and constant benchmark scores.
- metadata.json / verification.json: exact design, versions, checkpoint/state hashes and checks.
- baseline_probabilities.png: inspected prediction-versus-truth figure.
- run.log: execution record.

No previous experiment was overwritten. No new installation, model access, download or hosted inference was needed. Only this baseline phase was executed.

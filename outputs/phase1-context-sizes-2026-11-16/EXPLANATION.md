# Phase 1 — two-feature TabPFN context-size experiment

Completed and inspected on 16 November 2026. This follows the newly supplied pipeline. No Phase 2 baseline or later corruption study was run in this milestone.

## Completed

The existing installation and earlier outputs were inspected rather than reinstalled or rerun. The missing two-feature binary example and context-size comparison were executed using the original research environment: Python 3.12.14, TabPFN package 6.4.1, PyTorch 2.2.2, and the explicit V2 checkpoint `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`. CPU, two ensemble estimators, four threads and ensemble seed 42 were fixed. The separate Iris environment uses package 2.0.9; its scores are not pooled here.

The DGP is X1,X2 iid N(0,1), with Y|X ~ Bernoulli(sigmoid(2X1+X2)). We sampled one 100-row labelled context and used nested prefixes of 20, 50 and 100 rows. The same independent 512 test rows and labels were used for every size. Context seed: 42; test seed: 20261116. Additional fixed queries and a slice through x2=0 are used only for explanation and are excluded from reported scores.

## What context and query data mean

`X_context` contains two feature values per context row; `y_context` contains its observed binary label. `fit(X_context, y_context)` prepares the model to use these labelled examples. `X_test` contains the feature values of the observations we want predictions for. The test labels are used only afterwards for scoring; neither test labels nor the DGP formula/true probabilities are passed to TabPFN.

For each test row, `predict_proba(X_test)` returns two probabilities. We checked that `model.classes_ == [0, 1]`, so the columns are `[P(Y=0|x,D), P(Y=1|x,D)]`. A row `[0.2, 0.8]` means 80% forecast probability for class 1, not a guarantee that its realised label is 1. Changing D changes the prediction even for the same x.

The probabilities need not equal the known DGP probabilities. TabPFN does not know that this particular dataset follows sigmoid(2X1+X2); it infers from a finite context using its pretrained inductive biases. Knowing the DGP lets us assess that approximation error before introducing corruption.

## Results

Expected scores integrate over Y using the true probability at each of the 512 fixed test inputs. They reduce sampled-label noise but still use a finite Monte Carlo sample of X. Brier uses the scalar binary convention, (q(Y=1|x)-y)^2. Natural logarithms are used.

| Context rows | Observed accuracy | Observed log loss | Expected log loss | Expected binary Brier | Mean KL(truth || model) |
|---|---:|---:|---:|---:|---:|
| 20 | 70.12% | 0.63547 | 0.64163 | 0.21773 | 0.20162 |
| 50 | 75.98% | 0.48934 | 0.48459 | 0.15855 | 0.04458 |
| 100 | 80.08% | 0.44641 | 0.44904 | 0.14558 | 0.00903 |

The same-input oracle expected log loss is 0.44001 and oracle expected binary Brier is 0.14278. Nonzero oracle loss reflects the inherent randomness of Y, not a prediction defect. The gaps above the oracle quantify forecast error: expected excess log loss equals mean_X KL(P(.|X)||q(.|X,D)), and binary Brier regret equals mean_X(q(1|X,D)-p(1|X))^2.

Larger contexts improved both observed and expected scores in this single nested draw. With 20 rows, forecasts often differ substantially from truth; at 100 rows they cluster much closer to truth. This does not establish a general monotonic learning curve, a statistical significance claim, or improvement at every individual query. The scatterplot is agreement against known truth, not an empirical calibration/reliability diagram.

## Inspect actual probabilities

All entries below are probabilities of class 1. The class-0 probability is one minus the displayed value, up to numerical precision.

| x1 | x2 | True probability | TabPFN, n=20 | TabPFN, n=50 | TabPFN, n=100 |
|---:|---:|---:|---:|---:|---:|
| -1 | 0 | 0.1192 | 0.5182 | 0.2183 | 0.1234 |
| 0 | -1 | 0.2689 | 0.0601 | 0.0946 | 0.3093 |
| 0 | 0 | 0.5000 | 0.5949 | 0.5280 | 0.4964 |
| 0 | 1 | 0.7311 | 0.9242 | 0.6135 | 0.6734 |
| 1 | 0 | 0.8808 | 0.8212 | 0.9183 | 0.9272 |

At (-1,0), the truth is sigmoid(-2)=0.1192. The 20-row model gives 0.5182, even putting the most likely class on the opposite side of 0.5; the 100-row model gives 0.1234. At (0,0), the true probability is 0.5: this point is intrinsically uncertain, so a forecast near 0.5 is appropriate. At (1,0), the 50-row forecast happens to be closer to truth than the 100-row forecast. Average improvement does not imply pointwise improvement.

## Why fit() is different here

A conventional logistic regression typically adjusts task-specific coefficients to minimise a training objective on the supplied dataset. In the standard TabPFN inference mode used here, the pretrained neural weights are loaded, and fit() prepares the labelled context, label encoding and data-dependent preprocessing/ensemble state. predict_proba() uses that context during the neural forward pass. We did not run neural-network training or fine-tuning on this task.

Conceptually q_D(y|x)=f_theta(y|x,D), with pretrained theta fixed. The model is allowed to depend on D through context and preprocessing. Fixed theta therefore does not mean fixed predictions as D changes. Context-size effects here include changes in context-dependent preprocessing, not only adding rows to an otherwise unchanged numeric representation.

The installed 6.4.1 classifier documents fit modes as preprocessing/caching strategies for in-context inference. We also hashed every loaded neural state tensor after fit() and after prediction: hashes matched across all three context sizes and remained unchanged after prediction. This verifies that the forecasts differed while the loaded neural state stayed fixed; data-dependent preprocessing was intentionally allowed to change.

## Progress check

- [x] Existing environment and prior outputs inspected.
- [x] Official basic usage documentation reviewed, and installed-version fit() behaviour inspected.
- [x] Two-feature binary DGP executed; probabilities inspected against known truth.
- [x] Context sizes 20/50/100 compared on common independent test inputs.
- [x] Output shapes, class ordering, probability normalisation, fixed query inputs and frozen model state verified.
- [x] Score/KL identity checked numerically; table and plot inspected.
- [x] Explanation and project PROGRESS.md saved.
- [ ] User's independent-understanding completion check is not yet verified; executing code cannot establish it.

For that completion check, try explaining: which arrays contain labels used for context, which arrays are used only for scoring, what the two predict_proba columns mean, and why q_D can change despite fixed theta. The first 20-row run also illustrates why reference-model error must be measured before interpreting reference agreement as data quality.

## Next

The next execution milestone is Phase 2: reuse this DGP implementation and the same environment/checkpoint, with a 200-row reference context and an independent 2,000-row original-population test set. Save p, q_D, baseline scores and both truth-KL directions before introducing a synthetic candidate. The earlier one-dimensional studies remain useful exploratory evidence but do not satisfy this exact two-feature design.

Phase 3 then requires an independent 200-row synthetic base dataset and flips applied to that synthetic dataset at the specified levels. This differs from the earlier exploratory study, which applied flips to the reference rows. Do not silently pool those designs.

## Reproduce and files

The executed script is ../phase1_context_sizes.py. The existing environment is ../../work/tabpfn-py312. The script refuses to overwrite an existing result directory; choose a new output name for a deliberate rerun. No installation, model download or account access was required.

- metrics.csv: scores for 20/50/100 context rows.
- example_probabilities.csv: five explained query points for every size.
- data_and_predictions.npz: context, test set, known truth, probabilities and query slice.
- metadata.json: seeds, versions, exact checkpoint hash and verification results.
- context_size_probabilities.png: inspected plot.
- run.log: execution output.

References: [official TabPFN basic usage](https://github.com/PriorLabs/TabPFN#basic-usage). The current README describes newer defaults; this experiment explicitly uses V2. The installed-version behaviour was verified from work/tabpfn-py312/lib/python3.12/site-packages/tabpfn/classifier.py, particularly fit_mode documentation and fit().

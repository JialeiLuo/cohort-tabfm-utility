# Understanding the experiment before presenting it

This guide describes the two-feature experiment actually executed through Phase 3. It separates the scientific question, invented data, model inputs, interventions, scores and observations. The earlier one-feature pilot and Iris installation check are separate experiments, not extra replications of this design.

## 1. The scientific question

We want to know whether disagreement between a fixed TabFM's forecasts from real/reference context and synthetic context provides useful evidence about changes in predictive performance.

There are two distinct questions: how much did the forecasts change, and did their quality change? Reverse KL answers a particular version of the first question. Proper losses on the original population answer the second. The experiment compares them; it does not assume they are interchangeable.

This is a controlled simulator study. We have not trained a synthetic-data generator or established a result for real-world data. Both the clean reference and clean synthetic samples come from the same known simulator. “Real” here means the original, uncorrupted distribution, not observations collected from actual people or organisations.

## 2. What X1, X2 and Y represent

X1 and X2 are two invented numerical features. They have no assigned real-world meanings: they are not age, income or medical measurements. We deliberately use abstract variables so that we control the experiment and know the truth.

For each row we independently draw X1 and X2 from standard normal distributions. They are usually near zero, can be positive or negative, and each has population mean zero and variance one. They are independent of each other in the original population. Each pair of values is a new observation.

We calculate z=2X1+X2 and p=σ(z)=1/(1+exp(-z)). Then we draw the actual label Y from Bernoulli(p): Y is 1 with probability p and 0 otherwise.

| x1 | x2 | z | True probability of Y=1 |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.5000 |
| 1 | 0 | 2 | 0.8808 |
| 0 | 1 | 1 | 0.7311 |
| -1 | 0 | -2 | 0.1192 |
| 1 | -2 | 0 | 0.5000 |

The probability is not the realised label. A row with probability 0.8808 can still have label 0. This is intended randomness, not necessarily a corruption. Even a predictor that knows p exactly will make classification errors.

The coefficient on X1 is larger: increasing X1 by one adds 2 to the true log-odds, while increasing X2 by one adds 1. This is the precise meaning of the different coefficients; it does not mean X1 has exactly twice the importance under every loss.

Although X1 and X2 are independent, each is predictively related to Y. Independence between features does not mean either feature is independent of the outcome.

## 3. The three datasets within each seed

| Dataset | Size | Role |
|---|---:|---|
| Reference context D | 200 labelled rows | Original-distribution examples supplied to TabPFN |
| Clean synthetic base Dprime | 200 independently generated labelled rows | A second clean sample, then the base for controlled corruptions |
| Test set T | 2,000 independent original-distribution rows | Common evaluation observations for every context in this seed |

D and clean Dprime are independent samples from the same DGP and have equal size. They will differ simply because of sampling. The zero-corruption synthetic case is necessary: it shows how much the forecasts and losses change when replacing one finite clean sample with another.

The test set stays uncorrupted. We evaluate whether training-context information remains useful for the original prediction task, not whether the model can predict artificially corrupted outcomes.

We also know p_i=σ(2x1_i+x2_i) at every test input. Those true probabilities are used only for evaluation. Test labels and p_i are not supplied to TabPFN's fit() or predict_proba().

## 4. What TabPFN does

For one context, fit(X_context,y_context) prepares labelled examples and data-dependent preprocessing. predict_proba(X_test) produces a probability vector for every new test input. The columns are [P(Y=0),P(Y=1)]; we verified the class ordering.

For example, [0.25,0.75] predicts a 75% probability of class 1. A hard class prediction would choose class 1, but the probabilities contain more information than that decision alone.

In our standard inference setup, TabPFN's pretrained neural weights remain fixed. We do not train or fine-tune the neural network on each context. Changing context and preprocessing can change predictions with identical neural parameters. In notation, q_D(y|x)=f_theta(y|x,D), with theta fixed and D variable.

We use the same V2 checkpoint, TabPFN package 6.4.1, two ensemble estimators, model seed 42 and CPU settings throughout the formal comparison. Two estimators means two internal ensemble members, not two different datasets or two repetitions of the whole experiment.

TabPFN is not told the formula σ(2X1+X2). It must infer a predictive relationship from finite labelled examples using its pretrained inductive biases. It can therefore approximate the true rule imperfectly, even with a clean context.

## 5. The three probability objects

| Symbol | Meaning |
|---|---|
| p(.|x) | True conditional distribution from our DGP; for binary labels, [1-p(1|x),p(1|x)] |
| q_D(.|x) | TabPFN forecast using the 200-row reference context |
| q_Dprime(.|x) | Same TabPFN forecast using a clean or corrupted synthetic context |

The reference forecast q_D is not ground truth. It is a finite-context model forecast. Candidate/reference agreement is therefore different from agreement with p.

The original two-feature Phase 2 baseline quantified this before any corruption: at its seed-42 test inputs, expected log loss was 0.44182 for q_D and 0.42774 for p. Their difference, 0.01408, is the mean truth-to-reference KL on those inputs. Later ten-seed averages use ten different reference/test draws, so their averages are different numbers.

## 6. First mechanism: random label flipping

Starting with clean Dprime, keep all features unchanged and flip each label independently with probability alpha: 0 becomes 1 and 1 becomes 0. We used alpha=0,0.05,0.10,0.20,0.30,0.50.

For paired comparisons, each row has one uniform random number U. Its label is flipped when U<alpha. The flip sets are nested across severity. Actual numbers flipped fluctuate around 200 alpha, so nominal and realised fractions are both saved.

The corrupted population probability is p_alpha(x)=alpha+(1-2alpha)p(x). For example, if the original probability is 0.9 and alpha=0.3, the corrupted probability is 0.66. Predictive probabilities move toward 0.5. At alpha=0.5, corrupted labels are independent of both features in the population.

For alpha<0.5, the ideal population decision boundary stays on the same side of 0.5. Consequently accuracy can conceal probability deterioration. A finite TabPFN can additionally change its estimated boundary.

We expect substantial corruption to worsen original-task probability forecasts on average, not every individual finite-context result to worsen at every small step. More corruption can occasionally move an imperfect forecast closer to truth.

## 7. Second mechanism: reassign X2 values

For beta=0,0.10,0.25,0.50,0.75,1, select round(200 beta) synthetic rows and randomly permute X2 among those selected rows. X1 and Y remain unchanged on every row.

Every X2 value is still present, just on a potentially different row. Thus the exact univariate X1 distribution, exact univariate X2 distribution and label counts remain unchanged. The pairing of X2 with the row's label changes. Finite-sample X1–X2 relationships may also change; we do not claim that the entire joint distribution is preserved.

This can matter even though X1 and X2 were independent: the predictive dependence we damage is between X2 and Y, not a necessary X1–X2 dependence.

Selection sets are nested, but permutations are redrawn within them at each level. A selected row can be a fixed point and receive its own X2 again. Beta therefore measures fraction selected, not fraction whose values definitely change. Fresh assignments introduce permutation randomness into each severity path.

Full X2 shuffling retains the X1–Y information. Unlike 50% label noise, it should not be expected to make the context wholly uninformative. In the ideal population limit its conditional becomes m(x1)=E_Z[σ(2x1+Z)], where Z is an independent standard normal variable. This averages out the missing X2 information while retaining X1.

We computed this X1-only population forecast numerically as a benchmark. It is not the full-information oracle p(x1,x2), is not fitted from the 200-row context, and is not a universal lower bound on every finite model using both test features. At partial shuffling, genuine X2 information still remains.

## 8. What a seed and the repetitions mean

We used ten preselected data seeds, 42–51. A seed makes pseudorandom draws reproducible. Each seed gives a new reference context, synthetic base, original test set and random corruptions. Within a seed, all conditions share the same controls and test set.

The model's ensemble seed stays 42. Thus data/corruption randomness changes while the pretrained probe and ensemble setting stay fixed. These are not ten separately trained neural networks. All results are retained, not selected for favourable outcomes.

The thin curves in severity plots represent these ten seeds. The thick black curve is their mean. The thin curves are not confidence bands, and a mean trend need not hold in each seed.

## 9. Predictive quality: log loss, Brier and accuracy

Let g_i=q(1|x_i). Observed log loss is mean_i[-y_i log g_i-(1-y_i)log(1-g_i)]. Lower is better. A confident wrong prediction receives a particularly large penalty. Natural logs give units called nats.

Because we know p_i, we also calculate conditional expected log loss:

    Lhat(q)=mean_i[-p_i log g_i-(1-p_i)log(1-g_i)].

This integrates over possible outcomes Y at each fixed test input. It removes realised-label noise, but still averages over only 2,000 random test inputs and retains context and model approximation variation. It is not the exact population integral over X.

At the same test inputs, Lhat(q)-Lhat(p)=mean_i KL(p(.|x_i)||q(.|x_i)). The truth-to-predictor direction is essential. The full-information oracle has nonzero expected loss because Y is stochastic.

A constant 50/50 forecast has log loss log(2)=0.69315. This is a useful uninformative benchmark, not a universal “good model” cutoff.

Scalar binary Brier loss is (g_i-y_i)^2. Its conditional expectation is (g_i-p_i)^2+p_i(1-p_i); its regret relative to truth is (g_i-p_i)^2. Lower is better. We use the scalar binary convention, not the two-class sum, which would be twice as large.

Accuracy is the fraction of hard class decisions that match realised test labels. Higher is better. Forecasts 0.51 and 0.99 make the same class-1 decision but express very different probabilities, so accuracy alone cannot assess probability quality.

## 10. Utility gaps and the reverse-KL diagnostic

For expected log loss, our signed utility gap is Delta=Lhat(q_Dprime)-Lhat(q_D). Positive means deterioration, zero means equal loss, and negative means improvement. The absolute gap |Delta| measures magnitude of utility change without its direction. Equal loss does not imply identical forecasts.

Writing g_i=q_Dprime(1|x_i) and f_i=q_D(1|x_i), the primary diagnostic is

    Khat=mean_i[g_i log(g_i/f_i)+(1-g_i)log((1-g_i)/(1-f_i))].

This is KL(candidate || reference), summed over the two labels at each input and averaged over original-population test inputs. It is nonnegative; larger means more disagreement under this divergence. Within the label sum, candidate probabilities supply the weighting. It does not use the realised test labels or the DGP truth. Small numerical probabilities are clipped at 1e-12 and renormalised for stable calculations.

Unlike a loss gap, Khat has no positive/negative direction of improvement. It can be positive even when the candidate improves utility. At candidate=reference it is zero, even if both forecasts are wrong about truth.

The core research question is the empirical/theoretical relationship between Khat and Delta or |Delta|. An increasing average trend is useful descriptive evidence, but is not a universal threshold, a guarantee or proof of perfect ranking.

In a real application, p is unavailable and reference disagreement might be attractive as a proxy. Here we deliberately know p so that we can evaluate that proxy. Real labelled test data can still be used to validate utility without knowing p exactly.

## 11. Read the latest four-panel figure

See ../outputs/phase3-feature-shuffle-2026-11-16/diagnostic_and_utility.png. Read the axis labels before interpreting a curve.

### Top left: expected log loss versus X2-shuffle selection fraction

Horizontal is beta, not a feature value or label-flip rate. Vertical is original-distribution expected log loss: lower is better. Each thin blue curve is one seed; the thick black curve averages ten seeds. Mean loss rises from 0.4443 at beta=0 to 0.5120 at beta=1.

The green dashed line, 0.4962 on average, is the X1-only population benchmark. It is not the full-truth oracle and is not a target every partial-shuffle model should sit above. At beta=0 the model can exploit both features. At full shuffling, comparison with this line helps interpret the remaining X1 information and finite-probe error.

### Top right: reverse KL versus X2-shuffle selection fraction

Horizontal is again beta. Vertical is mean_X KL(candidate || reference), not predictive loss. Mean KL changes from 0.0280 to 0.0828. It starts above zero because beta=0 uses an independent clean synthetic sample, not the reference context itself.

The wiggles do not establish a diagnostic defect by themselves. Assignments are redrawn at different severities; the finite TabPFN responds to different random contexts. In fact mean KL drops slightly from beta=0.10 to 0.25 while mean loss rises, illustrating why the two targets should be distinguished rather than assumed equivalent.

### Bottom left: reverse KL versus signed utility gap

This is the central diagnostic assessment plot. Each point represents one seed and one candidate context. Gray circles are shared clean contexts, orange circles label-flip candidates and blue triangles X2-shuffle candidates. Shared clean controls appear only once.

Moving right means more reference disagreement. Moving up means greater expected loss relative to the reference. The dashed horizontal line is zero loss gap: above it the candidate is worse, below it the candidate is better. A point below zero with positive KL means a candidate disagrees with the reference while improving expected prediction quality.

There is a broad increasing relationship, but no exact one-to-one mapping. Different contexts can have similar KL and different utility gaps. Points from different seeds have different reference/test datasets, and points within a seed are dependent. The current plot is descriptive, not a regression or significance test. A visually small KL has no predetermined practical acceptance threshold.

### Bottom right: accuracy versus X2-shuffle selection fraction

Horizontal is beta. Vertical is accuracy against realised original test labels: higher is better. Mean accuracy falls from 79.1% to 74.6%. Full shuffling does not approach 50% because X1 remains useful. Thin curves show seed variation, not confidence bounds.

## 12. Read the previous label-noise four-panel figure

See ../outputs/phase3-label-noise-2026-11-16/diagnostic_and_utility.png. Its top-left panel is reverse KL versus alpha, not loss. Top-right is signed loss gap versus reference; bottom-left is the extra loss gap versus the clean synthetic baseline; bottom-right is diagnostic versus signed gap. Its horizontal alpha axis is label-flip probability, not X2-shuffle beta.

The distinction between the two loss-gap panels is an exact decomposition:

    corrupted synthetic loss - reference loss
      = clean synthetic loss - reference loss
      + corrupted synthetic loss - clean synthetic loss.

The first term measures the realised clean-sample replacement effect; the second measures added corruption on that same synthetic base. Absolute gaps do not generally decompose this way.

## 13. What the current results support

| Candidate context | Mean expected log loss | Mean signed gap vs reference | Mean reverse KL | Mean observed accuracy |
|---|---:|---:|---:|---:|
| Independent clean | 0.4443 | -0.0037 | 0.0280 | 79.1% |
| Full X2 reassignment | 0.5120 | +0.0640 | 0.0828 | 74.6% |
| 50% label noise | 0.6940 | +0.2460 | 0.4292 | 48.9% |

These are means over ten data seeds. Mean reference expected log loss is 0.4480 and mean full-information oracle loss is 0.4316. Do not confuse these with seed-42 baseline values or the X1-only benchmark.

We observed average deterioration under substantial corruption, different effects for the two interventions, and changes in utility even though X2 shuffling preserves individual column values. Clean synthetic context improved expected log loss in 4/10 seeds despite positive disagreement. Its slightly negative mean gap does not imply a superior synthetic generator: both clean samples come from the same distribution with the same size.

We also found exploratory rank inversions in a fixed within-seed grid: 21/250 pair comparisons disagreed between reverse KL and signed loss-gap rankings; 28/250 disagreed for absolute gaps. Pairs share seeds and controls and are not 250 independent replications. These counts alone do not prove every small-KL risk bound false.

## 14. Expected behaviour versus established facts

Before examining outcomes, the reasonable expectations are: identical context should give zero reference disagreement; independent clean context can differ through sampling; sufficiently strong label noise should reduce useful signal on average; full X2 reassignment should retain X1 signal; and probability scores can change without equally large changes in accuracy.

Those expectations are not promises of monotone finite-seed curves. We have one DGP, one context size, one fixed probe and one random intervention draw at each severity per seed. The X2 reassignment construction adds fresh permutation randomness across levels. More repeated intervention draws and context sizes would be needed for stronger empirical generalisation.

Nothing here establishes intrinsic synthetic-data quality for all downstream models, privacy, fairness, diversity, joint fidelity, real-world performance or a learned-generator ranking. The current utility target is specifically the fixed TabPFN's prediction risk on the original population after conditioning on a candidate dataset.

## 15. A defensible presentation introduction

“I am conducting a controlled study of whether disagreement between TabPFN predictions from reference and synthetic contexts tracks changes in downstream predictive utility. I start with two independent Gaussian features and a known logistic binary outcome, so I can evaluate probability forecasts against the original truth.

“For each of ten data seeds I use a 200-row reference context, an independent 200-row synthetic base and a common 2,000-row original-distribution test set. The pretrained TabPFN stays fixed. I introduce label flipping and, separately, reassign the second feature while preserving feature marginals and label counts.

“I compare candidate-to-reference KL with signed and absolute changes in proper predictive losses. Initial results show increasing average disagreement and loss under stronger corruption, but clean samples can disagree while improving loss, and rankings are not perfect across the finite set of interventions. The next step is to investigate and replicate specific discrepancies before proposing conditions under which the diagnostic is reliable.”

If asked why this is not a real generator benchmark: explain that it is deliberately a controlled first stage that isolates known errors before adding generator-estimation errors. If asked whether reverse KL works: say it tracks gross corruption on average in this setup, while its reliability as a utility proxy remains the question under investigation.

If asked what implementation checks establish: explain that they verify the intended transformations, reused inputs, fixed weights, valid probabilities and correct score calculations. They do not select favourable seeds or establish the scientific hypothesis. See IMPLEMENTATION_CHECKS.md.

The immediate priority is understanding this design and these plots. No additional inference is required to explain the completed results.

## Follow-up methodological questions

See [DESIGN_AND_DIAGNOSTIC_QUESTIONS.md](DESIGN_AND_DIAGNOSTIC_QUESTIONS.md) for why 2X1+X2 was chosen, the planned X1 control, notation/scoring/utility distinctions, significance versus practical thresholds, exact marginalisation behind the green line, and the revised comparative-diagnostics plan. No follow-up experiment is implied by writing that plan.

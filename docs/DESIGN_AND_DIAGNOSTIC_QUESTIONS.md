# Design questions, utility, thresholds and diagnostic comparison

This clarification follows the user's methodological questions on 16 November 2026. No new TabPFN inference was run. The research emphasis is comparative diagnostic validity, with TabPFN as a fixed probe, rather than a benchmark of raw TabPFN accuracy.

## 1. Why 2X1+X2

The coefficients are a transparent starting choice, not a discovered optimum or a scientific constant. With independent standard Gaussian features, 2X1+X2 gives a simple known conditional, a stronger and a weaker feature on the same scale, stochastic labels and a controllable linear decision boundary. The sigmoid maps the logit to a valid probability.

X1 has twice the coefficient on the log-odds scale. This does not mean twice the predictive importance under every loss. More generally a spherical Gaussian linear-logit problem can be rotated into an informative scalar combination; the present axis distinction is deliberately constructed and not a model of rich real-world tabular structure.

It is relevant to reassign X1 as a paired control. Full X2 reassignment retains the stronger X1 signal; full X1 reassignment retains the weaker X2 signal. A larger original-task risk increase is expected from losing the stronger feature in the ideal population, not guaranteed for every finite TabPFN/context. Use the same saved contexts/tests, selected rows and permutation maps for both columns to compare mechanisms with common randomness. Coefficient-swapped and symmetric DGPs are later sensitivity controls, not experiments completed today.

## 2. Meaning and applications of the perturbations

These are mechanistic stress tests, not a claim that whole columns are commonly accidentally swapped in patient records. Label corruption can abstract imperfect outcome coding or annotation. X2 permutation isolates a loss of feature–label dependence while keeping all one-column empirical distributions intact. It can illustrate the kind of failure a synthetic generator might make when it preserves histograms but fails to preserve useful joint relationships; it does not model the frequency or exact form of real generator errors.

The intended application question is whether synthetic data retain information useful for a specified downstream prediction task, and whether forecast discrepancies from a fixed probe can diagnose that loss. Controlled tests help distinguish what diagnostics react to. A later real or realistic generator experiment is needed before claiming practical validation. Neither preserving marginals nor high TabPFN accuracy alone establishes synthetic-data quality across all tasks, privacy or fairness.

## 3. Probability notation and the role of a scoring rule

At a fixed x write p=P(Y=1|x), f=q_D(Y=1|x), g=q_Dprime(Y=1|x). Binary forecasts are the vectors F=(1-f,f) and G=(1-g,g). A single number g fully specifies G; choosing class 1 as the coordinate is a convention, not privileging class 1 in scoring.

Writing q(x) is fine if it has been defined as the predicted probability or vector at x. If it denotes a density of X, it is a different object: that describes input frequency, not the outcome conditional. q(1|x) explicitly states the event being predicted.

We do not use g by itself as a performance score. Minimising -g without any outcome simply favours predicting class 1 everywhere. Even scoring by negative probability assigned to the realised outcome is not strictly proper. With true p=0.7, expected assigned probability is 0.58 for forecast g=0.7 but 0.7 for g=1; that criterion rewards unjustified certainty. Log loss and Brier loss instead have expected loss minimised at g=p.

L_log(g,y)=-y log(g)-(1-y)log(1-g); L_B(g,y)=(g-y)^2. The general scoring-rule framework and the distinction between proper and improper criteria are described by Gneiting and Raftery (2007): https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf .

## 4. Predictive quality and utility

Predictive quality is an umbrella term. In the current experiment, utility is operationalised as original-population predictive performance under a declared loss, R_l(q)=E_(X,Y)~P[l(q(.|X),Y)]. It is not an additional mysterious measurement. A signed loss gap is Delta_l=R_l(G)-R_l(F), positive for deterioration. If utility is defined positively as U=-R, the utility difference is -Delta_l. Use “loss gap” for the plotted positive-is-worse quantity.

A decision application can instead define utility using an action chosen from q and the cost/reward of the realised outcome. That is a distinct target; good performance under one proper score does not automatically establish good decisions for every cost structure. This project currently uses log/Brier risks, not monetary or clinical decision utility.

## 5. The green X1-only benchmark

The original conditional is p(x1,x2)=sigma(2x1+x2). The probability available if only X1 is informative is

    m1(x1)=P(Y=1|X1=x1)=integral sigma(2x1+z) phi(z) dz.

It uses the original rule, averaging over the independent random X2. It is neither sigma(2x1) nor the full conditional at the observed x2. At full population X2 reassignment the replacement feature is independent of the original outcome conditional on X1, so m1 is the relevant population interpretation of the retained signal.

The plotted line is the mean original-test expected log loss when forecasting (1-m1,m1), calculated by numerical quadrature. It averages 0.49620 over our ten test sets. It is a forecast with restricted information, not the full-truth oracle (mean loss 0.43161), not TabPFN's clean finite-context forecast (mean 0.44430), and not a hard lower bound for every finite TabPFN using both test features and a pretrained prior. At zero shuffle, the clean context and test features still contain X2 information, so equality with this line is not expected.

An analogous X2-only benchmark after shuffling X1 is m2(x2)=integral sigma(2z+x2) phi(z) dz. It is planned, not yet executed.

## 6. Exact X2 reassignment

For selected subset S of size round(200 beta), draw a uniform permutation pi of S. Replace row i by (x_i1,x_pi(i),2,y_i) for i in S; leave other rows unchanged. X1 and y never move. The exact multiset of X2 is preserved. A permutation may have fixed points. Report both selected and actually changed fractions. Selected sets are nested, but assignments are redrawn within each set, so severity paths mix intervention strength with finite-permutation randomness. The test set is never reassigned.

## 7. Why the zero-shuffle baseline is independently sampled

An identity control Dprime=D is useful for confirming zero disagreement. It does not measure variation from generating a new dataset. The clean independent synthetic base is needed to quantify that sampling effect and avoid comparing a corrupted independent sample only with an unrealistically identical reference.

We need three controls: oracle truth for absolute forecast error; identity reference for zero disagreement; independent clean context for sampling variation. The corruption increment is measured against the same clean synthetic base. “Clean synthetic improved expected loss” means that the forecast based on that independent sample had smaller original-truth expected loss than the reference-context forecast, at the same test inputs. This happened in 4/10 data seeds; it is not a claim about a superior generator.

## 8. Log loss, KL and the bottom-left plot

For F=q_D, G=q_Dprime and true conditional P, expected log-loss gap is

    Delta_log = E_X sum_y p(y|X) log[F_X(y)/G_X(y)]
              = E_X KL(P_X || G_X) - E_X KL(P_X || F_X).

The outer expectation is over original-population test features; the label sum is weighted by the true conditional p(.|X), not by the candidate or reference forecast.

The plotted horizontal diagnostic is E_X KL(G_X||F_X). Those are different formulas. If F equals truth, Delta_log=E_X KL(F_X||G_X), the reference-to-candidate direction, not candidate-to-reference reverse KL.

Illustration at one input: truth p=0.8, reference f=0.6, candidate g=0.8. Candidate/reference reverse KL is +0.09152 but expected log-loss gap is -0.09152 and binary Brier gap is -0.04. The candidate disagrees precisely by correcting reference error. These numbers are an explanatory construction, not a newly run TabPFN result.

The bottom-left plot's zero horizontal line means equal loss, not zero disagreement. Points below it have better expected loss than their own reference. An increasing cloud suggests an association for this design; it is not a calibrated threshold or evidence of universal ranking, and points share seeds/controls. Separate signed deterioration from absolute utility change before judging a diagnostic.

For binary Brier risk, Delta_B=E[(g-p)^2-(f-p)^2]=E[(g-f)^2]+2E[(g-f)(f-p)]. The second term explains why a positive reference discrepancy can accompany an improvement and shows where reference error enters. It is zero if f=p, but not generally.

## 9. Magnitude, statistical uncertainty and practical relevance

There is no universal “Delta above xxx is significant” or “KL below xxx is acceptable.” Specify the target, units and sampling experiment. Three different questions are: how big is the estimated loss change; how uncertain is it; and is it practically acceptable?

For the fixed contexts, per-test-input paired expected-loss differences estimate their original-input-population risk gap. Resampling shared test inputs assesses that conditional Monte Carlo uncertainty. For generalisation over newly sampled contexts/corruptions, the independent units are data seeds and intervention replications. Resample paired seed-level summaries, retaining within-seed conditions together. Ten seeds give limited precision; 2,000 test rows do not become 2,000 independent training-context replications. Paired resampling is described in https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html .

A confidence interval excluding zero concerns evidence for a nonzero effect under its assumptions, not practical importance. Failure to exclude zero does not demonstrate equivalence. For practical non-inferiority choose a defensible loss tolerance epsilon and assess whether the upper confidence bound on Delta is below epsilon; equivalence needs an interval contained within the declared two-sided tolerance. Choosing epsilon after seeing the preferred result is not validation. In this toy study, report effect sizes and variability and label tolerance sweeps as exploratory rather than inventing an application-specific cutoff.

Benchmarks: full-information oracle risk, constant or base-rate forecast, independent clean contexts and specified utility tolerances. Repeated clean-context distributions can calibrate normal diagnostic variation, but clean data may still yield worse finite-probe utility. Detecting corruption and detecting unacceptable utility loss are different labels.

KL ranges from zero to infinity; equal-weight natural-log JS divergence is at most log(2); normalized TV and Hellinger are at most one. These are mathematical ranges, not significance thresholds. For example, for scalar binary Brier risk, Pinsker plus a bounded derivative gives |Delta_B| <= 2 E_X TV(F_X,G_X) <= sqrt(2 E_X KL(G_X||F_X)). This is a conservative population inequality using natural logs, not a measured pass/fail rule. Log loss is unbounded, so analogous magnitude guarantees need appropriate assumptions such as probabilities bounded away from zero.

## 10. Comparative diagnostics: conventions before computation

All proposed forecast discrepancies are calculated at the SAME x, over outcome labels, then averaged over original-population test inputs. Do not compare histograms of probabilities across unmatched x: that discards which input received which forecast.

| Quantity at one x, with F=(1-f,f), G=(1-g,g) | Formula/convention | Role |
|---|---|---|
| Candidate-to-reference KL | sum G log(G/F) | Asymmetric discrepancy |
| Reference-to-candidate KL | sum F log(F/G) | Asymmetric discrepancy; equals candidate log regret only when reference is truth |
| JS divergence | 0.5 KL(F to M)+0.5 KL(G to M), M=(F+G)/2 | Symmetric bounded discrepancy |
| Binary Brier-induced discrepancy | (g-f)^2 | Expected binary Brier regret under reference outcomes, not original-truth risk gap |
| Probability-vector squared distance | 2(g-f)^2 | Same binary quantity up to factor two |
| TV | 0.5 sum abs(F-G) = abs(g-f) | Bounded symmetric discrepancy |
| Squared Hellinger | 1-sum sqrt(F G) | Normalized squared distance; H is its square root |
| W1 on outcomes 0/1, unit ground cost | abs(g-f) | Exactly TV here; not independent evidence |

The ordinary observed Brier score against y and expected Brier risk against p are evaluation scores. The reference-induced (g-f)^2 is a diagnostic. They must have different column names and interpretations.

For binary W1, excess mass |g-f| must move across the distance-one gap between labels 0 and 1, giving equality to TV. A genuinely different transport geometry requires an ordered/numerical outcome with more structure. For unordered multiclass labels a geometry must be justified. Never pass class-probability values as unweighted support locations when intending a Wasserstein comparison over labels; SciPy distinguishes support values and probability weights: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html .

SciPy's jensenshannon returns sqrt(JS), not JS itself: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html . Declare whether averaging distance or divergence; averaging and taking a square root do not commute. Similar care applies to H versus H squared. Although TV and squared discrepancy are monotone functions at one binary input, their averages can rank candidates differently because averaging absolute versus squared errors weights concentrated errors differently.

## 11. Revised next steps

First compare the nonredundant diagnostics on saved predictions, without rerunning TabPFN. Declare signed log/Brier gaps and absolute gaps separately, inspect within-seed ranking differences and tail/subgroup behaviour, and study reference error. Record JS/Hellinger conventions, clipping and exact redundancies. No metric is declared best based only on raw correlation across increasing corruption severity.

Next add a paired X1-shuffle control with the same data, tests, selected rows and permutation maps as X2. Reuse all reference/clean controls. Repeat selected permutations/clean contexts to quantify ordinary variation and keep selection exploratory until evaluated on fresh draws. Only then consider coefficient swaps/symmetry, a simple conventional probe, or realistic learned-generator/application validation as bounded extensions.

The goal is a precise empirical observation that motivates a theorem, bound, counterexample or explanation about diagnostics—not a table with many differently named but algebraically identical numbers.

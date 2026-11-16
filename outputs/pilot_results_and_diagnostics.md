# TabPFN pilot — results and diagnostic study sheet

This collects the original pilot plot, all saved measurements, formulas, empirical calculations and study tables. For explanations of the questions, see diagnostic_questions_companion.md. No new TabPFN inference was run.

## 4. Combined results and the exact metrics implemented

![True probability and context-conditioned TabPFN probabilities](pilot_probabilities.png)

There were 256 context rows, 512 independent test rows, seed 42, one-dimensional logistic truth, V2 weights and two ensemble estimators. Candidate contexts were independent clean, copied-input 10%-flip and copied-input 30%-flip. Actual noise fractions were 30/256 and 83/256.

### 4.1 Reference/candidate disagreement

| Context | Reverse KL G||F | Forward KL F||G | JS | Squared probability-vector distance |
|---|---:|---:|---:|---:|
| Reference | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| Independent clean | 0.00914 | 0.00790 | 0.00210 | 0.00421 |
| Flip probability 0.10 | 0.05853 | 0.03904 | 0.01120 | 0.01986 |
| Flip probability 0.30 | 0.35240 | 0.19443 | 0.05664 | 0.14504 |

### 4.2 Truth error and prediction losses

| Context | KL G||p | KL p||G | Expected binary Brier | Observed log loss |
|---|---:|---:|---:|---:|
| Reference | 0.00873 | 0.01013 | 0.15228 | 0.51114 |
| Independent clean | 0.00189 | 0.00190 | 0.15060 | 0.49867 |
| Flip probability 0.10 | 0.03086 | 0.02297 | 0.15666 | 0.51644 |
| Flip probability 0.30 | 0.24084 | 0.14940 | 0.20770 | 0.62020 |

These are the actual saved measurements. All implemented discrepancies increase across the clean/noisy candidate sequence in this single run. No general preference for reverse KL follows. Clean context is closer to truth than reference, demonstrating that disagreement is not automatically deterioration.

### 4.3 Definition and empirical calculation of every implemented metric

Set M=512. For arbitrary class-probability vectors A_j,B_j, define

\[
\widehat K(A,B)=\frac1M\sum_{j=1}^M\sum_{c=0}^1\bar A_j(c)\log\frac{\bar A_j(c)}{\bar B_j(c)},
\]

where bars mean the clipping/renormalisation above. The class sum computes a categorical KL; the input mean estimates its original-input-population average.

| CSV column | Population quantity intended | Exact computational form |
|---|---|---|
| kl_candidate_reference | E_X KL(G_X||F_X) | K̂(G,F) |
| kl_reference_candidate | E_X KL(F_X||G_X) | K̂(F,G) |
| kl_candidate_truth | E_X KL(G_X||p(·|X)) | K̂(G,p) |
| kl_truth_candidate | E_X KL(p(·|X)||G_X) | K̂(p,G) |

When G=F, kl_candidate_truth is the Step 0 reference-to-truth KL. Both truth directions were saved; they answer different loss questions.

**JS:** form R_j=(F_j+G_j)/2 and compute

\[
\widehat J=\tfrac12\widehat K(G,R)+\tfrac12\widehat K(F,R).
\]

At population level JS is the same half-sum of KLs to the mixture. It is symmetric and bounded by log2 without numerical modifications. The implementation uses the same KL helper and floor convention.

**Squared probability-vector distance:**

\[
\widehat D_{\mathrm{sq}}=\frac1M\sum_j\sum_c(G_j(c)-F_j(c))^2=\frac2M\sum_j(g_j-f_j)^2.
\]

This is a candidate/reference discrepancy. It is not a score against the original test labels, and it is not candidate/truth Brier regret.

**Expected binary Brier:** under the known original truth,

\[
\widehat B=\frac1M\sum_j[p_j(1-g_j)^2+(1-p_j)g_j^2]
=\frac1M\sum_j[(g_j-p_j)^2+p_j(1-p_j)].
\]

The expectation over the two labels is calculated analytically. The mean over inputs is Monte Carlo. We did not compute observed binary Brier in the saved script.

**Observed log loss:**

\[
\widehat L=-\frac1M\sum_j\log\bar G_j(y_j).
\]

It estimates E_(X,Y)~P[−log G_X(Y)]. Its label sample is finite. Expected excess log loss is E_X KL(p(·|X)||G_X), not E_X KL(G_X||p(·|X)).

No TV, Hellinger, Wasserstein, MMD, CRPS, energy score, ECE, coverage or PIT was computed in the saved pilot.

### 4.4 Are there numerical benchmarks?

There is no universal “KL below 0.01 means good” rule. It depends on context size, task, probe, input weighting, probability tails and sampling noise. Some theoretical anchors help:

| Quantity | Anchor/range | What it does not establish |
|---|---|---|
| Any KL | 0 at identical distributions; no finite universal maximum | Practical acceptability threshold |
| JS, natural logs | 0 to log2≈0.6931 | A value near zero is adequate for a given rare subgroup |
| Squared vector distance | 0 to 2; binary value=2(f−g)² | Quality under another loss |
| Binary Brier | Individual/expected score in [0,1]; constant 0.5 forecast gives 0.25 | Zero is attainable in expectation with noisy truth |
| Binary log loss | Constant 0.5 forecast gives log2≈0.6931; can be unbounded | That every score below log2 is better than the best base-rate predictor |

For this symmetric population the base rate is 0.5. More generally compare to the actual base-rate forecast, which need not be 0.5.

Useful experimental references are repeated independent clean contexts, identity contexts, deliberately uninformative contexts, known oracle forecasts and specified utility tolerances. Clean baselines supply a distribution of scores, not one universal cutoff. In this pilot 0.00914 is one clean draw, not a calibrated threshold.

For a genuine metric such as TV, an application may set a tolerable probability error. Translating other scores into that criterion requires a valid inequality and should be recognised as a bound, not an observed guarantee of average usefulness.


## Comparison summary (retained original Section 34)


| Diagnostic | Symmetric? | Bounded? | Uses numerical geometry? | Main caution |
|---|---|---|---|---|
| KL(F||G) | No | No | No | Candidate near-zero probabilities; support mismatch |
| KL(G||F) | No | No | No | Reference near-zero probabilities; reference error |
| JS | Yes | ≤log 2 | No | Saturation; divergence itself is not a metric |
| TV | Yes | ≤1 | No | Full event discrepancy; estimation in continuous settings |
| Hellinger H | Yes | ≤1 | No | Distinguish H from H² |
| Squared vector distance | Yes | ≤2 | No | Class convention; squared quantity is not a metric |
| W1 | Yes | Not on unbounded spaces | Yes | Ground distance, moments and units |
| MMD | Yes | With bounded kernels | Through kernel | Kernel choice; distinguish MMD from MMD² |
| CRPS-induced distance squared | Yes | Not generally | Yes, via thresholds | Units and ordered outcome structure |
| Energy-induced discrepancy | Yes | Not generally | Yes | Scaling, moments, dependence sensitivity |

No single row is intrinsically “best”. Select based on the error type, available representation and desired scientific interpretation.


## Candidate failure types (retained original Section 37)


| Failure | Controlled construction | Mathematical question | Suggested empirical illustration |
|---|---|---|---|
| Symmetric label noise | Flip Y with probability η | Derive p_η; compare probability risk with unchanged Bayes boundary | Existing pilot, later repeated seeds |
| Missing outcome mode at a fixed x | Reduce one conditional outcome probability towards zero | Compare both KL directions and bounded discrepancies | Categorical oracle example before TabPFN |
| Missing input subgroup/mode | Remove or downweight a region A of X | Effect of evaluation weighting and reference coverage | Independent original test set with subgroup reporting |
| Broken predictive dependency | Preserve selected marginals while altering Y|X | Construct cases invisible to marginal/pairwise baselines | Soft XOR example |
| Pure covariate shift | Change P_X but keep P(Y|X) | Ideal conditional diagnostic can be zero while joint fidelity changes | Separate oracle from finite-probe response |
| Spurious association | Change relationship of a nuisance/proxy feature with Y | Dependence on test environment and probe reliance | Small controlled multi-environment example |
| Irrelevant-feature distortion | Change a feature independent of predictive target information | Which discrepancies should remain small for task utility? | Negative control if implemented |

This is a menu. A feasible individual contribution may focus on one or two theoretically distinct cases.



## Additional numerical anchors for this pilot

These baselines were calculated afterwards from the same reconstructed test inputs and labels using the recorded random sequence and NumPy environment. No TabPFN inference was rerun, and the original CSV is unchanged. Oracle means predicting the known original p exactly.

| Forecast | Expected binary Brier | Expected log loss | Observed log loss |
|---|---:|---:|---:|
| Oracle p | 0.14997 | 0.45725 | 0.48746 |
| Constant 0.5 | 0.25000 | 0.69315 | 0.69315 |
| reference | 0.15228 | 0.46738 | 0.51114 |
| independent_clean | 0.15060 | 0.45915 | 0.49867 |
| label_noise_0.10 | 0.15666 | 0.48021 | 0.51644 |
| label_noise_0.30 | 0.20770 | 0.60664 | 0.62020 |

Expected log loss for each TabPFN context above is conditional truth entropy plus the saved KL(p||G), averaged over the test inputs. This is the appropriate direction for original-truth log-loss regret. Observed log loss need not equal expected log loss because test labels are random. A known-truth forecast minimises conditional expected proper loss but need not beat every rival on each finite realised label sample.

The original-reference expected binary Brier, 0.15228, is near the same-input oracle minimum, 0.14997, but there is no formally chosen passing tolerance. The 30%-noise candidate's expected Brier, 0.20770, is worse than the reference yet still better than the uninformative 0.5 forecast's 0.25. Thus “worse” has a benchmark-relative meaning; it need not mean useless. These anchors describe this process and evaluation sample, not a universal diagnostic scale.

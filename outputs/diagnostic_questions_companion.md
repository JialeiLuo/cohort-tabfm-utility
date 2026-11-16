# Study companion: answers to the diagnostic questions

**19 October 2026.** Read beside presentation_preparation.md. This companion addresses the seven current questions and retains the practical items requested earlier: combined results and comparison summaries, the failure-type table, the exact script as plain text, and a presentation-style KL example. Sections 42–44 of the original preparation remain for later; they are not expanded here.

**Important correction:** Not every distribution discrepancy is the direct expected regret of a proper score on the original outcome Y. The broad comparison is still valid; a universal one-to-one “underlying score” interpretation is not.

## 1. Proper scores, different responses and useful interpretation

### 1.1 What is a proper score?

A scoring rule S(Q,y) evaluates a forecast distribution Q against a realised outcome y. Here lower scores are better. It is proper if

\[
\mathbb E_{Y\sim P}S(P,Y)\le\mathbb E_{Y\sim P}S(Q,Y)
\]

for every admissible truth P and forecast Q. It is strictly proper when equality requires Q=P. Reporting the true probabilities is optimal in expectation. It need not win on each individual observation.

The main scores discussed are log loss, Brier, CRPS, energy score, and kernel scores. A raw score can contain irreducible uncertainty. Its induced discrepancy removes the expected score of the correct reference forecast:

\[
D_S(P,Q)=\mathbb E_{Y\sim P}[S(Q,Y)-S(P,Y)].
\]

Examples, with conventions stated explicitly:

| Score | Definition | Expected regret |
|---|---|---|
| Log loss | S(Q,y)=−log q_y | KL(P||Q) |
| Multiclass Brier | Σ_c(q_c−1{y=c})² | Σ_c(p_c−q_c)² |
| Binary Brier | (q−y)² | (p−q)² |
| CRPS | ∫(H_Q(t)−1{y≤t})²dt | ∫(H_P(t)−H_Q(t))²dt |
| Energy score | E||V−y||−½E||V−V′|| | E||U−V||−½E||U−U′||−½E||V−V′|| |
| Kernel score, convention used here | E k(V,V′)−2E k(V,y)+k(y,y) | MMD_k²(P,Q) |

U,U′ are independent draws from P; V,V′ from Q. Numerical scores require appropriate moments/integrability. Characteristic kernels give strict propriety when the expectations exist. [Scoring-rule geometry](https://arxiv.org/abs/1502.01178); [kernel-score application and definitions](https://www.jmlr.org/papers/v23/21-0061.html).

### 1.2 How can responses differ when raw scales differ?

Do not compare “KL=0.1 versus JS=0.02” and infer that KL detected five times as much damage. Instead compare a scientific behaviour:

1. **Rankings:** Do the methods rank the same candidates as better or worse? This is invariant to positive rescaling of a score.
2. **Severity response:** As a specified corruption increases, is the response monotone, flat, saturated or highly variable? Normalised plots can aid display but do not create common units.
3. **Detection at matched false-positive rate:** Use repeated clean candidates to select a separate threshold for each diagnostic, for example a 95th-percentile clean score. Then compare detection probability under corruption. Estimate thresholds separately from the final evaluation repeats.
4. **Relation to independently defined risk:** Does a score track excess log loss, Brier regret, cost-sensitive decisions, or another prespecified target? A metric need not track every target.
5. **Stability:** How much does it vary under independent clean resampling? A large response is less persuasive if the clean baseline is also highly variable.

We have only one clean candidate in the pilot. We can inspect rankings, but cannot yet estimate false-positive rates or stable clean quantiles.

### 1.3 A concrete ranking reversal

Let reference F=(0.98,0.01,0.01). Candidates are A=(0.96,0.02,0.02) and B=(0.98,0.0199,0.0001).

| Candidate | KL(F||G) | KL(G||F) | JS | Squared probability distance | TV |
|---|---:|---:|---:|---:|---:|
| A | 0.006344 | 0.007931 | 0.001751 | 0.000600 | 0.020000 |
| B | 0.039170 | 0.013233 | 0.004055 | 0.000196 | 0.009900 |

TV and squared distance prefer B because less absolute probability moves. Both KL directions and JS prefer A in this example. B nearly removes one rare reference outcome. The ranking disagreement, not cross-column magnitude, is the substantive comparison. If F is truth, forward KL ranks excess expected log loss while squared distance ranks excess multiclass Brier loss. Neither ranking is automatically the universal notion of quality.

### 1.4 What would count as a useful interpretation?

A precise statement connecting the score to a named quantity or decision:

- **Predictive risk:** expected excess log loss under truth equals KL(truth||forecast).
- **Probability accuracy:** expected excess Brier equals squared probability error.
- **Event probabilities:** TV bounds changes in event probabilities and expected bounded losses for fixed decisions.
- **Source information:** JS is the information an observation provides about whether its source was F or G.
- **Geometry:** Wasserstein is minimum probability-transport cost under a chosen outcome distance.

Predictive “information” is otherwise vague. Choose the target: conditional label probabilities, a specific decision, or preservation of an outcome relationship. Information about source identity is not automatically information about the target relationship. If F is an imperfect probe forecast, agreement with F is not necessarily correctness under true p.

## 2. Which theory should we derive first?

These are established mathematical identities to understand and apply, not novel results merely because we derive them ourselves. Novelty would come from a justified implication, limitation or example relevant to the project.

### 2.1 First-priority identities

**Log-score regret:**

\[
\mathbb E_P[-\log q_Y]-\mathbb E_P[-\log p_Y]=\sum_cp_c\log(p_c/q_c)=\mathrm{KL}(P\Vert Q).
\]

**Brier regret:** expand the square and use E_P1{Y=c}=p_c to obtain

\[
\mathbb E_PS_B(Q,Y)-\mathbb E_PS_B(P,Y)=\sum_c(p_c-q_c)^2.
\]

**Binary identities:** TV(F,G)=|f−g|, squared vector distance=2(f−g)². With unit distance between binary classes W1=TV; with the equality kernel MMD²=squared vector distance. These tell us which comparisons are redundant.

**Noise mechanism:** p_η(x)=η+(1−2η)p(x), so oracle binary Brier regret against original truth is η²(1−2p(x))². For η<0.5, the ideal classification boundary at probability 0.5 is unchanged even though probability quality deteriorates.

### 2.2 Local approximations

Let G=F+δ, Σδ_c=0, each f_c>0, and perturbations small relative to f_c. Then

\[
\mathrm{KL}(F\Vert G)=\tfrac12\sum_c\delta_c^2/f_c+O(\|\delta\|^3),
\]

\[
\mathrm{KL}(G\Vert F)=\tfrac12\sum_c\delta_c^2/f_c+O(\|\delta\|^3),
\]

\[
\mathrm{JS}(F,G)=\tfrac18\sum_c\delta_c^2/f_c+O(\|\delta\|^3),\qquad
H^2(F,G)=\tfrac18\sum_c\delta_c^2/f_c+O(\|\delta\|^3).
\]

The leading terms are proportional. Tiny perturbations away from zero probabilities may not expose different rankings. Near-zero probabilities or larger changes deserve separate examples. These expansions are not uniform up to the boundary.

### 2.3 Support conditions

For categorical KL(A||B), require b_c>0 wherever a_c>0 for a finite result. For continuous measures require absolute continuity A≪B, and finite log-ratio expectation for finite KL. Absolute continuity alone does not guarantee a finite integral.

This explains why two empirical continuous samples can have infinite direct empirical KL, and why flooring a zero probability changes the mathematical target. It also explains direction-dependent failures near missing conditional mass.

### 2.4 A useful early bound

Pinsker, using natural logs:

\[
\mathrm{TV}(P,Q)\le\sqrt{\mathrm{KL}(P\Vert Q)/2}.
\]

For a fixed loss h taking values in [0,L],

\[
|\mathbb E_Ph-\mathbb E_Qh|\le L\,\mathrm{TV}(P,Q).
\]

These statements give an explicit meaning to “small discrepancy controls risk” under bounded loss. They do not directly bound unbounded log loss or the behaviour of an arbitrary newly trained learner. Leave the more involved reference-to-truth bound in original Section 43 for later. [Divergence inequalities](https://arxiv.org/abs/1508.00335).

## 3. Notation, clipping, Brier/log loss, and the probability plot

### 3.1 F, G and p

For input x_j:

- p_j(c)=P(Y=c|x_j): known original conditional truth.
- F_j(c)=q_D(c|x_j): reference-context TabPFN forecast.
- G_j(c)=q_D′(c|x_j): candidate-context TabPFN forecast.

In binary notation p_j, f_j and g_j without a class index mean class-1 probabilities; their vectors are (1−p_j,p_j), etc. The reference row sets G_j=F_j by reusing the same array.

### 3.2 Clipping and renormalisation

The code applies, to each row a,

\[
\widetilde a_c=\min(1,\max(10^{-12},a_c)),\qquad
\bar a_c=\widetilde a_c/\sum_d\widetilde a_d.
\]

Clipping sets a lower numerical floor and upper ceiling. Renormalisation restores a row sum of one. For an input row (1,0), clipping gives (1,10^−12); division by 1+10^−12 restores the sum. The floor avoids log(0) and division by zero.

**Important limit:** it replaces true infinite KL with a finite calculation. It is a numerical convention, not a mathematically neutral correction. Even a small floor matters if a study deliberately examines exact support mismatch. The saved pilot does not report the minimum raw probability, so we cannot assert from its CSV alone that clipping was inactive.

KL calculations apply this normalisation to both arrays. Observed log loss applies it to the prediction array. The squared-distance and Brier columns use the original probabilities. JS constructs its midpoint from the original vectors and then calls the KL helper on each term; this distinction matters only if preprocessing changes entries.

### 3.3 Why Brier and log loss differ, even for G=F

G=F means agreement between candidate and reference, not that either equals an observed one-hot outcome or truth. Therefore the reference/reference discrepancies are zero, but its prediction losses need not be zero.

Brier and log loss are also different loss functions, with different scales. For one outcome y=1 and forecast g=0.8:

\[
\text{binary Brier}=(0.8-1)^2=0.04,\qquad
\text{log loss}=-\log0.8\approx0.22314.
\]

There is no reason for their numbers to agree. In our pilot another distinction is that Brier is averaged analytically over possible labels under true p, whereas log loss uses realised test labels.

Even a perfect forecast G=p has expected binary Brier p(1−p) and expected log loss −p log p−(1−p)log(1−p). Those are different measures of irreducible uncertainty. At p=0.5 they are 0.25 and log2≈0.6931.

### 3.4 What the plot shows

Yes: vertical axis is estimated P(Y=1|X=x,context) for each TabPFN context. The black curve is true P(Y=1|x)=sigmoid(2x). Other curves are f(x) or the relevant g(x), not observed binary labels. All predictions are made at the same 512 independent test inputs, sorted by x for plotting. The plot is not a histogram and does not show a sample drawn from each predicted distribution.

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

## 5. Is our KL empirical or Monte Carlo?

The precise description is **exact categorical conditional KL, with a Monte Carlo average over test inputs, using learned probability vectors and a numerical floor**.

- Context datasets are finite, so F and G are model estimates.
- At each fixed x, we sum exactly over the two possible classes; we do not sample predicted labels for KL.
- Test x values are random, so averaging their KLs approximates E_X~P_X.
- We do not compare empirical point-mass distributions over dataset rows.
- We do not average over repeated candidate datasets in this pilot.

For comparison, generic Monte Carlo KL of evaluable densities a,b is N^−1Σlog(a(Z_i)/b(Z_i)), with Z_i~A. That is not the inner calculation used here. Empirical row KL instead inserts empirical frequencies into a discrete formula and can be infinite for independently sampled continuous rows.

## 6. Does each discrepancy have an underlying proper score?

### 6.1 Direct regret on the original prediction outcome

Not every divergence has the form

\[
D(F,G)=\mathbb E_{Y\sim F}[S(G,Y)-S(F,Y)]
\]

for one fixed proper score S that works for every F,G on the original label space.

| Discrepancy | Direct score-regret relationship on Y |
|---|---|
| KL(F||G) | Yes: log loss, expectation under F |
| KL(G||F) | Yes after swapping roles: D_log(G,F), expectation under G. Not the same fixed-F regret |
| Squared probability distance | Yes: multiclass Brier |
| Integrated squared CDF difference | Yes: CRPS |
| Energy discrepancy as defined | Yes up to factor 2: energy score |
| MMD² | Yes: kernel score, with convention specified below |
| MMD (unsquared) | Generally not the same score regret |
| JS | Generally not a direct single-score regret of this form on the original Y |
| TV | Generally not a direct single-score regret of this form on the original Y |
| Hellinger H or H² | Generally not a direct single-score regret of this form on the original Y |
| Wasserstein W1 | Generally not a direct single-score regret of this form on the original Y |

“Generally not” concerns the full family of distributions under this formula. It does not deny other scoring, decision-theoretic or source-classification connections or coincidences on restricted subfamilies.

### 6.2 Why arbitrary discrepancies do not fit the formula

For fixed forecasts Q,R, any such score-regret must satisfy

\[
D_S(P,Q)-D_S(P,R)=\mathbb E_P[S(Q,Y)-S(R,Y)].
\]

The right side is affine in P: for categorical labels it is a weighted sum with weights p_c. This places a strong structural restriction on D. With suitable regularity, scoring-rule regrets have Bregman geometry; an arbitrary symmetric distance need not have it. Squaring a nonlinear transformation of probabilities does not automatically produce score regret on the original labels. [Ovcharov](https://arxiv.org/abs/1502.01178).

### 6.3 MMD² has a particularly clear score

Choose a positive-definite kernel and define

\[
S_k(Q,y)=\mathbb E_{V,V'\sim Q}k(V,V')-2\mathbb E_{V\sim Q}k(V,y)+k(y,y).
\]

Subtract its expected value at Q=P from its expected value at forecast Q, with Y~P. The terms give

\[
D_{S_k}(P,Q)=\mathbb E k(U,U')+\mathbb E k(V,V')-2\mathbb E k(U,V)=\mathrm{MMD}_k^2(P,Q).
\]

For k(c,c′)=1{c=c′}, S_k is multiclass Brier. Our code did not choose or evaluate a kernel: it computed squared vector distance directly. That quantity happens to equal equality-kernel MMD². Do not describe the original run as an MMD implementation.

### 6.4 Other legitimate connections, without confusing the tasks

- JS(F,G)=½D_log(F,M)+½D_log(G,M), M=(F+G)/2. This is an average of two log regrets to a mixture, not one regret D_S(F,G).
- JS also measures the optimal reduction in source-classification log loss (explained next).
- TV determines optimal balanced source-classification accuracy: A*=(1+TV(F,G))/2. This is a separate task: predicting source identity, not the original Y from X.
- Hellinger belongs to f-divergence theory and has related binary-experiment interpretations; it does not inherit the displayed fixed-F score-regret formula merely by being a divergence.
- Wasserstein has an optimal-transport interpretation and, for W1, a dual formulation using 1-Lipschitz test functions. It need not be a proper-score regret to be useful.

For source-experiment links see [Reid and Williamson](https://arxiv.org/abs/0901.0356). We can compare all these as predictive-distribution discrepancies even though only some share the direct proper-score construction.

## 7. Metrics and JS information

### 7.1 Definition of a metric

A metric d satisfies, for every A,B,C:

1. d(A,B)≥0.
2. d(A,B)=0 iff A=B.
3. d(A,B)=d(B,A).
4. d(A,C)≤d(A,B)+d(B,C), the triangle inequality.

Comparing two distributions makes a function a discrepancy, not automatically a metric. “Metric” has this stricter mathematical meaning, although ML papers sometimes use the word loosely for any evaluation measure.

### 7.2 A numerical triangle counterexample for JS

Use F=(1,0), M=(0.5,0.5), G=(0,1), and natural logs:

\[
\mathrm{JS}(F,G)=\log2\approx0.693147,
\]

\[
\mathrm{JS}(F,M)=\mathrm{JS}(M,G)\approx0.215762.
\]

Thus 0.693147>0.215762+0.215762≈0.431523. JS violates the triangle inequality. Its square root does satisfy the metric axioms on the appropriate probability space. [Endres and Schindelin](https://research-repository.st-andrews.ac.uk/handle/10023/1591).

This does not make JS invalid. Metrics permit a specific kind of reasoning: if A is close to B and B close to C, the triangle inequality controls A-to-C distance. A nonmetric discrepancy may require other bounds or a transformation. Squared Euclidean distance also fails to be a metric, while remaining a useful loss.

### 7.3 Why JS measures source information

Fix one input x; suppress it in notation. Create a different, artificial experiment:

1. Flip a fair coin Z, which labels the source.
2. If Z=0 draw Y~F; if Z=1 draw Y~G.
3. Observe Y and try to infer Z.

The unconditional distribution of Y is M=(F+G)/2. Mutual information is

\[
\begin{aligned}
I(Z;Y)
&=\sum_zP(Z=z)\sum_yP(y\mid z)\log\frac{P(y\mid z)}{P(y)}\\
&=\tfrac12\mathrm{KL}(F\Vert M)+\tfrac12\mathrm{KL}(G\Vert M)\\
&=\mathrm{JS}(F,G).
\end{aligned}
\]

If F=G, Y provides no clue about the source, giving JS=0. If their supports are disjoint, Y reveals the source exactly, giving JS=log2 nats, or one bit with base-2 logs. Intermediate overlap gives partial information.

Equivalently, before observing Y the best source-probability log loss is log2. After observing Y, the best achievable expected loss is H(Z|Y). The reduction is log2−H(Z|Y)=I(Z;Y)=JS. This is why it has a source-information interpretation while also directly comparing distributions.

In our project the source label Z is not the original target Y, and no source classifier was fitted. JS is calculated algebraically from the two target-label probability vectors. At every test x, its information interpretation is a thought experiment involving those two forecasts.


# Retained study tables from the preparation document

## A. Proposed comparison summary (original Section 34)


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


## B. Candidate failure types and possible theory (original Section 37)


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


## C. Squared probability distance is bounded by 2

For probability vectors f,g,

\[
\sum_c(f_c-g_c)^2=\sum_cf_c^2+\sum_cg_c^2-2\sum_cf_cg_c\le1+1=2.
\]

Here Σf_c²≤(Σf_c)²=1, likewise for g, and the cross term is nonnegative. Equality occurs for point masses on two different classes, for example f=(1,0),g=(0,1). The Euclidean distance itself is therefore at most √2. The single-probability binary squared difference is at most 1.

## D. What is a coupling?

A coupling is a joint distribution for a pair (U,V) whose U marginal is F and V marginal is G. It is a way of pairing probability mass, not necessarily independent sampling. For categorical distributions, a coupling is a nonnegative matrix π_ab whose row sums are f_a and column sums are g_b. Π(F,G) is the set of all such matrices. Wasserstein chooses a coupling minimising Σ_ab π_ab d(a,b).

Example: F=(0.8,0.2), G=(0.5,0.5). A minimum-cost coupling with unit distance between classes is the matrix [[0.5,0.3],[0,0.2]]. Its row sums are (0.8,0.2), column sums (0.5,0.5), and cost 0.3, so W1=TV=0.3. The independent coupling F⊗G is another valid coupling, but need not have minimum cost.

## E. A presentation-style example: nearly missing conditional mass

“This is one fixed input x, with two possible labels. The reference says both labels are equally likely: F=(0.5,0.5). The candidate says the second label is nearly impossible: G_ε=(1−ε,ε). I want to know how each KL direction responds as ε approaches zero.”

The forward direction is

\[
\mathrm{KL}(F\Vert G_\varepsilon)=\tfrac12\log\frac{0.5}{1-\varepsilon}+\tfrac12\log\frac{0.5}{\varepsilon}=-\tfrac12\log[4\varepsilon(1-\varepsilon)].
\]

The reverse direction is

\[
\mathrm{KL}(G_\varepsilon\Vert F)=(1-\varepsilon)\log[2(1-\varepsilon)]+\varepsilon\log(2\varepsilon)=\log2-H(G_\varepsilon).
\]

| ε | Forward KL F||G | Reverse KL G||F |
|---:|---:|---:|
| 0.1 | 0.510826 | 0.368064 |
| 0.01 | 1.614463 | 0.637146 |
| 0.0001 | 3.912073 | 0.692126 |
| 1e-06 | 6.214609 | 0.693132 |

“Forward KL takes its expectation under the reference. Half the reference probability lies on the nearly removed label, so its penalty diverges. Reverse KL takes its expectation under the candidate. The candidate puts almost no weight on that label, so that term vanishes; the remaining term approaches log2. Reverse KL still detects a difference, but its penalty does not diverge in this example.”

If the roles are swapped, so reference nearly excludes a label while candidate gives it appreciable mass, reverse KL is the direction that diverges. This is a support/weighting example, not a claim that forward KL always wins. It concerns missing label mass at one x, not a missing input subgroup. If reference equals truth, the forward quantity is also excess expected log loss. If reference is an imperfect probe, it only establishes reference disagreement. Exact zero probabilities give infinity in one direction; a numerical floor replaces this with a floor-dependent finite value.

## F. Script and deferred topics

The exact executed script is available as tabpfn_pilot.py and as an identical plain-text copy, tabpfn_pilot_script.txt. No model inference was rerun to prepare this companion. We are leaving original Sections 42–44 for later; the original preparation file remains available.

## References for the clarification

- Ovcharov, Proper Scoring Rules and Bregman Divergences: https://arxiv.org/abs/1502.01178
- Reid and Williamson, Information, Divergence and Risk for Binary Experiments: https://arxiv.org/abs/0901.0356
- Pacchiardi and Dutta, kernel scoring-rule definitions in Score Matched Neural Exponential Families for Likelihood-Free Inference: https://www.jmlr.org/papers/v23/21-0061.html
- Endres and Schindelin, A New Metric for Probability Distributions: https://research-repository.st-andrews.ac.uk/handle/10023/1591
- Sason and Verdú, f-Divergence Inequalities: https://arxiv.org/abs/1508.00335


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

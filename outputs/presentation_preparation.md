# Predictive fidelity with TabPFN: presentation preparation and technical study notes

**Prepared for:** Cohort Project meeting, 19 October 2026  
**Status:** Editable preparation notes, not a finished research paper. The experiment is completed; proposed investigations are provisional.  
**Main interest:** Comparing predictive diagnostics, with a possible theoretical extension to failure detection.


> **Study clarification added 19 October:** See [diagnostic_questions_companion.md](diagnostic_questions_companion.md) for answers about proper scores, calculation conventions, empirical versus Monte Carlo KL, and JS. Not every discrepancy listed below is a direct regret of a proper score on the original outcome Y. MMD² has a kernel-score construction; JS, TV, Hellinger and Wasserstein generally do not fit that same direct formula. [pilot_results_and_diagnostics.md](pilot_results_and_diagnostics.md) puts the plot, all original tables, formulas, comparison summary and failure-type table together.

## How to use this document

This is a detailed explanation for your own understanding, not a script to read in full at the meeting. Part I contains a short proposal and a presentation structure. Parts II–III explain the experiment and results. Parts IV–VI develop the mathematics and possible research directions. The final sections contain questions you may be asked, practical files, and a reading list.

**Evidence labels:** “Observed” means obtained in our saved single-seed pilot. “Derived” means follows from a stated mathematical setup. “Proposed” means not yet tested in this project. Published applications are background evidence from other settings, not evidence that a metric is best for this TabFM task.

## Contents

1. Short proposal and presentation structure
2. The objects we compare: populations, datasets, predictions and observations
3. Exact experimental procedure
4. Results, expectations and limitations
5. KL calculations and Monte Carlo
6. A map of diagnostic families
7. Distribution discrepancies: formulas and mechanisms
8. Proper scoring rules and induced discrepancies
9. Calibration, coverage and PIT
10. Comparing diagnostics fairly
11. Failure detection as a theoretical investigation
12. Research plan and shared resources
13. Likely questions and answers
14. Files, execution record and references

# Part I — What I could present

## 1. Provisional individual proposal

### Specific question

**How does the choice of predictive diagnostic affect the assessment of synthetic-data quality using a fixed tabular foundation model?**

More specifically, when do reverse KL, forward KL, Jensen–Shannon divergence and proper-score-induced discrepancies respond differently, and which differences have a useful interpretation in terms of predictive information or predictive risk?

### Why it matters

Replacing a reference dataset with a synthetic candidate can change a model’s predictive probabilities. A diagnostic compresses those changes into a score, but different diagnostics weight errors differently. They can disagree about what constitutes a large change. Furthermore, agreement with a reference-context prediction does not guarantee agreement with truth, because the reference prediction can itself be wrong.

The project therefore requires understanding what its proposed reverse KL is measuring, rather than assuming that any increase or decrease corresponds directly to intrinsic synthetic-data quality.

### Approach

Primarily theoretical and conceptual, supported by small controlled experiments:

1. Review probability-distribution discrepancies, proper scoring rules and their connections.
2. Derive simple identities, local approximations, support conditions and useful bounds.
3. Construct examples where diagnostics differ or fail to reveal a specified change.
4. Use a fixed TabPFN and known data-generating processes to illustrate the predictions.

### Possible extension

**Failure detection:** Can the theoretical properties of a diagnostic explain which controlled failures it detects or misses? Examples include label noise, missing outcome mass, missing input subgroups and broken dependencies. This is an exploratory interest, not a claim of existing expertise or a commitment to investigate every failure type.

### Realistic first step

Derive the log-loss/forward-KL and Brier/squared-distance relationships. Construct categorical examples involving nearly zero reference or candidate probabilities. Then connect them to the working label-noise pilot.

### Shared resources needed

An agreed package and checkpoint version, a shared TabFM probability interface, a generator with known conditional truth, independent evaluation inputs, and consistent definitions for KL direction, class order, probability clipping and score normalisation. Agree ownership to avoid duplicating infrastructure.

## 2. Suggested 2–3 minute oral version

> My provisional interest is how the choice of diagnostic changes our assessment of predictive fidelity. I want to compare reverse KL with forward KL, JS and proper-scoring-rule alternatives, looking at what each measure penalises and what guarantees it can provide.
>
> I would begin theoretically: derive the scoring-rule connections and build small probability examples where diagnostics behave differently. I am also interested in whether this explains which synthetic-data failures can be detected or missed, although that extension is still exploratory.
>
> We now have a small working TabPFN pilot. We sampled a reference context from a known binary classification process and compared it with an independent clean context and two label-corrupted contexts. The predictions were evaluated on the same independent test inputs. In this single run, reverse KL increased with the tested corruption levels, while the independent clean context was closer to truth than the reference. That illustrates why reference disagreement and actual predictive error are different quantities.
>
> My first step would be to formalise those distinctions and use controlled experiments to illustrate the theory. We need to agree on common model settings, the data generator and metric conventions.

This is a suggested script; change the wording and scope to match what you are comfortable explaining. State that the pilot was prepared with Codex assistance if describing how it was produced. Do not claim you manually implemented every component or that you have validated the general hypothesis.

## 3. Presentation structure

| Segment | What to show | What to say | Suggested time |
|---|---|---|---|
| Question | One-sentence proposal | Why metric choice matters | 30 seconds |
| Setup | D → fixed TabPFN → F; D′ → same checkpoint → G | Known truth separates reference error from replacement effects | 40 seconds |
| Pilot | Probability plot and a few KL values | Working proof of execution; one seed only | 40 seconds |
| Investigation | Theory first; controlled examples; optional failure detection | First step and shared resources | 40 seconds |

Keep the full metric catalogue as backup. Listing every formula aloud would obscure the actual proposal.

# Part II — Understanding the experimental objects

## 4. Four objects that must not be confused

| Object | Notation | Meaning |
|---|---|---|
| Population distribution | P(X,Y) | The rule generating reference examples |
| Finite reference dataset | D={(x_i,y_i)} | A finite random sample from P |
| TabFM predictive distribution | q_D(y|x) | Model probabilities after conditioning on D |
| Observed test label | y_j | One random outcome at test input x_j |

There may also be a modified candidate population Q(X,Y), a finite candidate context D′ and its prediction q_D′.

**Notation used below:** p_x denotes the true conditional distribution P(Y|X=x); F_x=q_D(·|x) is the reference-context prediction; G_x=q_D′(·|x) is the candidate-context prediction. F_x and G_x are distributions over Y, not distributions over context rows. For scalar continuous targets, H_F(t) and H_G(t) denote their CDFs.

For binary classification, write p(x)=P(Y=1|x), f(x)=F_x(Y=1), and g(x)=G_x(Y=1). The complete distributions are respectively (1−p,p), (1−f,f), and (1−g,g), using class order [0,1].

### Prediction versus random realisation

TabPFN classification can return a predicted class or a probability vector. A vector such as (0.2,0.8) defines a full categorical predictive distribution at one input. The class prediction 1 is a decision derived from it, usually its most probable class; it is not ordinarily a random sample from that vector.

For the experiment we used `predict_proba`, not just `predict`. A histogram of predictions across different x values would mix different conditional distributions and would not implement the intended comparison.

### “Synthetic real” and “synthetic synthetic”

Both datasets can be computer-generated. “Reference” and “candidate” name their experimental roles. The reference sample represents data from the original population. The candidate represents data we are assessing as a replacement. The ground truth is the population rule, not the finite reference sample.

The project brief’s page 3, “Controlled Experiments”, distinguishes p, q_D and q_D′. It discusses KL(q_D||p), KL(q_D′||q_D) and KL(q_D′||p). The “Step 0” label comes from the group discussion notes.

## 5. Why use known truth?

With an ordinary real dataset we generally do not know the exact P(Y|X). We can evaluate held-out observed-label scores, but cannot directly calculate KL to the unknown conditional truth.

A controlled simulation supplies that truth. It allows us to ask separately:

- Does the reference-context probe approximate the original task?
- Does substituting candidate context change its predictions?
- Are candidate-context predictions actually farther from original truth?

Knowing truth during evaluation does not give the rule to TabPFN. The model sees only sampled labelled context rows.

# Part III — Our completed experiment

## 6. The population rule

We defined

\[
X\sim\mathcal N(0,1),\qquad Y\mid X=x\sim\operatorname{Bernoulli}(p(x)),\qquad p(x)=\sigma(2x),
\]

where

\[
\sigma(t)=\frac{1}{1+e^{-t}}.
\]

There is one numerical feature and one binary target. Example probabilities:

| x | p(x)=P(Y=1|x) |
|---:|---:|
| −1 | 0.1192 |
| 0 | 0.5000 |
| 1 | 0.8808 |

Even when p(x)=0.8808, an observed label can be 0. The rule is probabilistic, not a deterministic class boundary. The population has irreducible outcome uncertainty.

## 7. Data-generation sequence

We used NumPy’s random generator with seed 42, in this order:

1. Sample 256 reference inputs from N(0,1); sample their Bernoulli labels.
2. Sample 256 independent clean-candidate inputs and labels from the same rule.
3. Sample 512 independent evaluation inputs and labels from the original rule.
4. Sample 256 independent Uniform(0,1) values to determine reference-label flips.

The order matters for reproducing the exact finite samples. A seed alone is not a complete record if the code or order of random draws changes.

### Candidate datasets

| Condition | Inputs | Labels | Interpretation |
|---|---|---|---|
| Reference | Original 256 sampled x rows | Original sampled labels | Reference context |
| Independent clean | 256 fresh x rows | Fresh labels from original conditional | Clean sampling-variation baseline |
| Noise 0.10 | Copy reference x rows | Flip each reference label if its uniform <0.10 | Lower controlled corruption |
| Noise 0.30 | Copy reference x rows | Flip each reference label if its uniform <0.30 | Higher controlled corruption |

The two corruptions share uniforms, so the flipped labels are nested. Actual flips were 30/256=11.72% and 83/256=32.42%. These are random realised fractions, not implementation errors.

The noisy candidate rows are deliberately coupled to the reference rows. The clean candidate is independent. These designs answer different questions and should not be described as identical sampling schemes.

## 8. Why label corruption should flatten the predictive relationship

**Derived:** Let E~Bernoulli(η), independent of X,Y, and Y′ be Y flipped when E=1. Then

\[
\begin{aligned}
P(Y'=1\mid x)
&=(1-\eta)p(x)+\eta(1-p(x))\\
&=\eta+(1-2\eta)p(x).
\end{aligned}
\]

Equivalently,

\[
p_\eta(x)-\tfrac12=(1-2\eta)(p(x)-\tfrac12).
\]

For 0≤η≤0.5, increasing noise contracts probabilities towards 0.5. At η=0.5 the labels carry no information about x in this construction. This does not claim every form of label noise has this formula.

A probe that learns the noisy conditional should produce a flatter curve. The actual finite-context TabPFN curves need not equal this formula exactly. We plotted original truth, not the noisy conditional curves, and did not calculate probe error against the noisy population in the saved pilot.

Fixing candidate X isolates label damage; a full synthetic-data generator would normally generate both features and labels. The pilot is not a trained-generator benchmark.

## 9. Model and execution

- Package: TabPFN 6.4.1.
- Explicit checkpoint: TabPFN V2, `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`.
- Hardware path: local CPU inference through this Codex chat’s shell tool.
- Python: 3.12.14 in a separate virtual environment.
- PyTorch: 2.2.2; NumPy: 1.26.4; SciPy: 1.14.1; scikit-learn: 1.6.1.
- `n_estimators=2`, `random_state=42`, `device='cpu'`.
- Two class probabilities per evaluation row, checked for finite values, correct shape, class order [0,1] and row sums of one.

Each context used a separately initialised wrapper with the same pretrained checkpoint and settings. Calling `fit` supplies task context; we did not optimise or retrain the foundation model weights.

V2 was a pragmatic first-run choice. The installed package resolver selected an older compatible package stack in the Intel execution environment; this does not establish that every newer checkpoint is impossible here. Package version and checkpoint version are different. The cohort should agree on a checkpoint before standardising experiments. [Official model and API documentation](https://github.com/PriorLabs/TabPFN).

## 10. What we expected before looking at results

1. Reference-context probabilities should approximately follow the true sigmoid. There was no prespecified numerical passing threshold.
2. An independent clean context should be broadly similar but need not give identical predictions or equal truth error.
3. Label-noise predictions should become flatter, with more corruption generally increasing original-truth error and reference disagreement.
4. Multiple diagnostics may increase together. This initial experiment was not designed to guarantee a difference in their rankings.

These are expectations, not guaranteed monotonicity theorems for finite-context TabPFN.

## 11. The calculations actually saved

All conditional comparisons use the same 512 evaluation inputs sampled from original P_X. KL uses natural logs. For KL/log loss, probability entries were clipped at 10^−12 and rows renormalised; this is a numerical convention, not a way to preserve genuine infinite KL.

For a given candidate, the proposed diagnostic estimate was

\[
\widehat S_{\mathrm{rev}}=\frac1{512}\sum_{j=1}^{512}\sum_{c=0}^{1}G_{x_j}(c)\log\frac{G_{x_j}(c)}{F_{x_j}(c)}.
\]

The three central comparisons are:

| Quantity | Interpretation |
|---|---|
| Mean KL(F_x || p_x) | Reference probe error against known original truth; Step 0 |
| Mean KL(G_x || F_x) | Candidate/reference predictive disagreement |
| Mean KL(G_x || p_x) | Candidate probe error against original truth |

We additionally saved mean KL(F_x||G_x), mean KL(p_x||G_x), JS(G_x,F_x), squared probability-vector distance, expected binary Brier loss under truth, and observed test log loss.

The reverse and forward directions must be stated explicitly. “KL between the predictions” is incomplete because the order matters.

## 12. Results

### Main comparisons — observed

| Context | Mean KL(G||F) | Mean KL(G||p) | Mean KL(p||G) |
|---|---:|---:|---:|
| Reference, G=F | 0.00000 | 0.00873 | 0.01013 |
| Independent clean | 0.00914 | 0.00189 | 0.00190 |
| Noise probability 0.10 | 0.05853 | 0.03086 | 0.02297 |
| Noise probability 0.30 | 0.35240 | 0.24084 | 0.14940 |

Mean KL(G||p) for the reference row is the Step 0 value, 0.00873. The zero reference/reference entry is zero by construction: it reuses the same predictions, not an independent repeated inference.

### Additional measurements — observed

| Context | Mean KL(F||G) | JS(G,F) | Squared vector distance | Expected binary Brier | Observed log loss |
|---|---:|---:|---:|---:|---:|
| Reference | 0.00000 | 0.00000 | 0.00000 | 0.15228 | 0.51114 |
| Independent clean | 0.00790 | 0.00210 | 0.00421 | 0.15060 | 0.49867 |
| Noise 0.10 | 0.03904 | 0.01120 | 0.01986 | 0.15666 | 0.51644 |
| Noise 0.30 | 0.19443 | 0.05664 | 0.14504 | 0.20770 | 0.62020 |

These columns are not on common scales; compare their behaviour, not their raw numerical sizes as if interchangeable units.

### Probability plot

![Known truth and TabPFN predictions](pilot_probabilities.png)

Black is original truth; blue is reference-context prediction; orange is independent clean; green and red are noisy candidates. The plot connects predictions at sampled test inputs sorted by x. It is not a new uniformly spaced evaluation grid.

### What we learned

- **Workflow:** We successfully obtained conditional probability vectors and computed the intended comparisons.
- **Step 0:** The reference prediction visually follows truth and has small error in this run. We have not defined a formal criterion for “small enough”.
- **Noise response:** Both tested noise levels increased disagreement and truth error; the higher-noise curve is flatter.
- **Clean disagreement:** Independent clean samples produce nonzero disagreement. Detection requires a sampling-variation baseline.
- **Reference is imperfect:** The clean candidate is closer to truth than the reference. Predictive disagreement is not necessarily damage.
- **No winner yet:** All implemented discrepancy measures ranked these conditions similarly. This does not establish that reverse KL is superior or inferior.

### What the pilot does not establish

Only one seed, one context size, one one-dimensional population and one checkpoint were tested. There are no uncertainty intervals, repeated-generator averages, calibrated detection thresholds, subgroup analyses or statistical-similarity baselines. No separate downstream learner was evaluated. The script does not save raw context arrays or all prediction arrays; reproducing them requires rerunning the same script and environment. The original script ran; the saved notebook is an unexecuted wrapper around it.

## 13. Brier and log-loss columns explained

For candidate class-1 probability g and true class-1 probability p,

\[
\mathbb E_{Y\sim\mathrm{Bern}(p)}(g-Y)^2=(g-p)^2+p(1-p).
\]

The expected binary Brier column averages this expression over test inputs. Its nonzero value includes irreducible uncertainty p(1−p), so zero is not the expected goal even under perfect forecasting. Its excess over the truth forecast is the mean (g−p)^2.

The squared vector distance column compares candidate and reference, not candidate and truth:

\[
\|(1-g,g)-(1-f,f)\|_2^2=2(g-f)^2.
\]

The factor two comes from the two-class vector convention. The pilot’s binary Brier score uses a single class-1 probability.

Observed log loss instead uses the sampled test labels:

\[
-\frac1M\sum_j\log G_{x_j}(y_j).
\]

This is a finite-sample estimate of predictive loss. It need not equal conditional entropy plus mean KL(p||G) exactly on a finite realised label sample; the equality holds in expectation over labels.

# Part IV — Calculating divergences correctly

## 14. Conditional KL is not empirical-row KL

For probabilities a_c and b_c on a common categorical support,

\[
\mathrm{KL}(A\Vert B)=\sum_{c:a_c>0}a_c\log(a_c/b_c).
\]

Terms with a_c=0 contribute zero; if a_c>0 and b_c=0 the divergence is infinite. KL is nonnegative but generally asymmetric and does not satisfy the triangle inequality. Individual summands can be negative; the complete sum is nonnegative.

For binary class-1 probabilities a and b,

\[
\mathrm{KL}(\mathrm{Bern}(a)\Vert\mathrm{Bern}(b))=a\log(a/b)+(1-a)\log((1-a)/(1-b)).
\]

At one input, suppose the reference vector is (0.8,0.2) and the candidate is (0.6,0.4). Then

\[
\mathrm{KL}(G\Vert F)=0.6\log(0.6/0.8)+0.4\log(0.4/0.2)\approx0.10465,
\]

while KL(F||G)≈0.09152. This example is illustrative, not an observed pilot row.

### Empirical distributions

For discrete sample values z_k, let a_k/n and b_k/m be empirical frequencies. Their exact empirical KL is

\[
\mathrm{KL}(\widehat P_A\Vert\widehat Q_B)=\sum_{k:a_k>0}\frac{a_k}{n}\log\frac{a_k/n}{b_k/m}.
\]

This is exact for the empirical measures, but not generally exact for the underlying populations. For continuous rows, independent empirical measures usually have disjoint atomic support, yielding infinite direct empirical KL. Histograms or smoothing define different approximating measures and introduce extra choices.

### Monte Carlo is an integration method

If p and q are evaluable densities and Z_i~P,

\[
\mathrm{KL}(P\Vert Q)=\mathbb E_P\log\frac{p(Z)}{q(Z)}\approx\frac1N\sum_i\log\frac{p(Z_i)}{q(Z_i)}.
\]

The samples approximate the expectation; they do not replace density values with point masses. Samples alone do not supply p/q. A finite Monte Carlo estimate can be negative even though population KL is not.

For our classification predictions, the class sum is exact up to numerical precision. The average across random x values approximates an expectation over input locations. The distinction is:

1. Sum over possible labels at a fixed x.
2. Average those conditional discrepancies across evaluation x values.
3. Optionally average again over repeated candidate datasets.

For repeatedly generated candidates D′_1,…,D′_L, with the reference fixed,

\[
\widehat S=\frac1{LM}\sum_{\ell=1}^L\sum_{j=1}^M\sum_cq_{D'_\ell}(c\mid x_j)\log\frac{q_{D'_\ell}(c\mid x_j)}{q_D(c\mid x_j)}.
\]

Our pilot used one candidate at each corruption level, so it did not implement this repeated-dataset expectation. The two estimators inside TabPFN are not two independently sampled candidate datasets.

## 15. Joint population differences versus conditional predictive differences

Under suitable absolute-continuity and integrability conditions,

\[
\mathrm{KL}(P_{XY}\Vert Q_{XY})=\mathrm{KL}(P_X\Vert Q_X)+\mathbb E_{X\sim P_X}\mathrm{KL}(P_{Y|X}\Vert Q_{Y|X}).
\]

This chain identity separates feature-distribution mismatch from conditional-label mismatch. A conditional predictive diagnostic is not automatically a measure of full joint fidelity. Moreover, our diagnostic compares model predictions, which need not equal either population conditional.

The input weighting distribution must be specified: original P_X, candidate Q_X, a mixture, or a deliberately chosen stress-test distribution. Choosing only candidate inputs can hide an omitted input region. We used original P_X inputs.

# Part V — A mathematical map of diagnostic options

## 16. Three families

| Family | Required information | Examples | Main question |
|---|---|---|---|
| Distribution discrepancies | Two distributions, represented by probabilities/densities/CDFs/samples | KL, JS, TV, Hellinger, Wasserstein, MMD | How do these distributions differ? |
| Proper scoring rules | One forecast distribution and an outcome | Log loss, Brier, CRPS, energy score | How good is the probabilistic prediction against observations? |
| Supplementary diagnostics | Forecasts and usually repeated observed outcomes | Calibration, coverage, PIT | Which selected aspect is right or wrong? |

“Parallel” means playing a comparable role, not having the same units, support assumptions or information requirements. Proper scoring rules induce a second family of distribution comparisons through expected regret. This is why they can enter the same research question without equating raw scores with divergences.

The mathematical identities below are standard, with worked derivations supplied to make the conventions explicit. Background references are listed at the end, especially the foundational scoring-rule paper, divergence-inequality literature, and the MMD paper.

## 17. Forward and reverse KL

With reference F and candidate G on a shared finite support:

\[
D_{\mathrm{forward}}(F,G)=\sum_cf_c\log(f_c/g_c),\qquad D_{\mathrm{reverse}}(F,G)=\sum_cg_c\log(g_c/f_c).
\]

**Mechanism:** expected log probability ratios. KL connects to coding inefficiency, likelihood and statistical distinguishability. It compares relative rather than solely absolute probability changes.

**Forward:** near-zero g_c is strongly penalised when f_c remains appreciable. It is sensitive to candidate exclusion of reference-plausible outcomes.

**Reverse:** near-zero f_c is strongly penalised when g_c remains appreciable. It is sensitive to candidate allocation of mass to reference-unlikely outcomes.

Neither direction blindly rewards certainty. Both are zero only at agreement. “Mode-seeking” and “mode-covering” are descriptions of some constrained optimisation behaviour, not universal detection laws.

### A limiting example that exposes the asymmetry — derived

Let F=(1/2,1/2), G_ε=(1−ε,ε). As ε→0,

\[
\mathrm{KL}(F\Vert G_\varepsilon)\to\infty,\qquad\mathrm{KL}(G_\varepsilon\Vert F)\to\log2.
\]

The candidate nearly removes an outcome that reference regards as common. Forward KL diverges; reverse KL remains finite. Reversing the roles reverses which direction diverges. This shows why support-related examples are informative, but it does not show which direction best detects every synthetic-data failure.

### Local approximation — derived

If g_c=f_c+δ_c, Σδ_c=0, all f_c>0 and perturbations are small relative to f_c, Taylor expansion gives

\[
\mathrm{KL}(F\Vert G)=\tfrac12\sum_c\frac{\delta_c^2}{f_c}+O(\|\delta\|^3),
\]

\[
\mathrm{KL}(G\Vert F)=\tfrac12\sum_c\frac{\delta_c^2}{f_c}+O(\|\delta\|^3).
\]

The constants implicit in the remainder depend on staying away from zero. The two directions share the leading term. Consequently, very small regular perturbations may not distinguish their behaviour much. Large changes and near-boundary probabilities may be more useful examples.

## 18. Jensen–Shannon divergence

Let M=(F+G)/2. Define

\[
\mathrm{JS}(F,G)=\tfrac12\mathrm{KL}(F\Vert M)+\tfrac12\mathrm{KL}(G\Vert M).
\]

It is symmetric, lies in [0,log 2] with natural logs, and remains finite when F and G have disjoint support. Its square root is a metric; JS itself is not generally a metric.

**Mechanism:** if the source identity is equally likely to be F or G, JS is the mutual information between source identity and a drawn outcome. It measures how informative an observation is about its source.

**Emphasis:** balanced disagreement without selecting a privileged direction. Boundedness limits extreme log-ratio effects. However, boundedness can also compress severe differences. JS ignores numerical distance between distinct outcomes unless that geometry is built into another representation.

Near F, the same regular perturbation gives JS(F,F+δ)≈(1/8)Σδ_c²/f_c. Thus local rankings may resemble KL up to a scale factor.

## 19. Total variation

\[
\mathrm{TV}(F,G)=\tfrac12\sum_c|f_c-g_c|=\sup_A|F(A)-G(A)|.
\]

TV lies in [0,1], is symmetric and is a metric. It measures the largest event-probability discrepancy. It treats class labels as categories and does not use numerical distances between them.

For any loss function h(y) taking values in [0,L],

\[
|\mathbb E_Fh(Y)-\mathbb E_Gh(Y)|\le L\,\mathrm{TV}(F,G).
\]

This supplies a decision-theoretic interpretation: small TV controls expected loss changes for a fixed bounded loss. It does not automatically bound a newly trained algorithm’s risk without connecting its predictions and decisions to those distributions.

For a binary variable, TV(F,G)=|f−g|. This makes it easy to interpret.

**Pinsker:** with natural logs,

\[
\mathrm{TV}(F,G)\le\sqrt{\tfrac12\mathrm{KL}(F\Vert G)}.
\]

Since TV is symmetric, reversing F and G also gives a valid bound using the reverse KL. Small KL in either direction therefore controls TV; asymmetry does not mean reverse KL has no risk-related interpretation. The relevant assumptions and the downstream loss still matter. [Divergence inequalities: Sason and Verdú](https://arxiv.org/abs/1508.00335).

## 20. Hellinger distance

We use the convention

\[
H^2(F,G)=\tfrac12\sum_c(\sqrt{f_c}-\sqrt{g_c})^2=1-\sum_c\sqrt{f_cg_c}.
\]

H lies in [0,1] and is a metric; H² is the squared distance, not generally a metric. The sum Σ√(f_cg_c) measures probability overlap.

**Mechanism:** transform probabilities by square roots and take Euclidean distance. Relative changes in small probabilities receive more weight than under plain squared probability error, without KL’s unbounded log penalty.

For regular small perturbations, H²(F,F+δ)≈(1/8)Σδ_c²/f_c. Like JS and KL, it shares a related local geometry. It handles zero entries without infinity, but estimating continuous-population Hellinger from finite samples still requires care; boundedness does not solve density estimation.

## 21. Squared probability distance

\[
D_{\mathrm{sq}}(F,G)=\sum_c(f_c-g_c)^2.
\]

It is symmetric and bounded by 2 for probability vectors. Its square root is Euclidean distance; the squared quantity need not satisfy the triangle inequality.

**Mechanism:** quadratic penalty on absolute probability errors. Unlike KL, it has no division by a potentially small reference probability. It is simple, stable and linked directly to multiclass Brier regret.

For binary probabilities, D_sq=2(f−g)²=2TV². At a single binary input, these two therefore contain the same ordering information. Averaging across inputs can yield different dataset rankings because mean |f−g| and mean (f−g)² emphasise different spatial patterns of error.

## 22. Wasserstein distance

For distributions on a space with distance d and suitable moments,

\[
W_1(F,G)=\inf_{\pi\in\Pi(F,G)}\mathbb E_{(U,V)\sim\pi}d(U,V),
\]

where Π(F,G) contains couplings with marginal distributions F and G.

**Mechanism:** minimum work to transport probability mass. It measures how much mass moves and how far. For scalar outcomes with absolute distance,

\[
W_1(F,G)=\int_{\mathbb R}|H_F(t)-H_G(t)|\,dt.
\]

It is a metric under the stated ground distance and can compare empirical measures without overlapping support. It changes with outcome units and feature scaling.

Example: a point mass at 0 versus a point mass at ε has W1=|ε|, but JS=log 2 and TV=1 for every nonzero ε. KL is infinite. This distinguishes geometry-sensitive closeness from support-sensitive distinguishability.

For unordered class labels, assigning distances 1,2,3 would impose arbitrary geometry. With binary labels 0 and 1 and distance 1 between them, W1=TV, so it adds no new comparator in that setting.

**Published use:** WGAN used a Wasserstein-based objective to address generative training difficulties; the authors reported improved stability and informative learning curves. This motivates geometry-aware comparison, but it is a training result in another domain, not validation of a TabFM synthetic-data diagnostic. [Arjovsky et al., 2017](https://proceedings.mlr.press/v70/arjovsky17a.html).

## 23. Maximum mean discrepancy (MMD)

For a positive-definite kernel k,

\[
\mathrm{MMD}_k^2(F,G)=\mathbb E k(U,U')+\mathbb E k(V,V')-2\mathbb E k(U,V),
\]

with independent U,U′~F and V,V′~G. It is squared distance between mean feature embeddings in the kernel’s Hilbert space. A characteristic kernel distinguishes all distributions in the relevant class at population level.

A sample-based biased estimator is

\[
\widehat{\mathrm{MMD}}_b^2=\frac1{n^2}\sum_{i,i'}k(u_i,u_{i'})+\frac1{m^2}\sum_{j,j'}k(v_j,v_{j'})-\frac2{nm}\sum_{i,j}k(u_i,v_j).
\]

An unbiased estimator excludes the within-sample diagonals and uses n(n−1),m(m−1); it can be negative in finite samples.

**Mechanism:** search for distribution differences detectable through a chosen family of kernel features. Kernel bandwidth controls spatial resolution and finite-sample sensitivity. A characteristic kernel’s population identifiability does not guarantee high power with small samples.

For categorical outcomes and equality kernel k(c,c′)=1{c=c′}, MMD²=Σ(f_c−g_c)². It duplicates squared probability distance under that choice.

MMD on context rows (X,Y) is a statistical-fidelity baseline. Conditional MMD on Y at each x is a predictive discrepancy. MMD on a collection of probability vectors over x is yet another object and can lose input-by-input correspondence if used carelessly.

**Published use:** Gretton et al. developed kernel two-sample tests and demonstrated applications including database attribute matching and graph-distribution comparisons. The paper provides test theory, rather than evidence that MMD is always the most sensitive diagnostic. [Gretton et al., 2012](https://www.jmlr.org/papers/v13/gretton12a.html).

## 24. Proper scoring rules: the common framework

A loss-style scoring rule S(Q,y) takes a forecast distribution Q and an observed outcome y. We consistently use **lower is better**; some papers use the opposite sign.

S is proper if, for every admissible true distribution P,

\[
\mathbb E_{Y\sim P}S(P,Y)\le\mathbb E_{Y\sim P}S(Q,Y).
\]

It is strictly proper if equality implies Q=P within the specified class of distributions. The rule makes truthful probabilities optimal in expectation. It does not guarantee that the true distribution wins for every single realised outcome, that finite-sample rankings are stable, or that all errors are equally detectable.

Its induced discrepancy, or expected regret, is

\[
D_S(P,Q)=\mathbb E_{Y\sim P}[S(Q,Y)-S(P,Y)].
\]

The subtraction removes the best achievable expected score for that reference distribution. This is why a raw score can include irreducible uncertainty while its regret is zero at truth. Appropriate finiteness conditions are required; subtracting two undefined infinities is not legitimate.

Two valid but different uses are:

- **Against truth:** P=p_x, Q=G_x. This evaluates prediction accuracy for the original task.
- **Against a reference probe:** P=F_x, Q=G_x. This evaluates agreement with the reference predictive distribution. F_x need not be truth.

Expected regret under G instead of F reverses these roles. Not every discrepancy is a metric or has a unique scoring-rule representation.

## 25. Log loss and KL — derivation

For categorical probabilities,

\[
S_{\log}(Q,y)=-\log q_y.
\]

Then

\[
\begin{aligned}
D_{\log}(P,Q)
&=\sum_cp_c(-\log q_c)-\sum_cp_c(-\log p_c)\\
&=\sum_cp_c\log(p_c/q_c)\\
&=\mathrm{KL}(P\Vert Q).
\end{aligned}
\]

Equivalently, cross-entropy equals entropy plus forward KL:

\[
\mathbb E_P[-\log q_Y]=H(P)+\mathrm{KL}(P\Vert Q).
\]

**Intuition:** an outcome assigned a very low probability has a large surprise/coding cost. A confident wrong forecast is penalised much more than a moderately wrong one. This is useful when rare, severely underpredicted outcomes matter, but can make finite-sample scores sensitive to tails and numerical probability floors.

For continuous outcomes use log density, not the probability of one exact real value. Densities can exceed one and continuous log loss can be negative. The KL regret remains nonnegative when properly defined; raw log loss is not universally nonnegative for regression.

For the project,

\[
D_{\log}(F,G)=\mathrm{KL}(F\Vert G),\qquad D_{\log}(G,F)=\mathrm{KL}(G\Vert F).
\]

The proposed reverse KL therefore has a scoring-rule connection, but its expectation is taken under the candidate predictive distribution. It is not the same expected loss as evaluating G on original reference-generated labels.

## 26. Brier score and squared probability distance — derivation

For C classes use

\[
S_B(Q,y)=\sum_{c=1}^C(q_c-\mathbf1\{y=c\})^2.
\]

Expanding and taking expectation under P,

\[
\mathbb E_PS_B(Q,Y)=\sum_cq_c^2-2\sum_cp_cq_c+1.
\]

At the optimal forecast P this becomes 1−Σp_c². Subtracting,

\[
D_B(P,Q)=\sum_c(q_c-p_c)^2.
\]

For a single binary class-1 probability, the convention S(q,y)=(q−y)² instead yields D_B(p,q)=(p−q)². The two-class vector score is twice the single-probability score. Some software also averages over classes; state the convention.

**Intuition:** squared error applied to probabilities and event indicators. It penalises probability error quadratically, without log loss’s unbounded penalty. Being bounded does not mean it ignores all rare outcomes, but it can weight a severe relative error on a very rare class much less than KL.

At one categorical input, the induced Brier discrepancy is symmetric. Consequently, swapping reference and candidate changes the log-score discrepancy but not this Brier discrepancy.

## 27. CRPS and integrated squared CDF distance

For a real-valued outcome and predictive CDF H_Q,

\[
\mathrm{CRPS}(Q,y)=\int_{\mathbb R}(H_Q(t)-\mathbf1\{y\le t\})^2\,dt.
\]

At each threshold t, the event Y≤t is binary. CRPS integrates its Brier score across all thresholds. It generalises absolute error: for a point forecast Q=δ_a, CRPS(Q,y)=|a−y|.

**Derivation of regret:** for fixed t, the indicator has success probability H_P(t). The expected squared loss is

\[
(H_Q(t)-H_P(t))^2+H_P(t)(1-H_P(t)).
\]

Subtracting the truth forecast and integrating yields

\[
D_{\mathrm{CRPS}}(P,Q)=\int_{\mathbb R}(H_P(t)-H_Q(t))^2\,dt.
\]

This is symmetric, but it is not Wasserstein-1: W1 integrates absolute CDF difference; CRPS regret integrates squared CDF difference.

For independent U,U′~Q,

\[
\mathrm{CRPS}(Q,y)=\mathbb E|U-y|-\tfrac12\mathbb E|U-U'|.
\]

This enables sample-based computation. The second term corrects the incentive to collapse uncertainty merely to get close to a single outcome.

**Emphasis:** numerical closeness, location and spread. It needs only CDFs or samples, not necessarily an evaluable density. It depends on the outcome’s units and may not punish tiny density at the observed outcome as sharply as log loss. Its lack of an infinite density penalty does not negate propriety.

For ordered categories, the ranked probability score uses a sum over cumulative probabilities. Do not impose category ordering on arbitrary nominal labels.

**Published application:** Bracher et al. describe weighted interval score (WIS), which approximates CRPS from specified forecast quantiles and intervals. It was suited to the COVID-19 Forecast Hub’s interval-format submissions, where a full density and reliable tail log score were unavailable. The application illustrates matching the score to the forecast representation. [Bracher et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7880475/).

## 28. Energy score and energy discrepancy

For a vector outcome y in Euclidean space, define, with independent U,U′~Q,

\[
\mathrm{ES}(Q,y)=\mathbb E\|U-y\|-\tfrac12\mathbb E\|U-U'\|.
\]

This is a multivariate extension of the absolute-distance representation of CRPS. With scalar outcomes and absolute distance, ES=CRPS. The usual version requires finite first moments and has strict-propriety guarantees on its appropriate distribution class.

Let independent A,A′~P and B,B′~Q. Direct substitution gives

\[
\begin{aligned}
D_{\mathrm{ES}}(P,Q)
&=\mathbb E\|A-B\|-\tfrac12\mathbb E\|A-A'\|-\tfrac12\mathbb E\|B-B'\|\\
&=\tfrac12\mathcal E(P,Q),
\end{aligned}
\]

where we explicitly define

\[
\mathcal E(P,Q)=2\mathbb E\|A-B\|-\mathbb E\|A-A'\|-\mathbb E\|B-B'\|.
\]

Naming conventions differ: some authors call this quantity energy distance and others use its square root. The formula avoids ambiguity.

**Mechanism:** contrast between-distribution distances with within-distribution spread. It can be calculated from predictive samples and takes outcome geometry into account. Units and multivariate scaling matter.

A proper score can still have low finite-sample sensitivity to selected errors. Scheuerer and Hamill found variogram-based scores more discriminative for some correlation misspecifications than energy score, using simulations and wind forecasts at five locations. [Scheuerer and Hamill, 2015](https://repository.library.noaa.gov/view/noaa/22327/). More recent work explores interpretable scores based on transformations and aggregation. [Pic et al., 2025](https://ascmo.copernicus.org/articles/11/23/2025/index.html).

## 29. The two parallel levels, collected

| Forecast-versus-outcome scoring rule | Induced distribution discrepancy D_S(P,Q) | Natural output domain |
|---|---|---|
| Log loss | KL(P||Q) | Categorical probabilities or continuous densities |
| Multiclass Brier | Σ(p_c−q_c)² | Categorical |
| CRPS | ∫(H_P−H_Q)² dt | Scalar numerical |
| Energy score | ½ times the explicitly defined energy discrepancy | Numerical vectors; scalar case includes CRPS |

The ordinary score is calculated against a realised label; the induced discrepancy integrates excess score against a specified reference distribution. When that reference is a TabFM forecast, the discrepancy measures forecast agreement, not automatically original-truth error.

### Why this distinction matters for the proposal

A coherent proposal is to compare both KL directions, JS and selected score-induced discrepancies as predictive-agreement measures. Separately, use held-out proper scores, known-truth regret and calibration checks to investigate whether agreement tracks useful predictive information.

# Part VI — Supplementary diagnostics and comparison design

## 30. Calibration

For a binary probability forecast r(X), one calibration condition is

\[
P(Y=1\mid r(X)=s)=s
\]

for forecast values s, understood through conditional expectations when exact conditioning events have probability zero. A reliability diagram groups predictions and compares observed frequencies with predicted probabilities.

For multiclass top-label confidence, a commonly used binned expected calibration error is

\[
\mathrm{ECE}=\sum_{b=1}^B\frac{n_b}{N}|\operatorname{acc}(b)-\operatorname{conf}(b)|.
\]

This is a finite-sample, bin-dependent estimate of a selected calibration notion, not a universal distribution distance. Binary calibration and multiclass top-label calibration are not identical definitions.

**Mechanism:** detect overconfidence and underconfidence. It does not reward using all predictive information by itself. A constant base-rate forecast can be calibrated but uninformative; a forecast may be calibrated overall but wrong within subgroups.

**Published evidence:** Guo et al. found temperature scaling effective for image/document classifiers in their evaluated settings. Ovadia et al. subsequently showed that in-distribution calibration need not persist under dataset shift and that several ensemble approaches were strong across their benchmarks. These findings motivate complementary checks; they do not validate calibration error as a full substitute for fidelity. [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html); [Ovadia et al., 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html).

## 31. Interval coverage and width

For a predictive interval [l_j,u_j] with nominal coverage 1−α,

\[
\widehat{\mathrm{coverage}}=\frac1N\sum_j\mathbf1\{l_j\le y_j\le u_j\}.
\]

Coverage near the target is desirable, but unnecessarily wide intervals can achieve it without informative forecasts. Examine widths and proper interval scores as well. Marginal coverage does not guarantee coverage conditional on every x or within every subgroup.

A central interval score is

\[
\mathrm{IS}_\alpha(l,u;y)=(u-l)+\frac2\alpha(l-y)\mathbf1\{y<l\}+\frac2\alpha(y-u)\mathbf1\{y>u\}.
\]

It penalises interval width and misses beyond either boundary, balancing sharpness and coverage. Classification analogues use prediction sets rather than numerical intervals.

## 32. Probability integral transform (PIT)

For a continuous predictive CDF H_x and observed y,

\[
U=H_X(Y).
\]

If the forecast is the correct continuous conditional distribution, U is uniform conditional on X and therefore marginally uniform. PIT histograms can reveal dispersion or bias problems. In simple homogeneous settings, a U shape often indicates underdispersion and a central hump often indicates overdispersion; those interpretations are not universal for heterogeneous forecasts.

Uniformity marginally is necessary in that setting but not sufficient for full conditional correctness. For discrete outcomes use a randomised/adapted PIT, for example

\[
U=H_X(Y^-)+V[H_X(Y)-H_X(Y^-)],\qquad V\sim\mathrm{Uniform}(0,1),
\]

with V independent. Applying the continuous formula naively to binary outcomes does not give the intended uniform reference.

Calibration, coverage and PIT were not computed in our pilot. They are possible supplementary checks, particularly if studying regression.

## 33. Comparing diagnostics fairly

### Fix the objects being compared

Compare the same F_x and G_x at the same x values. Changing the reference, input weighting or target domain changes the question. A dataset-level MMD and a conditional KL are not interchangeable measures of the same object.

### Fix numerical conventions

Use the same class support and ordering. State probability floors and renormalisation. Record whether Brier is binary, summed across classes or averaged. Keep natural logs consistent. Do not claim “metric A is better because its number is larger”: scales differ.

### Define what better means

Possible criteria are stability across clean resamples, sensitivity to a stated perturbation, detection power at fixed false-positive rate, agreement with truth-error rankings, or ability to bound a specified risk. These criteria can conflict. A detector can be sensitive to statistically noticeable changes that have little effect on the chosen prediction task.

### Notice redundancy before implementing everything

For binary outcomes at one input:

- TV=|f−g|.
- Squared vector distance=2TV².
- Wasserstein-1 with unit class distance=TV.
- Equality-kernel MMD²=squared vector distance.
- Binary CRPS on the numerical labels {0,1}=single-probability Brier score.
- Scalar energy score with absolute distance=CRPS.

These are not six independent sources of evidence. Their averages or alternative kernels/geometries can differ, but a useful study should explain where a genuinely new distinction enters. Multiclass or regression examples may reveal differences absent in a binary toy problem.

### Expect local similarities

KL directions, JS and Hellinger share related second-order behaviour away from zero probabilities. Testing only tiny perturbations near agreement may produce almost identical rankings. A theoretically motivated study should include cases where differences are predicted, not search indiscriminately for a winner.

## 34. Proposed comparison summary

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

# Part VII — Possible failure-detection investigation

## 35. Define “failure” and “detected” before running experiments

A synthetic-data failure is a departure from a specified target property. It is not simply “any difference from a finite reference sample”. The target might be joint fidelity, conditional probabilities, subgroup performance or utility for a named learner.

A detection claim needs a criterion. Possibilities include:

- A score separates a specified corrupted process from repeated independent clean samples.
- A score increases with a specified severity parameter.
- A threshold has a stated false-positive rate and power under an alternative.
- A score identifies loss of predictive performance under a specified risk.

A nonzero score alone is insufficient. Two clean finite contexts can disagree, as our pilot already shows. A p-value is evidence against a null, not itself an effect-size or utility measure.

## 36. Task-relevant damage and downstream utility

Let a be a learning or context-conditioning procedure, D a dataset, and h_D=a(D) its predictor or decision rule. Define original-population risk

\[
R_P(h_D)=\mathbb E_{(X,Y)\sim P}\ell(h_D(X),Y).
\]

One operational damage measure is

\[
\Delta_a(D,D')=R_P(h_{D'})-R_P(h_D).
\]

Positive means worse for that learner, original evaluation population and loss. Negative means improvement. For broader conclusions average over context sampling and specify a set of learners. If h is a probability forecast, ℓ may be log or Brier loss; if h is a class decision, ℓ may be 0–1 or cost-sensitive loss.

“Downstream” means how the dataset is subsequently used. It need not be a new real-world domain: fitting a classifier on candidate data and testing on the original population is already downstream evaluation. Patient diagnosis is an application; using diagnostic probabilities to choose treatment adds another layer of decision costs.

The saved pilot evaluates TabPFN probabilities under proper losses. It has not tested whether its disagreement score predicts another learning algorithm’s performance.

### A useful theoretical distinction for our noise model

For 0≤η<0.5,

\[
p_\eta(x)>1/2\quad\Longleftrightarrow\quad p(x)>1/2.
\]

Thus the ideal Bayes 0–1 classification decision is unchanged by this symmetric noise, despite altered probabilities. A perfect learner of p_η can make the same class decisions under original P while having worse log/Brier risk. Finite TabPFN class decisions need not behave identically.

Moreover, oracle binary Brier regret against original truth is exactly

\[
(p_\eta(x)-p(x))^2=\eta^2(1-2p(x))^2.
\]

This provides a theoretical severity relationship before using any TabFM. It also explains why failure detection cannot be assessed without naming the relevant notion of performance.

## 37. Candidate failure types and possible theory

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

## 38. Theoretical example: missing input regions

Suppose candidate Q_X assigns zero mass to a subgroup A with P_X(A)>0. If evaluation inputs are drawn only from Q_X, the subgroup is never queried. The diagnostic then cannot directly assess predictive discrepancies there.

Using independent P_X evaluation inputs makes the subgroup visible in principle. It still does not guarantee detection: the probe might extrapolate correctly, both contexts might share an error, or finite samples might contain too few subgroup observations.

Distinguish this from a missing outcome mode at one x. Missing X coverage concerns the outer evaluation distribution; missing Y mass concerns the inner label distribution. Confusing them can lead to misleading statements about which KL direction detects “missing modes”.

## 39. Theoretical example: rare-region dilution

Let a bounded nonnegative conditional discrepancy d(F_x,G_x) be zero outside A, bounded by B inside A, and P_X(A)=ε. Then

\[
\mathbb E_{P_X}d(F_X,G_X)\le\varepsilon B.
\]

If ε is small, the overall score can be small despite large subgroup discrepancy. Bounded JS, TV and Hellinger permit this bound directly. KL is unbounded, so a uniform B cannot be assumed without additional conditions.

Possible responses include reporting subgroup scores, using a stress-test input distribution, or stating a decision cost that gives the rare subgroup more weight. Changing weights changes the scientific target and should be explicit.

## 40. Theoretical example: broken dependence with unchanged simple statistics

Let X1 and X2 be independent fair bits. Under P,

\[
P(Y=1\mid X_1,X_2)=\begin{cases}0.9,&X_1\ne X_2,\\0.1,&X_1=X_2.\end{cases}
\]

Under Q, keep the same feature distribution but let Y be an independent fair bit.

Under both processes, all three individual variables are balanced, and each feature separately is independent of Y. Marginals and feature–target pairwise correlations match; even each feature’s pairwise mutual information with Y is zero. But the two-feature conditional relationship is destroyed under Q.

An ideal predictive comparison on (X1,X2) detects the change. A full joint statistical test can also detect it. Therefore the correct claim would be “adds information beyond these selected marginal/pairwise baselines”, not “detects something statistical measures can never detect”.

A TabFM may or may not learn the interaction from a finite context. Test oracle conditionals first to separate metric sensitivity from probe limitations. This soft XOR example is proposed; it was not run in our pilot.

## 41. Theoretical example: conditional blindness to pure feature shifts

Suppose P(Y|X)=Q(Y|X), but P_X≠Q_X. If ideal probe predictions recover the same conditional everywhere queried, then their conditional discrepancy is zero. Joint KL can still be positive through the feature-distribution term.

This need not be a failure if the desired target is preserving this conditional prediction task. It is a limitation if the score is advertised as complete joint-data fidelity. A finite-context TabFM can still respond to changed feature coverage, so an oracle argument does not predict that every actual TabPFN score must be zero.

## 42. Probe compatibility versus intrinsic information

The map from context dataset to predictions, D→q_D, is not generally invertible. Different datasets can produce the same forecasts. Thus a score of those forecasts alone cannot identify every property of the original data.

A probe may fail to use a predictive interaction; two contexts differing in that interaction may then look similar through the probe. Conversely, a change that affects this model’s inference may have little relevance for another learner.

Testing multiple TabFMs is one possible sensitivity analysis, but agreement among probes does not prove intrinsic quality. In controlled settings, compare each probe with known truth. In real settings, supplement with independently evaluated tasks/learners and clearly restricted claims.

Intrinsic mathematical properties include support, conditional independences or mutual information under a population model. “Good quality” remains purpose-dependent: relevant properties, estimation uncertainty, sample size, privacy and utility are different dimensions.

## 43. Can small disagreement imply accuracy? A possible theoretical result

KL does not obey a triangle inequality, so do not write KL(G||p)≤KL(G||F)+KL(F||p) without a separate valid theorem and assumptions.

For a genuine metric d, however,

\[
d(G,p)\le d(G,F)+d(F,p).
\]

For TV, combine this with Pinsker at each x. Define

\[
S_{\mathrm{rev}}=\mathbb E_X\mathrm{KL}(G_X\Vert F_X),\qquad
E_{\mathrm{ref}}=\mathbb E_X\mathrm{KL}(F_X\Vert p(\cdot\mid X)),
\]

where p(·|X) denotes the original conditional truth. With finite quantities,

\[
\mathbb E_X\mathrm{TV}(G_X,p(\cdot\mid X))
\le\sqrt{S_{\mathrm{rev}}/2}+\sqrt{E_{\mathrm{ref}}/2}.
\]

The last step uses Jensen/Cauchy–Schwarz to move square roots outside averages. To avoid the overloaded notation in an actual paper, write p(·|X) explicitly.

**Meaning:** small reverse-KL disagreement plus small reference error controls average TV to truth. Small disagreement alone does not suffice. This is a derived starting point using standard inequalities, not a novel theorem established by our project.

This also does not automatically upper-bound log-loss risk, whose penalty is unbounded near zero predicted probabilities. Additional lower-probability/support conditions would be needed for many reverse implications. A fruitful investigation is to identify exactly which risk statements are valid and which require extra assumptions.

## 44. How a theory-led failure study could proceed

1. Specify a target property and loss.
2. Define an oracle perturbation family Q_η and the intended severity parameter.
3. Calculate discrepancies between known conditionals before introducing a model.
4. Derive monotonicity, bounds, limiting behaviour or a counterexample.
5. Introduce finite reference/candidate samples and a fixed TabFM.
6. Separate oracle metric behaviour from probe estimation error and sampling variability.
7. Run a small number of experiments that illustrate the predictions.

This sequence is compatible with your interest in theory. It avoids making the contribution simply a large table of experimental scores.

# Part VIII — A feasible plan and meeting preparation

## 45. Proposed scope, rather than committing to everything

**Primary:** theoretical comparison of KL directions, JS and score-induced discrepancies for conditional predictive fidelity.

**Initial domain:** classification with a fixed probe. Use TV/Hellinger as theoretical comparators where bounds or metric geometry are helpful. Do not implement every metric merely because it appears in the literature map.

**Optional extension:** one failure family with a precise theoretical question, such as nearly removed conditional mass or missing input coverage.

**Later only if useful:** regression with CRPS/Wasserstein, multiple checkpoints, or external downstream learners.

## 46. First steps for Week 2

| Step | Deliverable | Why it is manageable |
|---|---|---|
| Formalise notation and criterion | One page defining reference, candidate, truth and input weighting | Prevents ambiguity before experimentation |
| Derive score connections | Log loss→forward KL; Brier→squared distance | Short derivations already outlined here |
| Construct boundary examples | Two simple categorical cases and diagnostic values | No TabPFN execution needed |
| Choose one failure question | A perturbation family plus expected behaviour | Theory can guide the experiment |
| Coordinate shared setup | Agreed generator, model version, test inputs and metric conventions | Avoid duplicated incompatible work |
| Repeat pilot if claiming patterns | Multiple independent seeds and saved predictions/contexts | Adds evidence only after the question is defined |

The number of repeats should reflect runtime and the uncertainty you need to resolve. Do not present an arbitrary seed count as a guarantee of reliability.

## 47. What to bring to the meeting

- A clear provisional research question and explanation of why it matters.
- The short proposal in Section 1, explicitly naming theoretical work as the main approach.
- The probability plot and the main result table, if helpful.
- One conceptual example, such as the two KL directions near missing conditional mass.
- A first step and the shared resources you need.
- A statement that failure detection is a possible extension, not a completed literature review or result.

You do not need to present every formula. Keep the document as explanatory backup and edit a short speaking version from it.

## 48. Questions you may be asked

### What is the actual research contribution, rather than just computing metrics?

A contribution could identify conditions under which a diagnostic reflects predictive loss, construct a failure case for a proposed interpretation, or explain why diagnostics disagree. Empirical illustrations support that argument. Merely showing that many scores increase under heavy corruption would be a weaker contribution.

### Why not just use predictive accuracy?

Accuracy discards probability information. Two forecasts can choose the same class but assign very different probabilities. Our symmetric label-noise model can preserve the ideal class boundary while damaging probability quality. The appropriate criterion depends on whether the downstream use needs decisions, probabilities or uncertainty.

### Is reverse KL justified by its scoring-rule connection?

It has a valid connection, but the expectation is under the candidate distribution. This differs from excess log loss under original truth. The connection clarifies the quantity; it does not by itself show that this direction is preferable for synthetic-data assessment.

### Why use a known population if real life is different?

It supplies an oracle for checking whether the proposed diagnostic reflects what we claim. Once the mechanism is understood, real-data evaluation can use held-out scores and other evidence without assuming known truth.

### Why are noisy inputs copied rather than synthesised?

To isolate label damage. It is a controlled perturbation, not a full generative pipeline. The independent clean candidate already uses new feature and label rows; future candidates can modify or regenerate both.

### Did the experiment prove successful failure detection?

No. It showed an increasing response to two tested corruption levels in one run. Robust detection would require independent clean/corrupt repetitions and a defined criterion. No detection threshold was calibrated.

### Why is a clean candidate closer to truth than the reference?

Both are finite random contexts. One may be more informative for the probe by chance. The reference is a baseline, not an oracle. This is exactly why known truth and clean-resample baselines help.

### Could synthetic data produce better predictions than reference data?

Yes, in principle, for a given probe and finite context. Smoothing, denoising or a favourable sample may improve prediction. Reference disagreement should not automatically be labelled a failure.

### Are all the listed measures meaningful for binary classification?

Some collapse to equivalent quantities under natural choices. Wasserstein with unit class distance is TV; equality-kernel MMD is squared probability distance; binary CRPS is Brier. A broad comparison needs to acknowledge these identities rather than count them as independent evidence.

### Which alternatives will you actually start with?

Both KL directions, JS and Brier-induced squared distance, adding TV/Hellinger when studying bounds and metric-based guarantees. Treat the remaining catalogue as possible extensions, not the initial implementation target.

### Why V2?

It was an explicitly chosen practical checkpoint for the first local pilot, not a conclusion about the best probe. The current experiment uses package 6.4.1 with V2 weights. Agree the shared version before building broader comparisons.

### What has already been run, and what remains hypothetical?

Run: the one-dimensional binary process, one independent clean context, two label-noise contexts, and the saved metrics. Hypothetical: soft XOR, missing subgroups, multiple probes, TV/Hellinger/Wasserstein/MMD/CRPS/energy comparisons, calibration/coverage/PIT analyses, significance or detection-power studies, and separate downstream learners.

## 49. Glossary

| Term | Meaning here |
|---|---|
| Conditional distribution | Probabilities over Y for one fixed x |
| Context | Labelled examples supplied to the pretrained TabFM |
| Predictive fidelity | Preservation of predictive information, operationalised through a specified probe/task |
| Statistical fidelity | Similarity of selected properties of dataset/population distributions |
| Oracle | Known truth available in controlled simulations |
| Proper score | Forecast loss minimised in expectation by reporting truth |
| Score regret | Expected excess score relative to the reference distribution’s own forecast |
| Metric | A nonnegative symmetric distance satisfying identity and triangle inequality |
| Divergence | A discrepancy that need not be symmetric or satisfy a triangle inequality |
| Support | Outcomes/regions to which a distribution assigns mass or density in the relevant measure-theoretic sense |
| Calibration | Agreement of forecast probabilities with appropriate observed frequencies |
| Sharpness | Concentration of predictions, assessed alongside correctness/calibration |
| Inductive bias | A model’s preferences and limitations in learning/inference from finite context |
| Monte Carlo | Approximation of an expectation using random samples |
| Downstream utility | Performance when a dataset is subsequently used for a specified predictive/decision task |

# Part IX — Practical record and reading

## 50. Files and reproducibility

Current accessible project folder:

`/Users/luojialei/Desktop/ChatGPT/Codex/Cohort Project/`

Open Finder and press Command–Shift–G, then paste that path. All preparation and result files are in `outputs/`.

| File | Purpose |
|---|---|
| presentation_preparation.md | This detailed preparation document |
| tabpfn_pilot.py | Executed experiment implementation |
| tabpfn_pilot.ipynb | Unexecuted notebook wrapper that runs the script |
| pilot_results.csv | Full numerical results |
| pilot_probabilities.png | Probability plot |
| pilot_metadata.json | Seed, sizes and software settings |
| requirements-pilot.txt | Installed dependency snapshot |
| experiment_record.md | Execution details and relocation explanation |
| individual_proposal.md | Earlier shorter proposal |
| meeting_notes.md | Earlier short meeting outline |
| README-pilot.md | Rerun instructions |

Run from the Desktop project folder using:

```sh
work/tabpfn-py312/bin/python outputs/tabpfn_pilot.py
```

This overwrites the current result files if rerun. Copy or version them before intentionally changing the experiment. The Python environment is linked from the original mirror location because virtual environments may contain absolute paths. The weights and outputs moved to the Desktop folder. Synced source files were not modified.

The original `python3` command resolved to Python 3.7.5, while `python` resolved to Miniforge Python 3.12.12. The pilot used a separate Python 3.12.14 environment. The earlier claim that “your default Python is too old” was too broad; shell command resolution depends on environment activation and startup settings.

The run was prepared and executed with Codex assistance using local CPU inference. Downloads were used for packages and weights. No hosted TabPFN prediction service was used. The saved script and metadata are the record of what was actually done; the pilot was not a manuscript submission or a validated final benchmark.

## 51. Reading list with specific purposes

The following are primary research sources or official documentation. The catalogue is a starting literature map, not an exhaustive systematic review.

1. **Project brief, cohort_project.pdf, page 3 (“Controlled Experiments”) and page 4 (“Approach”).** Establishes the three comparisons and preference for small controlled investigations. Read the synced source, which remains unchanged.

2. **Gneiting and Raftery (2007), Strictly Proper Scoring Rules, Prediction, and Estimation.** Starting point for propriety and score-induced discrepancies. Read to understand the conceptual distinction between scoring forecasts and comparing distributions; conventions and admissible distribution classes matter. [Paper](https://doi.org/10.1198/016214506000001437); [author institution record](https://stat.uw.edu/research/tech-reports/strictly-proper-scoring-rules-prediction-and-estimation-revised).

3. **Sason and Verdú (2016), f-Divergence Inequalities.** Use for TV/KL/Hellinger relationships and the conditions behind inequalities. Useful for translating discrepancy bounds into carefully stated claims. [Paper](https://arxiv.org/abs/1508.00335).

4. **Thorarinsdottir, Gneiting and Gissibl, Using Proper Divergence Functions to Evaluate Climate Models.** Relevant connection between proper scoring rules and evaluating distributions from samples. Read if developing the “which divergences have a defensible evaluation interpretation?” aspect. [Paper](https://arxiv.org/abs/1301.5927).

5. **Gretton et al. (2012), A Kernel Two-Sample Test.** Kernel mean embeddings, MMD estimation and testing. Application examples include database attribute matching and graph data; useful as a statistical baseline with clear finite-sample and kernel-choice considerations. [Paper](https://www.jmlr.org/papers/v13/gretton12a.html).

6. **Arjovsky, Chintala and Bottou (2017), Wasserstein Generative Adversarial Networks.** Explains geometric/support issues motivating Wasserstein. Their generative training findings should not be mistaken for direct evidence about this project’s evaluator. [Paper](https://proceedings.mlr.press/v70/arjovsky17a.html).

7. **Guo et al. (2017), On Calibration of Modern Neural Networks.** Reliability diagrams, ECE and post-hoc calibration for image/document classification. Useful for understanding calibration diagnostics and their scope. [Paper](https://proceedings.mlr.press/v70/guo17a.html).

8. **Ovadia et al. (2019), Can You Trust Your Model’s Uncertainty?** Uses multiple scores under dataset shift. Their results show that ordinary held-out calibration need not transfer to shift; useful for motivating complementary metrics rather than relying on calibration alone. [Paper](https://papers.neurips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html).

9. **Bracher et al. (2021), Evaluating Epidemic Forecasts in an Interval Format.** WIS, interval-score decomposition and CRPS approximation for epidemic forecasts supplied as quantiles/intervals. Shows why forecast representation determines feasible diagnostics. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7880475/).

10. **Scheuerer and Hamill (2015), Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities.** A concrete example of different scores’ sensitivity to correlation misspecification; simulations and wind-forecast case study. [Paper record](https://repository.library.noaa.gov/view/noaa/22327/).

11. **Pic et al. (2025), Proper Scoring Rules for Multivariate Probabilistic Forecasts Based on Aggregation and Transformation.** Interpretable targeted scoring approaches, controlled experiments and wind forecasts. Relevant if failure-specific scoring becomes a later direction. [Paper](https://ascmo.copernicus.org/articles/11/23/2025/index.html).

12. **Prior Labs, official TabPFN repository.** API, available model versions and installation guidance. The current upstream defaults can change; record exact package/checkpoint choices for the study. [Repository](https://github.com/PriorLabs/TabPFN).

## 52. Statements to keep precise in your presentation

- Say “predictive distributions at the same test inputs”, not “KL between the datasets” when describing this pilot.
- Say “single-seed pilot”, not “validated benchmark” or “proof that reverse KL detects failures reliably”.
- Say “candidate/reference disagreement”, not automatically “quality loss”.
- Say “excess expected log loss equals forward KL from truth to forecast”, not “raw log loss is KL”.
- Say “Brier-induced squared distance”, distinguishing it from a raw observed-label Brier score.
- Say “same pretrained checkpoint and settings”, not “we retrained TabPFN for each dataset”.
- Say “failure detection is an exploratory theoretical extension”, not an investigation already completed.
- Say “selected statistical baselines can miss a dependence”, not “all statistical measures miss it”.
- Say “the metric map is broad; implementation scope is provisional”.


## 53. Worked example: diagnostics can genuinely rank candidates differently

**Derived illustrative example, not a TabPFN pilot result.** At one input let the reference probabilities over three classes be F=(0.98,0.01,0.01). Compare A=(0.96,0.02,0.02) and B=(0.98,0.0199,0.0001). All entries are positive and sum to one.

| Candidate | KL(F||G) | KL(G||F) | JS | Squared probability distance | TV |
|---|---:|---:|---:|---:|---:|
| Candidate A | 0.006344 | 0.007931 | 0.001751 | 0.000600 | 0.020000 |
| Candidate B | 0.039170 | 0.013233 | 0.004055 | 0.000196 | 0.009900 |

Squared probability distance and TV prefer B: less total probability is moved. Both KL directions and JS prefer A in this particular example. In B, the third class is assigned only 0.0001 instead of the reference 0.01, a 100-fold reduction; the relative change is severe even though the absolute change is only 0.0099. In A, more total probability moves but neither rare class is nearly excluded.

If F is also the true conditional, forward KL ranks expected log-loss regret and squared probability distance ranks multiclass Brier regret. Their different preferences are legitimate consequences of different loss functions, rather than one calculation being wrong. If F is merely an imperfect probe prediction, the example establishes disagreement with the reference; it does not establish which candidate is closer to actual truth.

This is the kind of small theoretical example your investigation could analyse before requiring any model run. It supplies a more informative comparison than a case where every metric agrees.

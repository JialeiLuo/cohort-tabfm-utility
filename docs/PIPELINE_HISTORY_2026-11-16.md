# Cohort Project — Research Pipeline and Instructions

> Updated 16 November 2026: see the dated methodological amendment at the end for the clarified comparative-diagnostic focus and next actions. Completed experiment records remain unchanged.

## Project context

I am working on the University of Oxford EIT CDT Fundamentals of AI cohort project (2026–27), investigating:

**Can Tabular Foundation Models (TabFMs) be used to assess the predictive quality of synthetic data, and is reverse KL divergence an effective diagnostic for doing so?**

The project brief is in `cohort_project.pdf`.

My individual focus is **Downstream Predictive Utility of Synthetic Data Using Tabular Foundation Models**.

At our cohort meeting, we agreed that I should adopt a bottom-up, experiment-driven approach rather than studying abstract theory in isolation.

The intended workflow is:

1. Get hands-on experience with pretrained TabFMs.
2. Construct simple controlled experiments.
3. Generate synthetic datasets with different types of corruption.
4. Compare TabFM predictions using real versus synthetic data.
5. Evaluate downstream predictive utility and its relationship with reverse KL.
6. Identify empirical patterns, discrepancies, and counterexamples.
7. Investigate theoretical explanations for those observations.

**Important:** I want to understand the experiments and their mathematical meaning, not just have code written for me. Please explain what we are doing, why, and what the results tell us.

## Working principles

- Use Python, starting with TabPFN.
- Prioritise small, controlled, reproducible experiments.
- Avoid unnecessary large-scale model training or benchmarking.
- Keep the pretrained TabFM fixed when comparing context datasets.
- Use a known data-generating process (DGP) initially so that the true conditional distribution is available.
- Separate changes caused by synthetic-data corruption from ordinary sampling variability and TabFM approximation error.
- Start with simple binary classification, then expand if findings justify it.
- Use theory to explain empirical observations rather than choosing a theoretical problem before running experiments.
- Work incrementally. Check that each stage succeeds before proceeding.
- Maintain a checklist and research log throughout.
- Do not redo work already completed in this Work session.

---

# Phase 1 — Get Hands-On with TabFMs

**Estimated time:** 0.5–1 project day

**Goal:** Understand how a pretrained TabFM works by running one, inspecting its predictions, and experimenting with its input data.

### Tasks

- [ ] 1.1 Read the basic TabPFN documentation and understand labelled context data versus query/test data.
- [ ] 1.2 Set up a Python environment and install TabPFN and necessary dependencies.
- [ ] 1.3 Run a binary classification example using two input features.
- [ ] 1.4 Inspect `predict_proba()` outputs rather than only predicted class labels.
- [ ] 1.5 Compare TabPFN's predicted probabilities with the true conditional probabilities from the DGP.
- [ ] 1.6 Change the context size (20, 50, 100 observations) while keeping the test inputs fixed, and compare predictions.
- [ ] 1.7 Explain how TabPFN's `fit()` differs from conventional task-specific model training.

**Deliverable:** A working Python experiment demonstrating TabPFN predictions and how they respond to context size.

**Completion check:** Can I independently supply labelled context data to TabPFN, obtain predicted probabilities on new observations, and explain why changing the context changes the predictions despite fixed pretrained neural-network parameters?

**Current status:** The initial installation and experiment may already have been completed in this Work session. Inspect the existing files and execution results before continuing. Mark completed tasks accordingly.

---

# Phase 2 — Build the Baseline Experiment

**Estimated time:** 0.5–1 project day

**Goal:** Create a controlled predictive problem with a known ground-truth distribution.

### DGP

Start with two independent Gaussian features:

\[
X_1,X_2\overset{\mathrm{iid}}{\sim}N(0,1)
\]

and a binary outcome:

\[
Y\mid X_1,X_2\sim\mathrm{Bernoulli}(\sigma(2X_1+X_2))
\]

where

\[
\sigma(z)=\frac{1}{1+e^{-z}}.
\]

The true conditional probability is therefore known.

### Tasks

- [ ] 2.1 Implement the DGP in Python.
- [ ] 2.2 Generate a reference context dataset \(D\) containing 200 observations.
- [ ] 2.3 Generate an independent test dataset containing 2,000 observations.
- [ ] 2.4 Calculate the true conditional probabilities \(p(y\mid x)\) for the test observations.
- [ ] 2.5 Run TabPFN using \(D\) as context to obtain \(q_D(y\mid x)\).
- [ ] 2.6 Calculate baseline log loss and Brier score.
- [ ] 2.7 Calculate disagreement between \(q_D\) and the true conditional distribution \(p\).

**Deliverable:** A reproducible baseline containing the reference dataset, test dataset, true conditional probabilities, and TabPFN predictions.

**Completion check:** Can we quantify the discrepancy between TabPFN's predictions and the true DGP before introducing any synthetic-data corruption?

---

# Phase 3 — Generate Synthetic Datasets

**Estimated time:** 1–2 project days

**Goal:** Introduce controlled changes to synthetic data and observe how TabPFN predictions respond.

### Initial corruption mechanism: label flipping

Generate a synthetic dataset \(D'\) from the same DGP as the reference dataset.

Independently flip each synthetic label with probability \(\alpha\).

Use:

\[
\alpha\in\{0,0.05,0.10,0.20,0.30,0.50\}.
\]

### Tasks

- [ ] 3.1 Generate an independently sampled, uncorrupted synthetic dataset \(D'\) of size 200.
- [ ] 3.2 Implement random label flipping at the specified corruption levels.
- [ ] 3.3 Keep context size, test inputs, and pretrained TabFM fixed.
- [ ] 3.4 Run TabPFN separately with each synthetic dataset as context.
- [ ] 3.5 Save the resulting predictive probabilities \(q_{D'}(y\mid x)\).
- [ ] 3.6 Repeat experiments across multiple random seeds, initially 10.
- [ ] 3.7 Introduce a second corruption mechanism, such as broken feature–label dependencies or spurious correlations.

For each seed, distinguish ordinary variation between independently sampled reference and synthetic datasets from the additional effects of corruption. Where useful, apply multiple corruption levels to the same underlying synthetic dataset.

**Deliverable:** Predictive probabilities for multiple corruption mechanisms, severity levels, and random seeds.

**Completion check:** Can we quantify how changes to synthetic data affect the TabFM's predictive distributions?

---

# Phase 4 — Evaluate Downstream Predictive Utility

**Estimated time:** 1–2 project days

**Goal:** Determine whether reverse KL divergence is informative about downstream predictive performance.

Let:

\[
q_D(y\mid x)=q_{\mathrm{FM}}(y\mid x,D)
\]

and

\[
q_{D'}(y\mid x)=q_{\mathrm{FM}}(y\mid x,D').
\]

Both use the same pretrained TabFM, with different context datasets.

### Primary diagnostic

Expected reverse KL:

\[
\mathbb E_X\left[
\mathrm{KL}\left(q_{D'}(\cdot\mid X)\|q_D(\cdot\mid X)\right)
\right].
\]

Approximate the expectation using the common test inputs.

### Downstream predictive utility

Evaluate both predictors on the same real-distribution test dataset.

For a predictive loss \(\ell\), define:

\[
R(q)=\mathbb E_{(X,Y)\sim P}[\ell(q(X),Y)].
\]

The signed utility gap is:

\[
\Delta R=R(q_{D'})-R(q_D).
\]

A positive gap indicates worse predictive performance using synthetic context. A negative gap indicates improvement.

### Tasks

- [ ] 4.1 Calculate log loss for every synthetic-context predictor.
- [ ] 4.2 Calculate Brier scores.
- [ ] 4.3 Calculate signed and absolute utility gaps relative to the real-context baseline.
- [ ] 4.4 Calculate reverse KL, averaged over common test inputs.
- [ ] 4.5 Calculate forward KL and optionally Jensen–Shannon divergence.
- [ ] 4.6 Compare both \(q_D\) and \(q_{D'}\) against the true conditional distribution \(p\).
- [ ] 4.7 Plot utility gap against reverse KL.
- [ ] 4.8 Plot utility gap and reverse KL against corruption severity.
- [ ] 4.9 Examine variability across random seeds.

Use appropriate numerical safeguards when calculating KL divergences and log loss.

Because the DGP is known, also consider computing expected log loss analytically conditional on each test feature vector, using the true class probability. This can reduce noise from sampled test labels.

**Deliverable:** Tables and plots comparing synthetic-data corruption, predictive utility, and divergence-based diagnostics.

**Completion check:** Does reverse KL reliably track deterioration in downstream predictive utility? Are there situations in which it fails?

**Important distinction:** Initially, downstream utility means evaluating TabPFN with synthetic context on real-distribution test observations. Training a separate conventional downstream model on synthetic data and testing it on real data is an optional extension, not the primary experiment.

---

# Phase 5 — Investigate Empirical Patterns

**Estimated time:** 1–2 project days

**Goal:** Identify one or two robust empirical findings that motivate theoretical investigation.

### Tasks

- [ ] 5.1 Compare reverse KL versus utility across corruption mechanisms.
- [ ] 5.2 Identify examples of large reverse KL but small utility deterioration.
- [ ] 5.3 Identify examples of small reverse KL but substantial utility deterioration.
- [ ] 5.4 Investigate whether diagnostic values change monotonically with corruption severity.
- [ ] 5.5 Examine the effects of real and synthetic context sizes.
- [ ] 5.6 If feasible, repeat selected experiments using another TabFM, such as TabICL.
- [ ] 5.7 Select one or two findings worth investigating theoretically.

Potential questions include:

- Does reverse KL distinguish different types of synthetic-data failure?
- Can two synthetic datasets have similar reverse KL but very different predictive utility?
- Can synthetic data improve predictive performance despite differing substantially from the reference dataset?
- Is the diagnostic measuring intrinsic synthetic-data quality or compatibility with a particular TabFM's inductive biases?
- Does diagnostic reliability depend on how accurately the TabFM approximates the true conditional distribution?

**Deliverable:** One or two well-supported empirical findings, ideally with plots and uncertainty estimates.

**Completion check:** Can we formulate a precise theoretical question motivated by an observed experimental phenomenon?

---

# Phase 6 — Develop Theoretical Insights

**Time:** Remaining project time

**Goal:** Explain empirical observations mathematically and relate them to the project's overarching research question.

### Starting theoretical relationship

For log loss, the excess predictive risk relative to the true conditional distribution satisfies:

\[
R(q)-R(p)
=
\mathbb E_X\left[
\mathrm{KL}\left(p(\cdot\mid X)\|q(\cdot\mid X)\right)
\right].
\]

This provides an exact connection between predictive utility and forward KL from the true distribution to the predictor.

However, our proposed diagnostic is:

\[
\mathbb E_X\left[
\mathrm{KL}\left(q_{D'}(\cdot\mid X)\|q_D(\cdot\mid X)\right)
\right].
\]

These are different quantities.

The theoretical question is how, and under what assumptions, the proposed reverse KL relates to downstream predictive risk.

### Tasks

- [ ] 6.1 Study the identity connecting expected log-loss regret to KL divergence.
- [ ] 6.2 Analyse the relationship between \(\mathrm{KL}(q_{D'}\|q_D)\) and predictive risk differences.
- [ ] 6.3 Identify sufficient conditions under which small reverse KL implies small utility differences.
- [ ] 6.4 Investigate the role of the approximation error between \(q_D\) and the true distribution \(p\).
- [ ] 6.5 Construct a simple counterexample if the experiments suggest diagnostic failure.
- [ ] 6.6 Compare theoretical predictions with observed TabFM behaviour.
- [ ] 6.7 Write up the empirical results, theoretical interpretation, and limitations.

Possible theoretical directions include:

**A. Diagnostic consistency:** Under what conditions does a small reverse KL guarantee a small downstream predictive utility gap?

**B. Counterexamples:** Can reverse KL be small while the predictive utility gap is large, or vice versa?

**C. Approximation error:** How does the accuracy of the real-context predictor \(q_D\) affect the reliability of reverse KL?

**D. Model dependence:** Is reverse KL measuring properties of the synthetic dataset or properties of the TabFM's learned inductive biases?

**Deliverable:** A theoretical proposition, counterexample, or mathematical explanation supported by empirical findings.

**Completion check:** Can we explain when reverse KL is a useful diagnostic of synthetic-data predictive quality and when it is not?

---

# Code Organisation

Keep the project lightweight and reproducible.

Suggested structure:

```text
tabfm-utility/
├── config.py
├── data.py
├── models.py
├── metrics.py
├── experiment.py
├── analysis.ipynb
├── results/
├── README.md
└── pyproject.toml
```

Responsibilities:

- `config.py`: Experiment settings and random seeds.
- `data.py`: DGP and synthetic-data generation.
- `models.py`: TabPFN interface.
- `metrics.py`: KL divergence, log loss, Brier score, utility gap.
- `experiment.py`: Run experiments across corruption levels and seeds.
- `analysis.ipynb`: Plots and analysis.
- `results/`: Saved predictions, metrics, and experiment outputs.
- `README.md`: Setup, execution instructions, and research progress.

Start with the files already created in this Work session. Do not reorganise working code unnecessarily.

---

# Progress Tracking

Maintain a research progress file, preferably `PROGRESS.md`, containing:

1. Current phase and task.
2. Completed tasks.
3. Outstanding tasks.
4. Experiments executed.
5. Files and outputs created.
6. Key empirical observations.
7. Problems encountered and how they were resolved.
8. Theoretical questions motivated by the results.
9. Next actions.

Update this file whenever a meaningful milestone is completed.

Do not mark a task completed merely because code was written. Confirm that the relevant code executed successfully and that its output was inspected.

At each milestone, provide:

- **Completed:** What was actually done.
- **Results:** What was observed.
- **Interpretation:** What the results mean.
- **Next:** What should happen next.

---

# Immediate Instructions

First inspect what has already been completed in this Work session.

1. Identify the Python environment, installed TabPFN version, and existing project files.
2. Check which Phase 1 tasks have already been successfully completed.
3. Review the actual output of the initial TabPFN classification experiment.
4. If necessary, finish comparing context sizes 20, 50, and 100.
5. Explain the observed predicted probabilities and their relationship with the known DGP.
6. Update `PROGRESS.md`.
7. Only then proceed to Phase 2.

**Do not immediately run the entire pipeline.** Proceed incrementally, with interpretation and progress checks between phases.

The purpose is to carry out a rigorous research investigation while ensuring that I understand the TabFM methodology, the experimental design, and the theoretical questions that emerge from the results.

---

# Methodological amendment — 16 November 2026

This dated amendment reflects the user's clarified individual focus and takes precedence where the original next-step wording is narrower. The original supplied pipeline above remains preserved; completed results and historical metadata are not rewritten as if these additional tasks had already run.

## Primary aim

Compare predictive-distribution diagnostics as indicators of changes in specified downstream predictive risks, using TabPFN as a fixed probe. Raw TabPFN accuracy is a control/interpretation quantity, not the main benchmark objective. Seek empirical patterns that motivate mathematical explanations, not a universally best metric without a defined task. Controlled perturbations are mechanistic stress tests, not claimed models of typical patient-data accidents or real generator error frequencies.

## A. Specify targets and notation before ranking diagnostics

- [ ] A1. Use p(.|x) for original truth, F_x=q_D(.|x) for reference and G_x=q_Dprime(.|x) for candidate; f_x/g_x are their class-1 probabilities.
- [ ] A2. Declare evaluation risk R_log and scalar binary R_B on the ORIGINAL P_(X,Y). Define signed LOSS gap Delta=R(G)-R(F), positive for deterioration, and absolute gap |Delta| separately. If using higher-is-better utility U=-R, reverse the sign explicitly. Decision/cost utility is optional and requires a declared application.
- [ ] A3. Separate observed-label losses, known-truth conditional expected losses, truth regrets and forecast-to-forecast discrepancies. Every diagnostic compares outcome distributions at the same x then averages over original-population test inputs.
- [ ] A4. Keep numerical conventions fixed: natural logs, probability clipping, scalar versus vector Brier factors, JS versus sqrt(JS), normalized H versus H squared, and order of averaging/transformation. Update documentation and schemas before new calculation outputs.

## B. Compare diagnostics using completed predictions first

- [ ] B1. Reuse stored arrays from both completed corruption mechanisms. Add or verify candidate-to-reference KL, reference-to-candidate KL, JS divergence, scalar binary Brier-induced squared difference, TV and normalized Hellinger with explicitly recorded squared/distance forms.
- [ ] B2. Include binary unit-cost W1 only as a verified identity/control: W1=TV. Do not count it as independent evidence or apply transport to unmatched histograms of query probabilities. The vector squared difference equals twice the scalar binary Brier discrepancy. Meaningful distinct Wasserstein geometry is deferred to justified ordered/regression settings.
- [ ] B3. For each nonredundant diagnostic, compare with signed log/Brier loss gaps, absolute gaps and absolute truth regrets, keeping these targets separate. Plot paired seed-level cases, not only aggregated severity means. No new TabPFN inference is required for B1–B3.
- [ ] B4. Examine concentration/tails, reference-to-truth error, clean sampling variation and within-seed rank disagreements. A diagnostic that detects an imposed corruption need not correctly identify an unacceptable utility loss.
- [ ] B5. Treat metric-family/comparison selection as exploratory on current data. Choose a focused finding and evaluate it on fresh held-out seeds/intervention draws before a robustness claim. Computational cost comparisons are secondary unless runtime is a declared objective.

## C. Add controlled design checks after interpreting B

- [ ] C1. Reassign X1 as well as X2, using the existing synthetic bases, test sets, selected rows and saved permutation maps for a paired stronger/weaker-feature comparison. Keep the checkpoint, preprocessing settings and model seed fixed; reuse reference and clean predictions.
- [ ] C2. Compare with both information-restricted population benchmarks: E_Z sigma(2x1+Z) after X2 reassignment and E_Z sigma(2Z+x2) after X1 reassignment. These integrate the original DGP, do not set a feature to zero, and are distinct from both the full-information oracle and finite TabPFN forecasts.
- [ ] C3. Repeat selected permutation draws and additional independent clean contexts before attributing nonmonotone paths solely to diagnostic behaviour. Selected sets may be nested while assignments are not.
- [ ] C4. If findings depend strongly on the 2:1 coefficient design, use bounded sensitivity checks such as swapping coefficients or a symmetric rule. Add a simple conventional probe if investigating model dependence. These are later options, not permission to run a large sweep immediately.

## D. Define magnitude and uncertainty instead of inventing cutoffs

- [ ] D1. Report effect sizes relative to the oracle, an uninformative/base-rate forecast and clean-context variation. No universal KL/Delta threshold is presumed.
- [ ] D2. Distinguish conditional test-input Monte Carlo error from context/intervention sampling variation. Use paired per-input differences for a fixed-context target; use paired seed/intervention-level resampling for repeated-dataset targets. Retain all within-seed conditions together. Ten seeds have limited inferential precision.
- [ ] D3. Separate statistical evidence for a nonzero gap from a practically important change. Predeclare a defensible risk tolerance epsilon before confirmatory non-inferiority/equivalence/detection evaluation. For this toy problem, tolerance sweeps are exploratory unless application grounds justify a particular value.
- [ ] D4. If diagnostic thresholds are proposed, calibrate normal variation using repeated clean/identity controls and assess prediction of Delta>epsilon on separate data. Do not label every corrupted dataset a utility failure or every clean dataset an acceptable-risk negative without examining its actual loss gap.
- [ ] D5. Account for multiple diagnostics/severities and dependent pairs. Do not treat 250 paired comparisons sharing ten seeds as 250 independent repetitions. Document exploratory versus confirmatory stages.

## E. Theory and application connection

- [ ] E1. Use observed patterns to select a precise question. Starting identities: Delta_log=E_X KL(p||G)-E_X KL(p||F); Delta_B=E[(g-p)^2-(f-p)^2]. Neither generally equals E_X KL(G||F).
- [ ] E2. Analyse the role of reference error, small-probability assumptions, averaging and rare/subgroup errors. Distinguish ranking observations from guarantees such as small discrepancy controlling a bounded risk gap.
- [ ] E3. Include simple probability examples and known metric redundancies before claiming an empirical distinction is novel. If translating a bound into a diagnostic tolerance, state assumptions and conservatism.
- [ ] E4. Plan one realistic or learned-generator/application bridge once the diagnostic mechanism is understood. Link perturbations to loss of predictive dependencies or label quality without claiming they reproduce typical real-world errors. Keep claims restricted to the specified probe/task until broader validation exists.

## Immediate next action and execution boundary

Review the clarification in docs/DESIGN_AND_DIAGNOSTIC_QUESTIONS.md. The next computational milestone is A/B: a declared, nonredundant multi-diagnostic comparison of ALREADY SAVED predictions. No new model fitting, X1-shuffle study, generator training, threshold-validation experiment or broad sweep has been executed as part of this amendment. C–E remain planned and should proceed incrementally with interpretation and progress updates.

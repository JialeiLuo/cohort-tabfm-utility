# Cohort Project - Current Research Pipeline

Revised 16 November 2026 after checking the original five-page project brief and the executed code. This is the current plan. The previous supplied pipeline and its amendment are preserved in docs/PIPELINE_HISTORY_2026-11-16.md and Git history.

**Current position: Stage C, methodological review. Stages A/B are completed exploratory work. Stage D is proposed next, but no further diagnostic calculation, data generation or model inference should start until the user approves this plan.** Documentation checks and the requested private-repository update are allowed during this pause.

## Aim and scope

Investigate which predictive-distribution diagnostics are informative about changes in specified downstream predictive risks when reference and candidate datasets are supplied to a fixed TabFM. Reverse KL is central to the cohort question but is not assumed superior. TabPFN is the current fixed probe, not the object of an accuracy leaderboard.

The brief (pp. 3-4) explicitly invites comparison of reverse/forward KL, Jensen-Shannon, Brier and other diagnostics; different failure mechanisms; context-size/probe dependence; and connections to downstream utility. It describes these as examples, not prescribed subprojects. It does NOT mandate a particular loss, a 2:1 logistic DGP, our sample sizes, permutations, the green benchmark, or significance/acceptance cutoffs. Prefer small informative experiments; large model training is not required.

## Position and proposed milestones

| Stage | Purpose and deliverable | Status |
|---|---|---|
| A | Understand TabPFN context/query predictions, inspect probabilities and vary context size | Completed: installation and two-feature 20/50/100 context demonstration |
| B | Establish known-truth baseline and initial failure-mechanism outputs | Completed: 200-row contexts, 2,000 test rows, ten seeds; label flips and X2 reassignment |
| C | Review design, utility targets, meaning of perturbations and plots | **HERE: awaiting user review/approval; no new experiment** |
| D | Compare nonredundant diagnostics on already saved forecasts | Proposed immediate next milestone; no new TabPFN inference |
| E | Validate one selected pattern with reference-held-fixed repetition and paired X1/X2 controls | Planned; determine a small design after D |
| F | Add one distinct failure mode or bounded DGP/probe sensitivity test if justified | Optional, not a broad sweep |
| G | Explain one supported phenomenon mathematically | Planned; theory follows observations and declared targets |
| H | Write the individual contribution, limitations and optional application bridge for the cohort | Planned; real generator validation is optional and claim-dependent |

## A/B - What already exists and what it means

- [x] Fixed research environment/checkpoint documented in ENVIRONMENT.md and each experiment's metadata.
- [x] DGP X1,X2 iid N(0,1); Y|X ~ Bernoulli(sigma(2X1+X2)). The coefficients provide a transparent strong/weak-feature asymmetry, not an optimised or unique design.
- [x] Phase 2 reference baseline of 200 rows and 2,000 independent original-population test rows, with truth and both prediction columns saved.
- [x] Independent clean synthetic base contexts of size 200. Ten data seeds (42-51), common reference/test inputs within seed, fixed pretrained model/ensemble settings.
- [x] Six label-flip levels and six X2-reassignment selection fractions, complete contexts, masks/mappings, predictions and metrics saved.
- [x] Initial both-direction KL, JS, squared probability differences, log/Brier scores and signed/absolute risk gaps. These existing quantities should be reused, not needlessly recomputed as new inference.
- [x] Implementation checks and saved-array recomputation, plus inspected plots. These establish execution/bookkeeping consistency, not significance or generality.

Current data are controlled simulator outputs, not learned-generator or real-data validation. Each current seed has one reference, one clean synthetic base and one intervention draw per severity. Across-seed summaries mix variation in reference, candidate, test inputs and corruption. They are not a precise estimate of synthetic-generator variability conditional on one fixed reference.

## C - Review choices before continuing

- [x] Check the original brief directly; document requirements versus our choices in docs/BRIEF_AND_IMPLEMENTATION_AUDIT.md.
- [x] Explain the green benchmark's numerical quadrature, finite test averaging and the exact saved permutation construction.
- [x] Record additional possible failure modes without promising to run every one.
- [ ] User approves or adjusts this refined sequence.
- [ ] Agree the immediate evaluation targets: proposed primary expected log-loss risk and scalar binary Brier risk under original P_(X,Y), with observed-label versions and accuracy as supplementary outputs.

Other targets are allowed. An application-specific decision utility requires a declared action/cost model. If use U=-R, explicitly reverse the sign relative to our positive-is-worse loss gap. The current recommendation is to retain both proper-loss targets while comparing diagnostics, not silently choose a new utility after seeing which metric wins.

## D - Saved-prediction diagnostic comparison (next after approval)

- [ ] D1. Fix notation: true conditional p(.|x), reference F_x, candidate G_x, original-input weighting P_X. Distinguish signed risk gap Delta=R(G)-R(F), its magnitude |Delta|, and each predictor's regret relative to truth.
- [ ] D2. Inventory existing reverse/forward KL, JS and Brier-induced discrepancies; calculate TV and normalized Hellinger from the saved forecast arrays. Declare H versus H squared and JS versus its square root, natural logs, clipping, and scalar/vector Brier factors.
- [ ] D3. Verify known redundancies: binary unit-cost W1=TV; vector squared discrepancy=2 scalar binary Brier discrepancy. Report these identities rather than calling them independent diagnostic successes.
- [ ] D4. For each nonredundant diagnostic, plot against signed and absolute log/Brier risk gaps and examine reference error, subgroup/tail effects and within-seed ranking disagreements. Do not judge all diagnostics by one pooled correlation driven by severity.
- [ ] D5. Inspect one or two concrete empirical patterns and state what evidence would support or refute each. Mark selection on existing data as exploratory.

Deliverable: one interpretable comparison report/figure set, precise metric definitions and a small proposed validation design. No new TabPFN fitting is needed for D.

## E - Focused validation and controls

- [ ] E1. Keep a reference D and original evaluation inputs fixed while repeatedly sampling independent clean synthetic bases Dprime; optionally corrupt each base repeatedly. This addresses the brief's expectation over Dprime when only one real/reference D is available.
- [ ] E2. Distinguish conditional-on-D variation from variation across several references. Start with a small fixed-reference replication; expand outer references only if the question needs it. Do not select a large replication budget before the question is narrowed.
- [ ] E3. Reassign X1 using the same saved selected rows/permutation maps as X2, with the same contexts/tests/model. Compare stronger-feature and weaker-feature information loss while reusing controls.
- [ ] E4. Use the appropriate population-information benchmarks: E_Z sigma(2x1+Z) for retained X1, and E_Z sigma(2Z+x2) for retained X2. Do not confuse these with sigma evaluated at zero, full truth or a fitted TabPFN predictor.
- [ ] E5. Repeat selected permutation draws before attributing nonmonotone paths solely to diagnostics. Keep selected exploratory cases separate from fresh confirming data.

Deliverable: replicated evidence about the selected diagnostic phenomenon, with sampling sources separated. No E task is completed merely by planning it.

## F - Additional failure types, only if informative

Choose at most one initially; justify how it distinguishes a hypothesis not already addressed.

| Failure/contrast | Controlled construction | Main issue to examine |
|---|---|---|
| Missing input region/subgroup | Remove candidate context coverage in a region, preserving total context size; original test distribution unchanged | Overall averages can hide local predictive loss; report subgroup and overall risk |
| Missing conditional outcome mode or rare class | Undersample selected outcomes at fixed relevant inputs | Probability-tail/support sensitivity of the diagnostics |
| Broken nonlinear interaction | Preserve selected marginals but alter an interaction in an extended known DGP | Whether predictive dependencies invisible to simple marginals are detected |
| Covariate shift only | Change candidate P_X but retain P(Y|X) | Joint change need not be a predictive failure for an ideal conditional model; finite coverage matters |
| Spurious correlation | Introduce a nuisance/proxy relationship in candidate data absent in original evaluation data | Probe reliance and environment dependence |
| Measurement/coarsening error | Add feature noise, rounding, clipping or systematic distortion under a declared mechanism | Loss of feature information and changes in predictive relationships |
| Duplication/concentrated support | Repeat a small set of candidate rows while keeping nominal row count | Effective information versus nominal sample size |
| Negative control | Perturb a truly outcome-irrelevant added feature | Whether diagnostic changes reflect finite-probe sensitivity rather than lost task information |

Missing a region in the current unimodal Gaussian is not literally deleting a distributional mode; a mode-deletion study needs a suitable mixture/conditional distribution. Covariate shift, class imbalance or irrelevant changes are not automatically failures of predictive utility. Use declared original-task risk, not the corruption label, to decide.

Coefficient swaps/symmetric coefficients, one simple conventional probe, another TabFM or a regression/ordered-target extension are later alternatives, not requirements to run every axis. Distinct Wasserstein geometry may be informative in an ordered/regression extension. Keep scope compatible with the brief's small-experiment/time constraints.

## Cross-cutting inference and magnitude rule

Every result must distinguish effect size, uncertainty and practical importance. There is no universal cutoff such as Delta>0.01 means significant or KL<0.01 means acceptable. This does not prevent valid statistical inference after a target and sampling design are specified.

- State the loss, original evaluation distribution, units, signed/absolute target and reference benchmark.
- Report context/intervention variation separately from conditional test-input Monte Carlo error. Shared-seed conditions and ranking pairs are dependent.
- Ten outer seeds give limited precision. Do not treat 2,000 test rows or 250 reused comparisons as independent dataset replications.
- Statistical evidence for nonzero loss change is distinct from practical relevance. Lack of significance does not establish equivalence.
- An application-grounded loss tolerance epsilon must be justified before confirmatory acceptance/detection claims. In a toy study, tolerance sweeps are exploratory unless independently justified.
- Calibrate any proposed diagnostic threshold using appropriate repeated clean/identity controls, and validate prediction of unacceptable RISK change on separate draws. Do not assume imposed corruption is equivalent to utility failure.
- Mathematical ranges and conservative inequalities are reference points, not significance/acceptability thresholds.

## G/H - Theory, scope and final communication

- [ ] Derive an explanation/bound/counterexample from a selected empirical phenomenon. Start from exact log-loss/Brier identities; do not equate candidate/reference reverse KL with truth regret.
- [ ] State probability/support assumptions, reference error, input weighting and which risk the claim controls. Distinguish a ranking observation from a small-divergence guarantee.
- [ ] Decide whether a realistic or learned-generator bridge is necessary for the intended claim. A controlled methodological contribution is within the brief; practical application claims need relevant validation.
- [ ] Write the individual contribution and limitations, coordinate with the cohort, and retain reproducible code, version records and outputs. The cohort brief calls for a collaborative report/presentation; this is not a requirement to create a standalone full paper now.

## Repository cadence and approval boundary

Push one substantial verified experiment/analysis milestone or coherent explanation/planning batch, with code/results/versions/progress together, and notify the user after every push. Preserve old results and model settings. Current status is REVIEW ONLY: wait for the user to approve this plan before Stage D calculations or new model runs. Do not launch the rest of the pipeline automatically.

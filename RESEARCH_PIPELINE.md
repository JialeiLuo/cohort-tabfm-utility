# Research Pipeline - Comparing Predictive Diagnostics

Revised 16 November 2026. This is the canonical current plan. The previous plan is retained in docs/archive/pipeline_2026-11-16_before_metric_focus.md; older supplied instructions remain in docs/PIPELINE_HISTORY_2026-11-16.md and Git history. Completed data and result records are unchanged.

**Current position: Stage D first presentation milestone COMPLETE. The user authorised a presentable diagnostic comparison on saved predictions and deferred mathematical explanation. Review the figure pack before deciding further work; no new model runs are authorised by this milestone.**

## 1. Individual research focus

**When do different predictive diagnostics agree or disagree about replacing a reference dataset by synthetic data, and which differences are informative about downstream predictive risk?**

The contribution should explain diagnostic behaviour, not simply implement a list of metrics or establish that strong corruption worsens forecasts. TabPFN is one fixed predictive probe. Raw TabPFN accuracy, a large implementation framework and the number of runs are not the primary research endpoints.

The cohort brief explicitly permits alternative diagnostics, controlled failure types and downstream-utility investigations. A focused methodological comparison is consistent with it. The proposed boundary is a classification-focused study of diagnostic-dependent assessments, their relationship with known-truth proper risks and the role of reference error. Do not claim exclusive ownership or novelty merely because another study uses a different title: several diagnostics and reference-error observations already exist in cohort work. Coordinate the question/claim boundary before presenting a unique contribution. No shared repository is modified by this plan.

## 2. Scope and completion standard

Initial scope: one known binary DGP, existing label-noise/X2-shuffle forecasts, one fixed TabPFN and six nonredundant diagnostic forms. Seek one or two understandable, replicated patterns and a mathematical explanation. A useful result can be a conditional distinction or explained agreement; do not force metrics to disagree or announce a universal winner.

A substantial contribution would contain: precise targets/conventions; a reproducible diagnostic comparison; a concrete phenomenon with appropriate replication; and an explanation, proposition or counterexample with explicit assumptions. Merely computing more named columns is insufficient. A full classification-versus-regression/TSTR benchmark, broad generator suite or many TabFMs is outside the initial scope.

## 3. Map and current position

| Stage | Deliverable | Status |
|---|---|---|
| A. Learn the probe | Context/query explanation, probability inspection, context-size demonstration | Completed |
| B. Build an exploratory testbed | Known truth, matched contexts, two corruption mechanisms, saved forecasts | Completed |
| C. Define the comparison | Review question, diagnostics, risk targets, conventions and scope | Approved for the initial saved-prediction figure comparison |
| D. Diagnostic comparison on saved predictions | Metric definitions, paired comparisons, plots and presentation notes | First presentation pass complete: four PNG/SVG figure sets and full tables |
| E. Focused replication and design controls | Confirm one selected phenomenon with separated randomness/reference effects | Planned, after D |
| F. Mathematical explanation | Explain the phenomenon and identify its assumptions/limits | Deferred by the user; not needed to finish the current figure milestone |
| G. One justified scope check | Add a distinct failure, DGP/probe or outcome geometry only if needed | Optional, not a broad sweep |
| H. Individual contribution/write-up | Defensible findings, reproducibility, limitations and cohort integration | Planned |

## 4. Completed inputs - do not redo

- [x] Two-feature DGP: X1,X2 iid N(0,1), Y|X ~ Bernoulli(sigma(2X1+X2)). This is a transparent strong/weak-feature starting design, not an optimal or realistic universal law.
- [x] 200-row reference and independent 200-row clean synthetic contexts, 2,000 independent original-population test rows per data seed.
- [x] Ten data seeds 42-51, fixed model seed 42, explicit V2 checkpoint, TabPFN package 6.4.1, two estimators and four CPU threads. Versions and checkpoint hashes are recorded.
- [x] Label flipping at 0/0.05/0.10/0.20/0.30/0.50.
- [x] X2 reassignment at selected-row fractions 0/0.10/0.25/0.50/0.75/1, preserving labels and all individual feature value collections. Selected sets are nested but assignments are redrawn.
- [x] Full context/query/truth/probability arrays and actual corruption masks/maps saved. Zero-corruption synthetic and reference controls are distinct.
- [x] Existing both-direction KL, JS, squared probability difference, proper scores and signed/absolute loss gaps. Inventory and reuse them before adding calculations.
- [x] Implementation checks, saved-array recomputation and inspected plots. These establish execution consistency, not scientific significance or generality.

The testbed is controlled oracle-DGP synthesis, not a trained synthetic generator or real-world application validation. Current outer seeds change reference, synthetic base, test inputs and corruption together. Conditional synthetic-sampling variation with one fixed reference remains a separate planned validation dimension.

## 5. C - Declare diagnostics and evaluation targets

At each input x, let P_x=p(.|x) be truth, F_x=q_D(.|x) the reference forecast and G_x=q_Dprime(.|x) the candidate. For binary outcomes use f=F_x(1), g=G_x(1). Each discrepancy compares aligned outcome distributions at the SAME input before averaging over original test-input law P_X.

| Diagnostic | Primary convention | Interpretation/necessary check |
|---|---|---|
| Candidate-to-reference KL | E_X KL(G_x to F_x) | Candidate-weighted discrepancy; project reverse-KL direction |
| Reference-to-candidate KL | E_X KL(F_x to G_x) | Reference-weighted discrepancy; project forward-KL direction |
| Jensen-Shannon | E_X JS(F_x,G_x), divergence, natural logs | Symmetric bounded discrepancy, not square-root distance |
| Brier-induced discrepancy | E_X (g-f)^2, scalar binary convention | Reference-induced regret, not observed-outcome Brier or signed truth-risk gap |
| Total variation | E_X abs(g-f) | Absolute probability discrepancy |
| Normalized Hellinger | E_X sqrt(1-sum_y sqrt(F_x(y)G_x(y))) | Primary form is distance; squared form is a labelled secondary representation |
| Wasserstein-1 | Outcome support {0,1}, ground cost 1 | Exactly TV here; verify identity but do not count as independent evidence |

Vector squared probability distance is twice scalar binary Brier discrepancy. JS versus sqrt(JS), H versus H squared, and averaging before/after transformations are not interchangeable. Some pointwise monotone transformations can produce different rankings after averaging; exact constant factors and binary W1=TV cannot.

Proposed primary evaluation targets (not requirements imposed by the brief): original-population expected log loss and scalar binary expected Brier risk. Evaluate them SEPARATELY, with observed-label versions and accuracy supplementary. An application-specific decision/cost utility is a later declared alternative, not a post-hoc way to favour one diagnostic.

For each loss retain three views:

1. **Signed loss change:** Delta_l=R_l(G)-R_l(F), positive means deterioration, negative improvement.
2. **Magnitude of loss change:** abs(Delta_l), an unsigned fidelity/utility-change target.
3. **Absolute truth error:** R_l(G)-R_l(P), with reference truth error R_l(F)-R_l(P) recorded separately.

A nonnegative discrepancy has no intrinsic sign of improvement. Imperfect monotone ranking of signed Delta is not automatically failure as an unsigned fidelity measure. Decide which target a claim addresses before judging performance. If U=-R denotes higher-is-better utility, its difference is -Delta.

Known identities are interpretation anchors, not empirical discoveries: if F=P, forward reference-to-candidate KL equals candidate log-loss regret, and scalar Brier discrepancy equals candidate Brier regret. A metric matching its own induced score under a perfect reference is not proof of universal superiority. For imperfect F, signed risk changes also depend on reference error.

No universal significance/acceptance threshold is presumed. Retain natural logs, a declared numerical-floor policy and exact class/query alignment. Do not silently mix historical clipped versus raw arrays; preserve original results and label any alternative numerical convention.

- [x] Definitions, scope and proposed targets written in this plan.
- [x] User authorised the first presentation-focused diagnostic comparison; mathematical explanation deferred.

## 6. D - First substantial milestone: saved-prediction comparison

- [ ] D1. Inventory the two completed experiments and verify array/class/query alignment and existing score conventions. Reuse baseline probabilities and already valid metrics; no neural inference or new contexts.
- [ ] D2. Add missing TV/Hellinger and verify all primary diagnostic formulas. Check identity controls, binary W1=TV and scalar/vector Brier factors; store both per-query values and query means with explicit conventions.
- [ ] D3. Build an assessment matrix: each nonredundant diagnostic against signed and absolute log/Brier gaps, plus candidate/reference truth regrets. Keep targets separate; no composite score chosen after results.
- [ ] D4. Plot paired seed-level relationships and metric rankings. Stratify by mechanism/severity and inspect within-seed cases; do not rely on one pooled correlation dominated by the severity ladder.
- [ ] D5. Examine where differences arise: many small versus a few large errors, probability tails/support, input regions, reference accuracy and candidate improvements. Average input weighting is fixed and explicitly stated.
- [ ] D6. Select at most two candidate phenomena. Agreement is also a valid observation; if all metrics behave alike, explain algebraic/experimental reasons and identify a useful distinguishing test rather than manufacturing a reversal.

Deliverables: one metric-definition table, one nonredundant comparison report/figure set, a few interpretable examples and a proposed fixed validation protocol. Any inspected pattern is exploratory on the current data. No calibrated diagnostic ranking or threshold is claimed from this step alone.

## 7. E - Focused replication and controls

Choose the smallest design that could support or refute the selected D phenomenon. Specify the replication budget and stopping rule before new runs; do not stop when significance appears.

- [ ] E1. Repeat synthetic bases conditional on fixed reference D and original evaluation inputs. This separates the brief's expectation over Dprime from variation across references. Add outer-reference repetitions separately if required by the question.
- [ ] E2. Repeat selected corruption/permutation draws rather than attributing every severity wiggle to a diagnostic. Reuse unmodified reference and clean controls wherever the design permits.
- [ ] E3. Add the paired stronger/weaker-feature control when relevant: reassign X1 with the same selected rows/maps as X2, same datasets/tests/probe. Use retained-X1 and retained-X2 population benchmarks, integrating the original rule rather than setting a feature to zero.
- [ ] E4. Evaluate selected statements on fresh draws, separating exploratory case selection from confirmation. Analyse at the paired seed/reference/intervention level appropriate to the claim.

Deliverable: a replicated, narrowly worded observation and its uncertainty/limitations. X1 reassignment and nested reference-held-fixed repeats are planned controls, not completed experiments.

## 8. F - Mathematical explanation guided by observations

- [ ] Derive or construct an explanation for a selected empirical pattern: reference error, tail weighting, aggregation, support or outcome geometry.
- [ ] Use exact identities as anchors: Delta_log=E_X KL(P_x to G_x)-E_X KL(P_x to F_x); Delta_B=E[(g-p)^2-(f-p)^2]. These are not generally E_X KL(G_x to F_x).
- [ ] State assumptions: probability floors/support bounds, original-input weighting, reference quality, boundedness of loss, context sampling and fixed-probe dependence.
- [ ] Distinguish ranking, detection of unacceptable deterioration and a bound controlling magnitude of risk change. A rank inversion is not automatically a counterexample to every small-discrepancy guarantee.
- [ ] Compare the explanation with E outcomes and report exceptions. Proof assumptions and limitations must be understandable enough for the user to defend.

Deliverable: one explanation, proposition, bound or counterexample with a targeted empirical illustration. A complete general theory of all metrics is not required.

## 9. G - One extension only if the question needs it

Options include missing input-region coverage, rare-outcome/conditional-mode loss, broken nonlinear interactions, spurious correlations, feature measurement/coarsening errors, duplication, or a covariate-shift/irrelevant-feature negative control. Not every distributional change is a predictive failure. Missing a Gaussian region is not literally deleting a distributional mode.

Choose at most one initially and explain what hypothesis it distinguishes. Coefficient swaps or a symmetric DGP can check the arbitrary 2:1 asymmetry; one simple conventional probe can test probe dependence. A regression/ordered-target experiment may make Wasserstein geometry nonredundant but is not added merely to lengthen the metric list. Another TabFM or learned generator is optional and claim-dependent, not required before the primary comparison is understood.

Deliverable: a bounded sensitivity/application check, or a documented reason not to expand.

## 10. Cross-cutting magnitude and inference rules

- Always distinguish effect size, statistical uncertainty and practical relevance. Mathematical ranges are not significance thresholds; there is no universal KL<0.01 or Delta>0.01 rule.
- State the sampling target. Per-input paired resampling assesses conditional test-input Monte Carlo uncertainty for fixed contexts; seed/reference/intervention replication addresses newly sampled context behaviour. Expected-Y scoring reduces label noise but does not remove input/context uncertainty.
- Shared-seed conditions and ranking pairs are dependent. Ten seeds, 2,000 queries and 250 overlapping pairs are not interchangeable replication counts.
- Report effect sizes against oracle, uninformative/base-rate and independent-clean controls. A clean context is not automatically an acceptable-risk negative, nor is a corrupted context automatically an unacceptable utility failure.
- Choose an application-grounded risk tolerance epsilon BEFORE confirmatory acceptance/detection claims. Toy tolerance sweeps remain exploratory unless justified independently. Lack of statistical significance is not equivalence.
- Any metric threshold must be calibrated and validated on separate appropriate draws. Use clean/identity variability, but evaluate prediction of declared risk change, not just known corruption presence.
- Confidence intervals for selected comparisons and multiple exploratory endpoints need explicit interpretation. Do not present pointwise intervals or unadjusted many-metric searches as a universal conclusion.

## 11. H - Contribution and communication

- [ ] Produce a clear individual question, metric conventions, controlled results, a supported distinction/agreement, explanation and limitations.
- [ ] Tie the contribution to the cohort without duplicating a generic classification/regression or generator benchmark. Implementing a shared metric or rediscovering reference imperfection alone is not sufficient novelty.
- [ ] Explain what is task/probe-specific and what follows mathematically. An application bridge is useful when claiming practical validity; the brief also allows a controlled methodological contribution.
- [ ] Prepare an understandable presentation and coordinate the report contribution. The user should be able to explain each dataset, axis and claim before additional expansion.

## 12. Execution and repository rule

Current activity is planning/review only. This revision does not authorise Stage D execution or later model runs. Resume incrementally when the user approves or asks to continue. At each substantial milestone save code/results/interpretation, refresh relevant version records, update PROGRESS.md, push once to the PRIVATE repository, verify privacy and remote commit, and notify the user. Do not change the cohort's shared repository without explicit instructions.

## Presentation-first milestone - 16 November 2026

The user authorised a first presentable comparison and explicitly deferred mathematical explanation. Completed: alignment and formula/identity audit, six nonredundant diagnostics plus binary W1 identity control on 110 existing contexts, signed/absolute log/Brier risk targets, four inspected PNG/SVG figure pairs, within-seed descriptive rank summaries, captions and speaking notes. No new model fitting or data generation ran. See outputs/diagnostic-comparison-2026-11-16/README.md. The figure pack is sufficient for this requested milestone; detailed tail/reference-case work, fresh replication and mathematical explanation are not prerequisites for delivery and remain future work.

The earlier checklist describes the fuller investigation; not every exploratory/theoretical question is completed by producing these figures. The next activity is reviewing/presenting these outputs, not automatically launching Stages E/F. The old planning-review gate has been superseded by this explicit user authorisation for the completed Stage D presentation pass.

### Presentation file delivered — 17 November 2026

Stage D now includes an editable 16-slide PowerPoint and speaker notes: presentations/2026-11-17/. Presentation preparation is complete; user understanding/rehearsal has not been assessed. No new model runs, replication or mathematical work was launched.

### Results-format revision — 17 November 2026

Current presentation is presentations/2026-11-17/results-focused/predictive_diagnostics_results.pptx: 9 main slides and3 backup, emphasizing side-by-side empirical evidence in the cohort results format. This is an improved presentation of Stage D, not an additional experiment or theoretical result.

### LaTeX results report — 17 November 2026

The requested current output is the four-page PDF and source in reports/2026-11-17/diagnostic-comparison/. Slide decks are optional historical artifacts. Stage D results remain unchanged; further model runs, inference and mathematical work remain deferred.

### Specific next-stage plan — 17 November 2026

Planning revision, not execution authorization. The live LaTeX report now includes a planned-next-analyses section.

1. Use existing forecasts: report agreement separately within each mechanism and the mixed pool. Inspect clean plus two mildest positive levels per mechanism, recognizing that correlations across three candidates are coarse; use paired ordering errors and risk differences as well. Define a few primary diagnostic contrasts before formal tests. Estimate paired differences between within-seed correlations using whole-seed-block bootstrap intervals, preserving every candidate and metric within each resampled seed. Ten blocks may give unstable intervals; shared points are not independent replicates. Existing-data comparisons are exploratory; lack of significance is not equivalence.
2. Find one empirical pattern via rank disagreements, similar-discrepancy/different-risk pairs, reference-confidence/reference-error strata and influential query contributions. Form one narrow conjecture and then seek an identity, approximation, bound or counterexample, with fresh-data confirmation for selected findings.
3. Add one targeted corruption motivated by that pattern: e.g. additive feature measurement noise or under-representation of an input region, controlling context size and retaining the original test population. This tests evaluator differences, not a generic failure catalogue.
4. Consider known-Gaussian regression with separate mean/variance distortions if it resolves a distinct question. Separate MSE utility from probabilistic scoring, audit distribution integration/tails, and exploit outcome geometry beyond binary W1=TV. Avoid a generic classification-versus-regression superiority study.

Immediate deliverable is the statistical comparison and a selected pattern. No new calculations, inference, replication or theoretical result was produced by this revision. Primary comparisons should be declared before formal testing; current exploratory plots cannot be treated as prospectively registered evidence.

### User-final PDF —17 November2026

The authoritative report is the user-provided five-page PDF at reports/2026-11-17/diagnostic-comparison/predictive_diagnostics_results.pdf. Final Overleaf sources have not been supplied; retained local TeX/ZIP are earlier drafts. This delivery changes no experiment results or execution authorization.

# Historical research log

This preserves the previous detailed progress record. Status statements below describe their dated milestones and may be superseded. See ../PROGRESS.md for the current checklist.

# Cohort Project — Research Progress

Updated: 16 November 2026 (Europe/London).

## Current phase and governing instructions

Phase 3 label-noise milestone (tasks 3.1–3.6) is executed across ten seeds, verified from saved predictions and visually inspected. Task 3.7, a second corruption mechanism, remains open. Next execution milestone: paired label permutation on the same independent synthetic contexts. Independent user understanding is not assumed from automated execution.

The user's full supplied checklist is preserved in RESEARCH_PIPELINE.md. It supersedes the provisional continuation reconstructed earlier from incomplete chat references. This PROGRESS.md records verified work and is the current status record; the supplied checklist is preserved verbatim.

## Phase 1 checklist

- [x] 1.1 Basic TabPFN usage reviewed; labelled context versus query/test inputs explained. See outputs/phase1-context-sizes-2026-11-16/EXPLANATION.md.
- [x] 1.2 Existing Python environments installed and executed successfully; no reinstallation performed.
- [x] 1.3 Binary classification with two Gaussian features executed using the specified logistic DGP.
- [x] 1.4 predict_proba arrays, class ordering, normalisation and actual query examples inspected.
- [x] 1.5 Probabilities compared with the known true conditional; both KL directions and proper losses saved.
- [x] 1.6 Nested context sizes 20/50/100 compared on identical independent test inputs.
- [x] 1.7 Standard inference fit() versus task-specific training explained; loaded neural state hashes verified identical across sizes and unchanged by prediction.
- [ ] Completion check: user can independently supply context/query arrays and explain their meaning. Not assumed complete from automated execution.

## Environment and version decision

Research environment: work/tabpfn-py312/bin/python (a Desktop-accessible symlink to the original isolated environment). Python 3.12.14; TabPFN package 6.4.1; PyTorch 2.2.2; NumPy 1.26.4; SciPy 1.14.1; scikit-learn 1.6.1. Explicit V2 checkpoint: work/model-cache/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt, SHA256 cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49. Use this combination consistently for continuing research unless a separate version comparison is deliberately designed.

Separate installation example: cohort-tabpfn/.venv/bin/python; Python 3.12.12; TabPFN 2.0.9; a different V2 checkpoint. This remains available, but its Iris results are not pooled with research results. Package and model version numbers are different concepts.

## Experiments already executed

1. Original one-dimensional pilot (19 October): outputs/tabpfn_pilot.py and outputs/pilot_results.csv. Logistic sigmoid(2x); 256-row contexts; 512 test rows; reference, independent clean, copied-reference label noise at 10%/30%. One seed.
2. Iris installation example (16 November): cohort-tabpfn/toy_classification.py; 105/45 split; 43/45 correct, log loss 0.08558. Multiclass installation check, not the requested binary known-truth baseline.
3. Repeated exploratory one-dimensional study (16 November): outputs/utility_study.py and outputs/utility-study-2026-11-16/. Ten data seeds, original research environment, 10%/30%/50% copied-reference noise, oracle and constant controls; all results inspected. Seed-42 metrics reproduced earlier output within about 1e-6. This study was run before the full pipeline became available. It is not the prescribed independent-synthetic-context design.
4. Phase 1 context-size study (16 November): outputs/phase1_context_sizes.py and outputs/phase1-context-sizes-2026-11-16/. Two independent Gaussian features; sigmoid(2X1+X2); context sizes 20/50/100; 512 common test rows; one context draw; no corruption. Saved data/probabilities, metrics, examples, plot, version/checkpoint metadata and execution log. Output and figure inspected before marking completed.

## Phase 1 results and interpretation

| Context rows | Observed accuracy | Expected log loss | Expected binary Brier | Mean KL(truth || model) |
|---|---:|---:|---:|---:|
| 20 | 70.12% | 0.64163 | 0.21773 | 0.20162 |
| 50 | 75.98% | 0.48459 | 0.15855 | 0.04458 |
| 100 | 80.08% | 0.44904 | 0.14558 | 0.00903 |

Oracle expected log loss: 0.44001. Oracle expected binary Brier: 0.14278. Expected loss averages Y analytically conditional on sampled test X; it is not an exact population integral over X. In this draw, larger contexts improve average probability forecasts substantially. At (-1,0), true probability is 0.1192; predictions at n=20/50/100 are 0.5182/0.2183/0.1234. More data does not improve every query: (1,0) is a counterexample between 50 and 100 rows. One draw does not establish a general monotonic trend.

## Outstanding tasks by phase

- Phase 2: complete (2.1–2.7). The prescribed 200-row reference and independent 2,000-row test baseline ran successfully; saved arrays, scores, both KL directions and probability plot were inspected. See outputs/phase2-baseline-2026-11-16/REPORT.md.
- Phase 3: tasks 3.1–3.6 complete for the exact independent 200-row synthetic-base design and all six flip levels across ten seeds; outputs inspected. Task 3.7 remains: execute and inspect a second mechanism. Earlier copied-reference exploratory corruptions remain separate.
- Phase 4: log/Brier/accuracy scores, signed/absolute reference utility gaps, gaps versus clean synthetic, both KL directions, JS, truth comparisons, severity plots and diagnostic-versus-utility plots are implemented and inspected for label noise. The multi-mechanism comparison remains pending; no calibrated reliability claim is complete.
- Phase 5: investigate cross-mechanism patterns and context-size effects across seeds; no universal small/large threshold or general reliability claim has been established. A second TabFM is optional and has not been installed.
- Phase 6: log-score/KL and binary-Brier identities have been explained and numerically checked in exploratory work. Sufficient conditions, a completed theoretical result and comparison with prescribed experiments remain open.

## Research observations retained from exploratory work

Across ten one-dimensional data seeds, independent clean context improved expected log loss relative to reference in 6/10 runs while disagreeing with it. Expected log loss was monotone over reference/10%/30%/50% noise in 9/10 runs. Accuracy changed much less than probability scores at 30% corruption. At seed 43, 10% corrupted context improved expected log loss over the finite reference. These observations motivate questions; they are not confirmed findings for the newly specified DGP/design.

## Problems and resolutions

- Original ChatGPT assistant messages exposed only reference placeholders. Earlier pipeline reconstruction was provisional; the pasted full instructions now govern the work. The proposed missing-region experiment is deferred, not silently treated as the next phase.
- Two functioning package/checkpoint combinations existed. Their identity and different purposes are documented; research continuation uses the original 6.4.1/V2 setup without reinstalling anything.
- Context-size comparison was missing; it is now executed and inspected. Prior experiments were not rerun unnecessarily or overwritten.
- Desktop writes require environment approval; new artifacts were saved within the authorised Cohort Project folder. No synced sources were edited.
- No model-access or network downloads were required for this milestone; the checkpoint was already present.

## Theoretical questions motivated by observed results

1. How much diagnostic reliability depends on the truth error of q_D: even uncorrupted small contexts can give poor probability forecasts.
2. Why accuracy can hide probability errors: a decision uses the side of 0.5, while proper losses assess the full forecast probability.
3. How to distinguish context-sampling variation from corruption: independent clean synthetic baseline plus paired corruption levels, with a common original-population test set and fixed neural weights.

## Next actions

Next is Phase 3 task 3.7: a controlled label-permutation mechanism that breaks predictive dependencies while preserving synthetic feature rows and label counts. Reuse saved Phase 3 synthetic contexts, original-population test arrays, clean synthetic predictions and reference predictions for all ten seeds; do not refit those controls. Define the permutation protocol and RNG independently of the completed label-flip draws, and report actual changed-label fractions. Inspect the second mechanism before beginning cross-mechanism Phase 4/5 conclusions. Keep model/environment fixed and refresh version records before new inference. Do not launch all remaining phases as one batch.

## Milestone log

- 16 November 2026: inspected earlier installation and exploratory experiments; saved full supplied pipeline; executed missing two-feature 20/50/100 context comparison; verified probabilities and frozen neural state; inspected scores and plot; wrote EXPLANATION.md and this progress record. Next: Phase 2 baseline after the Phase 1 progress check.

## Phase 2 checklist and inspected results

- [x] 2.1 Two-feature DGP implemented/reused.
- [x] 2.2 200-row reference context generated and saved.
- [x] 2.3 Independent original-population test set with 2,000 rows generated and saved.
- [x] 2.4 True conditional probabilities computed and saved.
- [x] 2.5 Fixed TabPFN reference predictions executed and saved.
- [x] 2.6 Log loss and scalar binary Brier computed, including conditionally expected scores and oracle/constant benchmarks.
- [x] 2.7 Both reference/truth KL directions computed and inspected.
- [x] Completion check: reference error before corruption is quantified; no universal pass/fail threshold is asserted.

Reference accuracy: 78.30%. Observed log loss: 0.44193. Expected log loss: 0.44182 versus oracle 0.42774 and constant 0.69315. Expected binary Brier: 0.14358 versus oracle 0.13842 and constant 0.25. Mean_X KL(p||q_D)=0.01408 equals expected excess log loss; mean_X KL(q_D||p)=0.01363 is a separate quantity. Mean absolute class-1 probability error is 0.04350. The average reference forecast is informative but not exact; individual prediction errors remain. One context seed does not establish reliability or a passing tolerance.

Experiment 5: outputs/phase2_baseline.py; results in outputs/phase2-baseline-2026-11-16/. Complete reference/test CSVs, NPZ arrays, metrics, metadata, verification, plot, report and execution log were saved. Model parameters match Phase 1 and were unchanged by inference. Output shapes, probability normalisation, saved-array score recomputation and proper-score identities passed. This is a fresh reference/test draw, so it is not an additional point on the nested Phase 1 size comparison.

Phase 2 interpretation: KL(q_D||q_D)=0 despite nonzero truth error. Future reference disagreement must therefore be evaluated alongside signed true-utility gaps and clean-synthetic sampling variation. The baseline supplies the quantities needed to do that, but no candidate-context reliability conclusion is possible yet.

Milestone log — 16 November 2026: user requested continuation; completed only Phase 2, inspected results and plot, updated this record. No new package installation, model download or access credentials were required. Phase 3 remains pending.

## Private GitHub archive instruction — 16 November 2026

The user requested a private GitHub repository with updates after each work milestone. Git history, excludes, a privacy-verifying sync helper and persistent AGENTS.md instructions are configured. Repository https://github.com/JialeiLuo/cohort-tabfm-utility was created and verified private before the initial upload. Initial upload succeeded: GitHub privacy was rechecked, remote main matched local commit c9f4976bb01910c6c1d3b7ae2ae2d7127ac01272, and the working tree was clean. Dependencies and downloaded model weights stay local; all research outputs and reproducibility records are included. See GITHUB_SYNC.md.

GitHub publication milestone: repository [JialeiLuo/cohort-tabfm-utility](https://github.com/JialeiLuo/cohort-tabfm-utility); persistent instruction to update after each completed research milestone is in AGENTS.md. The setup includes code, notes, results/data, figures, pipeline, progress and the project brief. Environments, caches and downloaded weights are excluded and reproducibility versions/hashes are retained.

Private archive verification: initial publication completed on 16 November 2026. All 68 initial research files plus repository configuration were uploaded. Subsequent work milestones must use the privacy-verifying sync procedure.

## Version-record milestone — 16 November 2026

The user requested an explicit GitHub record of Python/TabPFN/etc. Both installed environments were inspected live. Added ENVIRONMENT.md, environments/versions.json, two full dependency snapshots and scripts/record_versions.py. The record distinguishes active research (Python 3.12.14, TabPFN 6.4.1, PyTorch 2.2.2) from the separate Iris example (Python 3.12.12, TabPFN 2.0.9). Exact checkpoint hashes and platform details are included. Persistent instructions now require refreshing version records before new experiments and pushing them with each milestone. No package or model was changed.

## Phase 3 label-noise milestone — 16 November 2026

Completed and inspected: 3.1–3.6. Independent reference and synthetic contexts each contain 200 rows, with 2,000 original-population test rows per seed. DGP is the prescribed two-feature sigmoid(2X1+X2). Data seeds 42–51, fixed model seed 42, explicit original V2 checkpoint, two estimators, four CPU threads. All six synthetic label-flip levels were run on shared synthetic base rows with nested masks. The seed-42 reference was loaded from Phase 2 after exact array checks; nine other references and 60 synthetic contexts required 69 new inference wrappers. Neural parameters stayed fixed; preprocessing may depend on context.

Before expansion the seed-42 output was inspected: clean synthetic expected-loss gap +0.00852 and reverse KL 0.03010; at 30% nominal flips the total loss gap +0.10791 decomposes into +0.00852 clean-sampling gap and +0.09939 additional corruption effect.

Across ten seeds, expected log-loss gaps versus real reference were -0.00372, +0.00318, +0.02022, +0.06725, +0.13853, +0.24597 at flip probabilities 0/0.05/0.10/0.20/0.30/0.50. Corresponding mean reverse KL values were 0.02803, 0.03569, 0.05725, 0.13829, 0.25301, 0.42917. Full sample SDs and ranges are in summary.csv. Means are descriptive; clean synthetic was better in only 4/10 runs despite its slightly negative mean gap, so this is not evidence of a superior generator.

Reverse KL was nondecreasing through all six severity levels in 7/10 seeds; expected log loss in 6/10. At 5% flips, 4/10 runs improved expected loss versus their own clean synthetic context; at 10% flips, 1/10 did. No threshold, universal diagnostic reliability or significance claim is justified by this experiment alone. Large mean changes at high severity coexist with nonmonotone finite-context paths.

All 90 seed/condition metric rows were recomputed from saved arrays. Class ordering, shape, normalisation, neural-state hashes, reconstructed nested flip masks, proper-score identities, KL calculations and signed-gap decompositions passed. Two figures were visually inspected. Version records were refreshed before inference and a full snapshot saved with the experiment; no package or checkpoint changed.

Files: outputs/phase3_label_noise.py; outputs/phase3_label_noise_analysis.py; outputs/phase3-label-noise-2026-11-16/ contains per-seed context/test/prediction arrays, masks, scores and metadata plus combined per_seed_results.csv, summary.csv, findings.json, verification.json, REPORT.md and plots. The plots compare utility versus reverse KL and both against corruption severity. Work is published via the privacy-verifying repository sync procedure.

Phase 3 is not yet fully complete: task 3.7 (second corruption mechanism) remains pending. Phase 4 metrics are available for this first mechanism to support interpretation; cross-mechanism conclusions remain open. Next: paired label permutation, retaining the completed controls and tests.


## Second-mechanism and repository-maintenance milestone — 16 November 2026

The user selected substantial milestone pushes and requested a notification after every GitHub update. The next intended label-permutation experiment was refined before inference: shuffle only X2, because full label shuffling would substantially overlap with the existing binary label-noise intervention. This preserves all single-column marginals and exact label counts while selectively damaging predictive dependencies and retaining X1 signal.

Phase 3 task 3.7 completed for ten data seeds, six selected-row fractions 0/0.10/0.25/0.50/0.75/1. All existing reference and clean synthetic probabilities were reused; 50 new nonzero-shuffle contexts were evaluated. Seed 42 was inspected before expansion. Versions/checkpoint stayed fixed, the environment record was refreshed, 60 rows were recomputed from saved data, source arrays and permutation invariants verified, and the final plot visually inspected.

Mean expected log loss moved from 0.44430 (clean synthetic) to 0.51200 (full X2 shuffle), with accuracy 0.79125 to 0.74605. Full-shuffle mean signed loss gap vs reference was +0.06398 and reverse KL 0.08282. The X1-only population probability benchmark averaged expected log loss 0.49620; its numerical quadrature convergence was checked. This supports an information-loss interpretation, without implying finite TabPFN outputs equal that ideal population conditional.

Selected row subsets were nested, but within-subset permutations were redrawn at every severity. Severity paths therefore include reassignment randomness: nonmonotone paths cannot be attributed solely to the diagnostic. Repeat selected permutations before drawing a stronger monotonicity conclusion.

Initial two-mechanism comparison retained ten shared clean controls only once, giving 110 unique seed/condition points. Among a fixed grid of 250 within-seed cross-mechanism pairs, 21 reverse-KL rankings differed from signed log-loss-gap rankings and 28 from absolute-gap rankings. These pairs share seeds and controls, so the counts are exploratory and dependent, not independent trials or significance levels.

Repository maintenance: rewrote README as a navigation page, created EXPERIMENTS.md and outputs/README.md indexes, archived the prior detailed log here, made PROGRESS.md a concise current checklist, and documented implementation checks in docs/IMPLEMENTATION_CHECKS.md. No working experiment scripts or previous result files were moved. Model environments/checkpoints were not changed. Persistent instructions now require a substantial verified milestone per push and notifying the user after each push.

Next: inspect specific diagnostic/risk ranking inversions and repeat selected permutations to distinguish finite-reassignment randomness from persistent behaviour. Do not claim a universally reliable diagnostic or a small-divergence threshold from these results.

## Explanation milestone — 16 November 2026

User reported feeling lost about the experimental design and plots. Paused new experiments and wrote the comprehensive walkthrough in EXPERIMENT_WALKTHROUGH.md. Emphasised that X1/X2 are invented features, reference “real” data are also simulated, known truth is distinct from reference predictions, and the X1-only green line is not the full-information oracle. No new scientific inference was run.

## Comparative-diagnostic pipeline amendment — 16 November 2026

Added the user's clarified diagnostic-comparison focus and a detailed methodological Q&A. Prioritised saved-prediction metric comparison; planned a paired X1 control and uncertainty/calibration design. Explained why toy perturbations are mechanism tests rather than literal application simulations. No new inference or scientific measurements ran. See the dated amendment in RESEARCH_PIPELINE.md and docs/DESIGN_AND_DIAGNOSTIC_QUESTIONS.md.

## Brief/audit/pipeline-review milestone — 16 November 2026

Verified the original brief rather than inferring its requirements from the earlier plan. Consolidated the canonical pipeline with an explicit Stage C user-review gate; archived previous plan; audited the 80-node quadrature and saved seed-42 permutation map. Identified fixed-reference repeated-synthetic sampling as a separate planned dimension. No new prediction/perturbation experiment or diagnostic-comparison computation ran.

## Metric-centred individual pipeline revision — 16 November 2026

User confirmed a comparative-diagnostics focus. Refined the canonical plan, archived the previous version, aligned README/current progress/agent instructions and preserved the execution-review gate. Proposed next computation is a saved-prediction diagnostic comparison; no experiments or calculations were run. This planning milestone changes only the user's own project, not the shared cohort repository.

## Presentation-first comparison - 16 November 2026

User approved producing a first presentable diagnostic-comparison output and deferring mathematical explanation. Completed four inspected PNG/SVG figure sets and caption/talk-track package from existing forecasts; zero new model fits. Six nonredundant methods rank candidates broadly similarly in this pilot, with no superiority inference. Full tables, pointwise metrics, conventions, input hashes, environment snapshot and export archive are saved in outputs/diagnostic-comparison-2026-11-16/. Updated current pipeline/status accordingly.

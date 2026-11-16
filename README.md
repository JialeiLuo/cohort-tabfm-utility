# Cohort Project — TabFM predictive utility

Oxford EIT CDT cohort research: when do different predictive diagnostics agree or disagree about synthetic-data predictive quality, and which differences matter for downstream risk? A fixed TabPFN supplies the forecasts; reverse KL is a central comparator, not an assumed winner.

## Start here

- [Current reviewable pipeline and approval checkpoint](RESEARCH_PIPELINE.md) — **Stage C: review before further analysis**
- [Project-brief requirements, numerical integration and exact permutation audit](docs/BRIEF_AND_IMPLEMENTATION_AUDIT.md)
- [Design rationale, utility, thresholds, green-line benchmark and diagnostic-comparison questions](docs/DESIGN_AND_DIAGNOSTIC_QUESTIONS.md)
- [Experiment walkthrough: data, variables, design, scores and reading the plots](docs/EXPERIMENT_WALKTHROUGH.md)
- [Current progress and next milestone](PROGRESS.md)
- [Latest results: second corruption mechanism and first two-mechanism comparison](outputs/phase3-feature-shuffle-2026-11-16/REPORT.md)
- [Experiment index](EXPERIMENTS.md)
- [Research pipeline supplied by the user](RESEARCH_PIPELINE.md)
- [Verified software versions and exact model hashes](ENVIRONMENT.md)
- [What implementation checks mean](docs/IMPLEMENTATION_CHECKS.md)

## Current result

Phase 3 is complete for two controlled corruption mechanisms over ten data seeds: label flipping and partial reassignment of X2. Both use independent 200-row reference/synthetic contexts, 2,000 original-population test rows per seed and one fixed pretrained TabPFN V2. No learned synthetic generator has been trained.

Full X2 reassignment preserves every feature marginal and the exact label counts, but mean expected log loss rises from 0.4443 (clean synthetic) to 0.5120. Useful X1 signal remains. Candidate/reference disagreement is not automatically deterioration; clean contexts can improve truth loss. The initial cross-mechanism comparison contains exploratory ranking inversions, not a universal diagnostic failure theorem or reliability guarantee.

Next: inspect and replicate selected diagnostic/utility discrepancies before expanding the investigation. Reports describe the exact design, variability and limitations.

## Project layout

| Location | Contents |
|---|---|
| outputs/ | Existing experiment scripts, saved datasets/predictions, reports, plots and historical exploratory notes; see its index |
| environments/ | Machine-readable versions and complete dependency snapshots |
| scripts/ | Version-recording and privacy-verifying GitHub sync helpers |
| reference/ | Original project brief |
| docs/ | Detailed historical research log and methodological explanations |
| cohort-tabpfn/ | Separate Iris installation example; not the active research environment |
| work/ | Local research environment and downloaded models; excluded from Git |

The research Python is work/tabpfn-py312/bin/python. On this laptop it links to the original isolated environment. Dependencies and model files are recreated separately on a new machine; see ENVIRONMENT.md. Prior scripts/results remain in place to preserve working imports and historical records.

## Private GitHub archive

Updates are grouped into substantial milestones: completed experiment batch, verified outputs, interpretation and progress record, or a coherent maintenance batch. Each push is reported to the user and verified private and in sync. See [GITHUB_SYNC.md](GITHUB_SYNC.md). No background file watcher is implied.

The individual study now explicitly compares predictive diagnostics as indicators of specified downstream risks. The latest pipeline amendment defines metric conventions, redundancy checks, uncertainty/tolerance design and a planned X1/X2 paired control. These are planned extensions; existing results are unchanged.

Research execution is currently paused for review of the refined pipeline. The earlier phase-based plan is preserved in docs/PIPELINE_HISTORY_2026-11-16.md; completed results are unchanged.

The canonical pipeline now centres on metric-dependent assessments and mathematical explanation, beginning with a nonredundant comparison on saved forecasts. We remain at Stage C review, before Stage D execution. The prior plan is preserved in docs/archive/pipeline_2026-11-16_before_metric_focus.md.

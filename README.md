# Cohort Project - Comparing Predictive Diagnostics

Oxford EIT CDT cohort research: how do different predictive diagnostics assess the same synthetic-context forecasts, and how do those assessments relate to predictive loss?

## Presentation-ready output

**Latest milestone: four-page LaTeX results report, aligned with the cohort results format.** Mathematical explanation is deferred. No new model inference was needed.

- [Current four-page PDF report](reports/2026-11-17/diagnostic-comparison/predictive_diagnostics_results.pdf)
- [LaTeX source bundle](reports/2026-11-17/diagnostic-comparison/latex_source.zip)
- [Optional results-focused PowerPoint](presentations/2026-11-17/results-focused/predictive_diagnostics_results.pptx)
- [Figure pack, captions and full summary](outputs/diagnostic-comparison-2026-11-16/README.md)
- [Presentation notes and short spoken summary](outputs/diagnostic-comparison-2026-11-16/PRESENTATION_NOTES.md)
- [Download four PNG/SVG figure pairs](outputs/diagnostic-comparison-2026-11-16/presentation_figures.zip)

The figures cover label noise, X2 reassignment, diagnostic-versus-loss relationships and candidate-ranking agreement. Reverse KL, forward KL, JS, Brier-induced discrepancy, TV and Hellinger are compared; binary unit-cost W1 equals TV and is labelled accordingly. This pilot does not establish a best diagnostic.

## Understand the design

- [Experiment walkthrough](docs/EXPERIMENT_WALKTHROUGH.md)
- [Design/utility/threshold questions](docs/DESIGN_AND_DIAGNOSTIC_QUESTIONS.md)
- [Brief, quadrature and permutation audit](docs/BRIEF_AND_IMPLEMENTATION_AUDIT.md)
- [Meaning of implementation checks](docs/IMPLEMENTATION_CHECKS.md)

## Track the research

- [Current pipeline](RESEARCH_PIPELINE.md): Stage D first presentation pass complete; further work is not automatic.
- [Progress and results](PROGRESS.md)
- [Experiment index](EXPERIMENTS.md)
- [Verified software/model versions](ENVIRONMENT.md)
- [Detailed historical log](docs/RESEARCH_LOG.md)

Existing scripts/results remain in outputs/ to preserve working imports and historical paths. Local environments, caches and downloaded model weights are excluded from Git; reproducibility records are versioned. The original project brief is in reference/.

## Private repository updates

Updates are grouped into substantial verified milestones. Code, outputs, versions and progress are pushed together; privacy and remote commit are checked and the user is notified. See GITHUB_SYNC.md. The shared cohort repository is unchanged.

## Presentation — 17 November 2026

[Current research presentation](presentations/2026-11-17/results-focused/predictive_diagnostics_results.pptx) · [Reference review and contents](presentations/2026-11-17/results-focused/README.md)

[Earlier explanatory deck](presentations/2026-11-17/predictive_diagnostics_comparison.pptx) remains available as a learning guide.

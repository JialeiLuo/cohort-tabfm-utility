# Cohort Project

Open outputs/ for the experiment, records, results and proposal.

Run from this folder:

```sh
work/tabpfn-py312/bin/python outputs/tabpfn_pilot.py
```

The Python environment remains in its original location because virtual environments contain absolute paths. work/tabpfn-py312 is a shortcut to that environment. The experiment files and model weights have moved here. Synced sources remain read-only in the ChatGPT project mirror.

New unrelated tasks should each get a separate folder under /Users/luojialei/Desktop/ChatGPT/Codex. Work on this cohort project belongs in this folder.

## Current research and version history

Start with [PROGRESS.md](PROGRESS.md) and [RESEARCH_PIPELINE.md](RESEARCH_PIPELINE.md). The latest completed milestone is Phase 3 label-noise tasks 3.1–3.6 across ten seeds; see [the results report](outputs/phase3-label-noise-2026-11-16/REPORT.md). The second corruption mechanism (3.7) is next. The Phase 2 baseline remains in outputs/phase2-baseline-2026-11-16/. Earlier exploratory studies remain preserved separately. The project brief is in reference/cohort_project.pdf.

This folder is maintained in a private GitHub repository. See [GITHUB_SYNC.md](GITHUB_SYNC.md) for what is versioned and the per-milestone update procedure.

## Software versions

See [ENVIRONMENT.md](ENVIRONMENT.md) for the verified Python, TabPFN and dependency versions, exact model checkpoints, and complete dependency snapshots.

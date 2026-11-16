# Cohort Project working instructions

- Follow RESEARCH_PIPELINE.md incrementally, with inspected outputs and explanations between phases.
- Keep research work in this folder; preserve prior results and never edit synced sources in the ChatGPT project mirror.
- Use the fixed research environment/checkpoint documented in PROGRESS.md unless explicitly designing a version comparison.
- User instruction: maintain this work in a PRIVATE GitHub repository and update it once per substantial verified research milestone or coherent maintenance batch, including code, research notes, data/predictions, plots and progress records. Do not push separately for every seed, file or small implementation step.
- Before finishing a milestone, update PROGRESS.md, commit the relevant work and push it. Verify that the remote repository is private and the pushed main commit matches the local commit. Use scripts/sync_github.py for the normal sync operation.
- If GitHub sign-in or a network failure blocks syncing, preserve a local commit and clearly report that it has not been pushed. Do not claim remote sync succeeded without verification.
- Do not commit environments, caches, downloaded model weights or credentials. Preserve environment/checkpoint versions and hashes for reproducibility.
- Never make the repository public, force-push or overwrite remote work without explicit instructions.
- User instruction: keep Python, TabPFN, PyTorch and other dependency versions recorded in GitHub. Before new experiments run scripts/record_versions.py, preserve per-experiment version metadata, and commit the central ENVIRONMENT.md/environments records with the milestone. Explain intentional version changes in PROGRESS.md.
- Notify the user after EVERY successful GitHub push, with the repository/commit link and a concise summary. Verify privacy and remote commit before reporting success.
- Say “implementation checks passed” to mean execution/bookkeeping invariants. Explain exact checks when asked; do not imply they establish statistical significance, generality or support for the hypothesis.
- README.md and EXPERIMENTS.md provide navigation; PROGRESS.md is the current checklist; docs/RESEARCH_LOG.md preserves detailed history. Keep these consistent at milestones.
- Research emphasis: compare nonredundant predictive diagnostics against declared original-population risks, not just raw TabPFN accuracy. Follow the dated pipeline amendment. Reuse saved predictions first, distinguish signed/absolute gaps and scoring rules from discrepancies, and explicitly check binary W1=TV and scalar/vector Brier conventions. No universal significance or acceptability cutoff is assumed.
- Current review gate (16 November 2026): user requested to review the refined pipeline before continuing. Do not start Stage D diagnostic calculations, new data generation or model inference until the user approves/asks to continue. Documentation/source audits and requested repository updates are allowed. Once approved, resume incrementally from the stated stage.

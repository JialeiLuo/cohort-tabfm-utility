# Cohort Project working instructions

- Follow RESEARCH_PIPELINE.md incrementally, with inspected outputs and explanations between phases.
- Keep research work in this folder; preserve prior results and never edit synced sources in the ChatGPT project mirror.
- Use the fixed research environment/checkpoint documented in PROGRESS.md unless explicitly designing a version comparison.
- User instruction: maintain this work in a PRIVATE GitHub repository and update it after each completed work milestone, including code, research notes, data/predictions, plots and progress records.
- Before finishing a milestone, update PROGRESS.md, commit the relevant work and push it. Verify that the remote repository is private and the pushed main commit matches the local commit. Use scripts/sync_github.py for the normal sync operation.
- If GitHub sign-in or a network failure blocks syncing, preserve a local commit and clearly report that it has not been pushed. Do not claim remote sync succeeded without verification.
- Do not commit environments, caches, downloaded model weights or credentials. Preserve environment/checkpoint versions and hashes for reproducibility.
- Never make the repository public, force-push or overwrite remote work without explicit instructions.
- User instruction: keep Python, TabPFN, PyTorch and other dependency versions recorded in GitHub. Before new experiments run scripts/record_versions.py, preserve per-experiment version metadata, and commit the central ENVIRONMENT.md/environments records with the milestone. Explain intentional version changes in PROGRESS.md.

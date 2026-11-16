# Private GitHub research archive

User instruction (16 November 2026): keep all cohort research work in a private GitHub repository and update it once per substantial completed and verified milestone, not after every seed, file or small step.

Code, notebooks, research notes, progress records, environment lockfiles, experiment datasets/predictions, metrics, plots and logs are versioned. Dependencies, caches and downloaded third-party model weights stay local; their versions and checkpoint hashes are recorded. Credentials are never committed.

After completing and inspecting a milestone, update PROGRESS.md, then run from this folder:

```sh
python3 scripts/sync_github.py --message "Describe the completed milestone"
```

The helper checks privacy before publishing, refuses to overwrite unmerged remote work, commits changes, pushes main, and verifies the remote commit and privacy afterward. This is an instruction for each work session, not a background watcher of arbitrary filesystem edits.

The portable GitHub CLI is installed locally at .tools/gh (ignored by Git). A new clone needs GitHub CLI installed and authenticated, plus the Python research environment recreated from its recorded dependencies. Existing absolute paths and environment symlinks are laptop-specific; they are documented rather than uploaded as environments.

Repository: [JialeiLuo/cohort-tabfm-utility](https://github.com/JialeiLuo/cohort-tabfm-utility). Visibility was independently verified as private before the initial upload. This initial setup publishes the complete local research snapshot; subsequent milestones use the sync helper and verify remote main afterward.

## Milestone cadence and notifications

Group an experiment batch, inspected results, interpretation, version/progress records and related maintenance into one update. Local intermediate work need not be pushed separately. After every successful push, tell the user what changed and link to the repository or commit. Verify privacy and the remote commit before claiming success.

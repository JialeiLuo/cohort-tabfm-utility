# Software and model versions

Current installed versions, verified 2026-11-16T10:43:07+00:00. The research environment is the default for continuing the pipeline. The Iris environment is retained as a separate installation example; its results are not pooled with research results.

| Component | Active research environment | Iris installation example |
|---|---|---|
| Python | 3.12.14 | 3.12.12 |
| tabpfn | 6.4.1 | 2.0.9 |
| torch | 2.2.2 | 2.2.2 |
| numpy | 1.26.4 | 1.26.4 |
| scipy | 1.14.1 | 1.17.1 |
| scikit-learn | 1.6.1 | 1.6.1 |
| pandas | 2.2.3 | 2.3.3 |
| matplotlib | 3.10.3 | not installed |
| huggingface_hub | 2.2.0 | 0.36.2 |
| Architecture | x86_64 | x86_64 |
| macOS | 14.6.1 | 14.6.1 |

## Package version versus pretrained model

The active Python package is TabPFN 6.4.1, explicitly selecting pretrained model V2. Those are different version identifiers. The two environments also use different checkpoint files; sharing the V2 family name does not make their exact weights identical.

| Environment | Checkpoint filename | SHA256 |
|---|---|---|
| research | tabpfn-v2-classifier-finetuned-zk73skhh.ckpt | `cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49` |
| iris_installation_example | tabpfn-v2-classifier.ckpt | `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f` |

Research inference settings used in the latest baseline: CPU, two ensemble estimators, four PyTorch threads, model seed 42, fit_preprocessors mode. Data seeds, exact versions, checkpoint and neural-state hashes are also saved with each experiment in its metadata.json. The current central record does not replace those historical records.

## Complete dependency snapshots

- [Research environment](environments/research-requirements.txt): all pip-frozen installed research dependencies.
- [Iris example environment](environments/iris_installation_example-requirements.txt): all pip-frozen installed example dependencies.
- [Machine-readable versions](environments/versions.json): Python build, full installed package versions, model hashes, platform and tooling.
- Original run snapshots remain preserved in outputs/requirements-pilot.txt and cohort-tabpfn/requirements-lock.txt.

These are installed-environment snapshots, not a universal cross-platform lock. The existing runs were on Intel macOS; recreating them on another operating system may require different platform packages. Create a separate Python environment with the recorded Python version before installing the appropriate requirements file. Download model weights separately and verify their SHA256.

## Keep the record current

Before a new experiment, verify the intended environment and run:

```sh
python3 scripts/record_versions.py
```

This reads both existing environments and model files, updates this page plus environments/, and does not install or upgrade anything. Keep these changes in the milestone commit and push them with the experiment. If an environment changes, describe why in PROGRESS.md and retain the original metadata of previous experiments. Git history preserves earlier central snapshots.

Tooling: git version 2.39.5 (Apple Git-154); gh version 2.104.0 (2026-11-12).
Environments, caches, model binaries and authentication credentials remain excluded from Git. Only version records and research work are uploaded.

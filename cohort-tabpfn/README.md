# Cohort TabPFN laptop project

This project uses its own `.venv`; it does not modify the system Python or synced `sources/` files.

## Run

From this directory:

```sh
.venv/bin/python toy_classification.py
```

The first run downloads the official TabPFN V2 classifier weights. Subsequent runs use the local cache. Predictions run locally on the CPU, with four threads and two ensemble estimators.

The experiment uses the built-in Iris dataset, seed 42, a stratified 105-row training split and a held-out 45-row test split. It reports accuracy and log loss against a class-prior baseline. This is a setup check, not a synthetic-data utility study or a robust performance estimate.

Results are written to `outputs/metrics.json` and `outputs/predictions.csv`. Model and download caches remain inside this project.

## Verified result (16 November 2026)

- TabPFN accuracy: 43/45 = 95.56%; log loss: 0.08558.
- Class-prior baseline accuracy: 33.33%; log loss: 1.09861.
- Dependencies passed `pip check`.
- The official V2 weights downloaded without a Hugging Face account or token. Network permission was required for dependencies and the initial model download.
- A second run succeeded with restricted network access using cached weights and reproduced the same accuracy and log loss (`cached-run.log`).
- `run.log` records the successful initial run; `first-run.log` records the earlier attempt blocked by restricted network access.

## Compatibility

Python 3.12.12 on Intel macOS. PyTorch 2.2.2 is pinned because official Intel macOS wheels stop at PyTorch 2.2.x. TabPFN 2.0.9 provides the V2 model and supports this PyTorch version. NumPy is pinned below 2 for this PyTorch build. The latest TabPFN requires newer PyTorch and is not the default for this laptop.

Direct pins are in `requirements.txt`; the complete installed environment is recorded in `requirements-lock.txt` after installation.

Official references:
- https://pytorch.org/blog/pytorch2-2/
- https://pypi.org/project/tabpfn/2.0.9/
- https://huggingface.co/Prior-Labs/TabPFN-v2-clf

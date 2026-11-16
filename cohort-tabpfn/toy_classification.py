"""Reproducible CPU smoke experiment; all outputs and caches stay in this project."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
for key, folder in {"HF_HOME": ".cache/huggingface", "TORCH_HOME": ".cache/torch", "XDG_CACHE_HOME": ".cache", "TABPFN_MODEL_CACHE_DIR": "models"}.items():
    os.environ[key] = str(ROOT / folder)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import csv
import json
import platform
import time
from importlib.metadata import version
import numpy as np
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
from sklearn.dummy import DummyClassifier
from tabpfn import TabPFNClassifier

def main():
    torch.set_num_threads(4)
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    X, y = load_iris(return_X_y=True)
    indices = np.arange(len(y))
    train, test = train_test_split(indices, test_size=0.3, stratify=y, random_state=42)
    model = TabPFNClassifier(device="cpu", n_estimators=2, random_state=42)
    start = time.perf_counter()
    print("Fitting TabPFN V2 on Iris: 105 train / 45 held-out test rows, CPU", flush=True)
    model.fit(X[train], y[train])
    probabilities = model.predict_proba(X[test])
    predictions = model.classes_[probabilities.argmax(axis=1)]
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    baseline = DummyClassifier(strategy="prior").fit(X[train], y[train])
    result = {
        "dataset": "sklearn Iris", "seed": 42, "train_rows": len(train), "test_rows": len(test),
        "features": X.shape[1], "device": "cpu", "n_estimators": 2,
        "accuracy": accuracy_score(y[test], predictions), "log_loss": log_loss(y[test], probabilities),
        "baseline_accuracy": accuracy_score(y[test], baseline.predict(X[test])),
        "baseline_log_loss": log_loss(y[test], baseline.predict_proba(X[test])),
        "elapsed_seconds": time.perf_counter() - start,
        "python": platform.python_version(), "architecture": platform.machine(),
        "versions": {name: version(name) for name in ["tabpfn", "torch", "numpy", "scikit-learn", "scipy"]},
        "interpretation": "Single-split installation smoke test; not evidence about synthetic-data utility."
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iris_row", "true_label", "predicted_label", "p_0", "p_1", "p_2"])
        writer.writerows([[int(i), int(y[i]), int(pred), *map(float, prob)] for i, pred, prob in zip(test, predictions, probabilities)])
    print(json.dumps(result, indent=2), flush=True)

if __name__ == "__main__":
    main()

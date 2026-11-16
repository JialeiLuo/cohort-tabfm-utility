"""Small controlled classification pilot; run with the accompanying environment.

This is a smoke test, not evidence of general diagnostic reliability.
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(ROOT / "work/model-cache"))
os.environ.setdefault("HF_HOME", str(ROOT / "work/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/matplotlib"))
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import csv
import json
import platform
from importlib.metadata import version
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

OUT = Path(__file__).resolve().parent
SEED, N_CONTEXT, N_TEST = 42, 256, 512

def sample(rng, n):
    x = rng.normal(size=(n, 1))
    return x, rng.binomial(1, expit(2 * x[:, 0]))

def probabilities(y_one):
    return np.column_stack((1 - y_one, y_one))

def normalise(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1)
    return p / p.sum(axis=1, keepdims=True)

def mean_kl(a, b):
    a, b = normalise(a), normalise(b)
    return float(np.mean(np.sum(a * np.log(a / b), axis=1)))

def predict(x, y, test_x):
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device="cpu", n_estimators=2, random_state=SEED,
    )
    model.fit(x, y)
    result = model.predict_proba(test_x)
    assert np.array_equal(model.classes_, [0, 1])
    assert result.shape == (len(test_x), 2)
    assert np.isfinite(result).all() and np.allclose(result.sum(axis=1), 1)
    return result

def main():
    rng = np.random.default_rng(SEED)
    x, y = sample(rng, N_CONTEXT)
    clean_x, clean_y = sample(rng, N_CONTEXT)
    test_x, test_y = sample(rng, N_TEST)
    truth = probabilities(expit(2 * test_x[:, 0]))
    flips = rng.uniform(size=N_CONTEXT)
    print("Running reference context", flush=True)
    reference = predict(x, y, test_x)
    contexts = [("reference", 0.0, x, y), ("independent_clean", 0.0, clean_x, clean_y)]
    contexts += [(f"label_noise_{eta:.2f}", eta, x, np.where(flips < eta, 1-y, y)) for eta in [0.1, 0.3]]
    rows, predictions = [], {}
    for name, eta, candidate_x, candidate_y in contexts:
        print("Running", name, flush=True)
        pred = reference if name == "reference" else predict(candidate_x, candidate_y, test_x)
        predictions[name] = pred
        midpoint = (pred + reference) / 2
        rows.append({
            "condition": name, "flip_probability": eta,
            "actual_flip_fraction": float(np.mean(candidate_y != y)) if name.startswith("label_noise") else 0.0,
            "kl_candidate_reference": mean_kl(pred, reference),
            "kl_reference_candidate": mean_kl(reference, pred),
            "kl_candidate_truth": mean_kl(pred, truth),
            "kl_truth_candidate": mean_kl(truth, pred),
            "js_candidate_reference": (mean_kl(pred, midpoint)+mean_kl(reference, midpoint))/2,
            "squared_probability_distance": float(np.mean(np.sum((pred-reference)**2, axis=1))),
            "expected_binary_brier": float(np.mean((pred[:, 1]-truth[:, 1])**2 + truth[:, 1]*(1-truth[:, 1]))),
            "observed_log_loss": float(np.mean(-np.log(normalise(pred)[np.arange(N_TEST),test_y]))),
        })
    with (OUT / "pilot_results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(seed=SEED, n_context=N_CONTEXT, n_test=N_TEST,
        process="X ~ Normal(0,1); Y|X=x ~ Bernoulli(sigmoid(2x))",
        model="TabPFN V2, CPU, 2 estimators", python=platform.python_version(),
        versions={p:version(p) for p in ["tabpfn","torch","numpy","scipy","scikit-learn"]},
        notes="One seed only. Natural logs. KL clipped at 1e-12. Test inputs iid from original P_X. Label-noise candidates share reference X. Clean baseline is independent. Brier uses binary convention. No significance claims.")
    (OUT / "pilot_metadata.json").write_text(json.dumps(metadata, indent=2))
    order = np.argsort(test_x[:,0])
    fig, ax = plt.subplots(figsize=(8,4.8))
    ax.plot(test_x[order,0], truth[order,1], color="black", linewidth=2, label="True probability")
    for name, pred in predictions.items():
        ax.plot(test_x[order,0],pred[order,1],alpha=.8,label=name.replace("_"," "))
    ax.set(xlabel="x", ylabel="P(Y=1 | x)", ylim=(-.02,1.02), title="TabPFN controlled pilot - one seed")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pilot_probabilities.png",dpi=160)
    print(json.dumps(rows,indent=2),flush=True)

if __name__ == "__main__":
    main()

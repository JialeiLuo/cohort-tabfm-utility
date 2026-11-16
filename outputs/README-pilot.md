# TabPFN pilot

Run from the project root:

```sh
work/tabpfn-py312/bin/python outputs/tabpfn_pilot.py
```

The existing isolated environment uses Python 3.12 and TabPFN 6.4.1 with an explicitly selected V2 checkpoint. This package/checkpoint combination was chosen for the available Intel CPU environment. It is not the newest TabPFN model. Dependencies are recorded in requirements-pilot.txt; check with the cohort before standardising on this version.

For a new compatible machine, create a Python 3.12 virtual environment and install requirements-pilot.txt. First execution requires internet access to download model weights. The notebook runs the same script; select a kernel with these dependencies and run it with outputs/ as its working directory. Jupyter itself is not included in the minimal experiment environment.

## Experiment

X ~ Normal(0,1); P(Y=1|X=x) = sigmoid(2x).

- Reference: 256 context rows.
- Independent clean candidate: 256 new rows from the same population.
- Label-noise candidates: copy reference inputs and flip labels with probabilities 0.1 and 0.3, using shared uniforms to make corruption levels nested.
- Test: 512 independent rows from the original population.
- Two ensemble estimators, fixed seed 42, CPU.

The probability plot displays predictions at the random test inputs, sorted by x. KL is summed over classes and averaged over these original-population inputs. Natural logs are used. Numerical probabilities are clipped at 1e-12 and renormalised for KL/log loss.

## Outputs after successful execution

- pilot_results.csv: diagnostics and predictive scores.
- pilot_probabilities.png: known truth and TabPFN probabilities.
- pilot_metadata.json: settings and software versions.

Reference-to-truth reverse KL is Step 0. Candidate-to-reference reverse KL is the proposed diagnostic. Candidate-to-truth reverse KL checks oracle disagreement; truth-to-candidate forward KL is expected excess log loss. The expected binary Brier score uses the single-probability convention, not the sum over both classes.

This is one seed, one process, one context size, and one independent clean baseline. It checks execution and illustrates possible behaviour; it cannot establish statistical significance, robust detection, a universal metric ranking, or a formal threshold for passing Step 0.

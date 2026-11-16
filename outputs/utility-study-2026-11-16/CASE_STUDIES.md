# Selected cases and the next research question

Cases were selected after inspecting the ten-seed results. They are exploratory illustrations, not independent confirmation or evidence that noise generally helps. No further model fitting was performed.

## Case 1: disagreement rises while expected utility improves (seed 43)

| Context | KL(candidate || reference) | Expected log loss | Expected binary Brier | Observed accuracy |
|---|---:|---:|---:|---:|
| reference | 0.00000 | 0.47784 | 0.15253 | 0.75977 |
| independent_clean | 0.03334 | 0.46187 | 0.15071 | 0.75195 |
| label_noise_0.10 | 0.04735 | 0.46875 | 0.15224 | 0.76172 |
| label_noise_0.30 | 0.34249 | 0.56843 | 0.19032 | 0.74805 |

The reference is not the oracle. Both an independent clean context and the 10%-corrupted context improve expected log loss relative to the reference in this seed while having positive reference disagreement. This is not an artefact of realised test labels: expected log loss integrates Y under the known original conditional truth at each sampled test input. Monte Carlo input uncertainty and finite-context variation remain.
A possible mechanism is that corruption moves an overconfident finite-sample forecast toward truth. The saved curves let us inspect that hypothesis; this run does not establish that mechanism or a general regularisation benefit.

## Case 2: accuracy is unchanged while probability quality deteriorates (seed 48)

| Context | Observed accuracy | Expected log loss | Expected binary Brier |
|---|---:|---:|---:|
| reference | 0.75195 | 0.47477 | 0.15613 |
| label_noise_0.10 | 0.74805 | 0.50062 | 0.16341 |
| label_noise_0.30 | 0.75195 | 0.55712 | 0.18518 |

The reference and 30%-noise context have the same number of correct test labels. Their hard predictions agree at 504/512 inputs; equal accuracy does not generally imply identical decisions.

## Derivation suggested by the experiment

Write p(x)=P(Y=1|X=x). If labels are independently flipped with probability eta, the corrupted-population conditional is

    p_eta(x) = (1-eta)p(x) + eta(1-p(x)) = eta + (1-2eta)p(x).

Thus p_eta(x)-1/2=(1-2eta)(p(x)-1/2). For eta<1/2, its ideal population decision boundary is unchanged. Accuracy can therefore remain high even when predicted probabilities shrink toward 1/2. Finite TabPFN decisions can differ because it learns from a finite context.

If a predictor exactly returns p_eta, its original-population binary Brier regret is eta^2 E_X[(1-2p(X))^2]. Its expected excess log loss is E_X KL(Bernoulli(p(X)) || Bernoulli(p_eta(X))). These are nonnegative and vanish at eta=0. They compare against original truth, not against a finite reference model.

Observed improvements relative to the finite reference do not contradict these oracle identities: reference predictions are not exactly p and the corrupted-context TabPFN is not exactly p_eta.

## Progress check and next bounded experiment

- [x] Reproduce the pilot with its original model and package.
- [x] Repeat ten seeds and save paired utility measurements.
- [x] Inspect a finite-reference counterexample and an accuracy-insensitivity case.
- [x] Connect the observed pattern to the symmetric-noise conditional formula.
- [ ] Next: remove one input region from a 256-row candidate context while keeping the reference and original test distribution fixed. Use rejection sampling to keep candidate size 256, and include an independent full-population clean context of size 256. Report original-truth log/Brier regret both overall and inside the removed region. This isolates coverage loss from training sample count.
- [ ] Repeat across seeds before interpreting the coverage result. Only then decide whether to introduce a learned synthetic generator or a different DGP.

The point of this next intervention is to test whether a global average hides a concentrated utility failure. No diagnostic is declared reliable or given a pass/fail threshold from the present ten seeds.

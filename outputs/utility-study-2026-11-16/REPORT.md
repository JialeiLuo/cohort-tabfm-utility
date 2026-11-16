# Controlled downstream-utility study — 16 November 2026

## Pipeline and progress checks

- [x] Install and verify local TabPFN (Iris smoke test).
- [x] Fix one environment/checkpoint: original TabPFN 6.4.1 / V2 checkpoint; no mixing with Iris scores.
- [x] Repeat the known-truth controlled study across ten data seeds (42–51).
- [x] Measure actual predictive utility alongside context disagreement; add oracle and uninformative controls.
- [x] Save per-seed data, probabilities, metrics, model hash and descriptive summaries.
- [x] Inspect representative successes and counterexamples; see CASE_STUDIES.md.
- [ ] Extend to one new failure type or a learned synthetic-data generator; keep original-population evaluation fixed.
- [ ] Expand replications and prespecify tolerances before claiming diagnostic reliability.

The original ChatGPT checklist could not be recovered: its assistant messages are cached reference placeholders. This is an empirical continuation reconstructed from the local pilot and latest discussion.

## Results

Mean ± sample SD across ten data seeds. This SD is variability across runs, not a confidence interval.

| Context | Accuracy | Observed log loss | Expected log loss | Expected binary Brier | KL(candidate || reference) |
|---|---:|---:|---:|---:|---:|
| reference | 0.76250 ± 0.01967 | 0.47512 ± 0.03260 | 0.47304 ± 0.01146 | 0.15456 ± 0.00393 | 0.00000 ± 0.00000 |
| independent_clean | 0.76230 ± 0.02267 | 0.47414 ± 0.03544 | 0.47128 ± 0.01340 | 0.15425 ± 0.00450 | 0.00774 ± 0.00937 |
| label_noise_0.10 | 0.75938 ± 0.02277 | 0.48983 ± 0.02642 | 0.48678 ± 0.01356 | 0.15895 ± 0.00520 | 0.03526 ± 0.01136 |
| label_noise_0.30 | 0.75078 ± 0.03402 | 0.57976 ± 0.03585 | 0.57968 ± 0.03213 | 0.19571 ± 0.01489 | 0.21746 ± 0.09523 |
| label_noise_0.50 | 0.46895 ± 0.10932 | 0.69969 ± 0.02004 | 0.70037 ± 0.02007 | 0.25357 ± 0.00987 | 0.43802 ± 0.12403 |
| oracle | 0.76719 ± 0.02244 | 0.46864 ± 0.02733 | 0.46695 ± 0.01065 | 0.15330 ± 0.00419 | 0.00609 ± 0.00575 |
| constant_0.5 | 0.49590 ± 0.03043 | 0.69315 ± 0.00000 | 0.69315 ± 0.00000 | 0.25000 ± 0.00000 | 0.42602 ± 0.10131 |

Independent clean beat reference in expected log loss in 6/10 runs. This compares two equally sized clean samples, not a superior data-generation method.
Candidate/reference KL was nondecreasing along independent-clean → 10% → 30% → 50% noise in 10/10 runs. The independent-clean baseline differs in its inputs as well as labels.
Expected log loss was nondecreasing along reference → 10% → 30% → 50% noise in 9/10 runs.
Maximum absolute difference from the saved seed-42 pilot across four original conditions and three key metrics: 1.02e-06. Four CPU threads are now explicitly fixed; no exact bitwise-reproduction claim.

## Interpretation and next decision

Prioritise expected loss against the original truth when studying utility. Accuracy can conceal probability deterioration: symmetric label noise gives p_eta(x)=eta+(1-2eta)p(x), preserving the ideal Bayes boundary for eta<0.5 while shrinking probabilities toward 0.5. A finite TabPFN may also change its decision boundary.
Reference disagreement is a different target. The reference has zero disagreement with itself but positive truth error. An independent clean context may improve truth risk despite nonzero reference disagreement. Neither disagreement nor one clean draw is a pass/fail threshold.
At 50% corruption, labels are independent of X in the corrupted population. Finite training samples can still induce spurious predictive variation; the original evaluation population retains its predictive signal.
Use the saved per-seed comparisons to select a concrete case to inspect next. If studying failure modes, a focused next extension is input-region removal, with utility reported both overall and within the removed region. Do not infer metric reliability from a monotonic aggregate trend alone.

## Metric targets

For original truth P_x, reference F_x and candidate G_x, candidate/reference KL is mean_x KL(G_x||F_x). Inputs are independent draws from the original P_X. This is not the label-averaged log-loss regret.
Expected excess log loss is mean_x KL(P_x||G_x). Expected binary Brier is mean_x[(g(x)-p(x))^2+p(x)(1-p(x))]; its regret is mean_x(g-p)^2. Expected scores integrate over Y exactly at the sampled test inputs. Observed scores use the realised test labels.
The oracle minimises conditional expected proper loss. It need not beat every candidate on every finite observed-label sample. Constant-0.5 is an uninformative benchmark, not a fitted TabPFN.

## Scope

Ten data seeds; one DGP, context size and fixed probe/checkpoint. Descriptive variability, no significance claims or calibrated diagnostic thresholds. Corrupted contexts are controlled interventions, not learned synthetic generators.

No original outputs were overwritten. Inference used only the existing local checkpoint; no new account, network download or hosted inference was needed.

## Files

- per_seed_results.csv: one row per seed/condition.
- summary.csv: means, SDs and ranges for each metric.
- data_and_predictions.npz: full contexts, evaluation data, truth and model probabilities.
- metadata.json: exact environment, checkpoint hash and design.
- utility_overview.png: per-seed points and mean ± SD.
- run.log: execution record.

See CASE_STUDIES.md and case_probabilities.png for the selected seed-43 and seed-48 cases and the next experiment design.

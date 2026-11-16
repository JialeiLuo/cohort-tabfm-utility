# Provisional individual investigation

## Specific question and motivation

How does the choice of predictive diagnostic affect the assessment of synthetic-data quality with a fixed TabFM, particularly when candidate data introduce controlled errors in predictive information?

My main interest is a theoretical comparison of reverse KL, forward KL, Jensen–Shannon divergence, and discrepancies induced by proper scoring rules. I would first map a broader set of alternatives, then select a manageable subset. Different diagnostics respond differently to near-zero probabilities, small shifts, uncertainty and outcome geometry. A low reference/candidate discrepancy need not mean either prediction is accurate.

A possible extension is failure detection: what kinds of controlled changes can a diagnostic detect or miss, and can this be explained mathematically? I have not yet investigated this extension in depth.

## Approach

Primarily theoretical and conceptual, supported by small controlled experiments. Review definitions, assumptions, scoring-rule connections, support sensitivity and risk bounds. Construct simple probability examples and counterexamples before using TabPFN. Distinguish distribution comparison from forecast scoring and calibration diagnostics.

Initial focus: classification and a fixed probe. Start with reverse/forward KL, JS and squared probability distance; use TV or Hellinger as theoretical comparators if useful. Consider CRPS and Wasserstein if a regression extension becomes feasible. A broad literature map does not imply implementing every diagnostic.

## Realistic first step

Derive expected log-score regret = forward KL, and expected Brier regret = squared probability distance. Build two categorical examples contrasting missing probability mass and candidate mass where reference probability is small. Identify assumptions under which the diagnostic controls truth error or downstream risk. Reuse the current known-distribution pilot for illustrations, then repeat across seeds if making empirical claims.

## Shared resources

A common data generator with known conditional truth, agreed independent test inputs, a fixed package/checkpoint and TabFM probability interface, common metric conventions and seed settings. Coordinate ownership with the cohort and agree complementary contributions with anyone working on related questions.

## Metric map

| Family | Diagnostic | Basic mechanism and emphasis | Main caveat |
|---|---|---|---|
| Distribution comparison | Reverse KL, KL(candidate || reference) | Candidate-weighted log probability ratio; sensitive to candidate mass where reference probability is tiny | Asymmetric; can be infinite; does not directly equal excess log loss under reference outcomes |
| Distribution comparison | Forward KL, KL(reference || candidate) | Reference-weighted log ratio; sensitive to candidate near-zero probability on reference-plausible outcomes | Asymmetric; can be infinite; reference may be wrong |
| Distribution comparison | JS | Compare both distributions with their mixture; symmetric and bounded | Does not encode numerical distances between outcomes |
| Distribution comparison | TV | Half the L1 probability difference; largest event-probability discrepancy | No outcome geometry; empirical estimation can be difficult in continuous spaces |
| Distribution comparison | Hellinger | Distance between square-root probabilities; symmetric and bounded | Different sensitivity to probability errors; empirical estimation still needs care |
| Distribution comparison | Wasserstein | Minimum cost of transporting probability mass | Requires a meaningful ground distance and scaling; not natural for arbitrary unordered class labels |
| Distribution comparison | MMD | Compare kernel mean embeddings; sample-based and density-free | Kernel and bandwidth affect finite-sample sensitivity; can compare dataset rows or conditional predictions, which answer different questions |
| Proper score | Log loss | Negative log probability/density of the realised outcome | Unbounded penalty for very low assigned probability; density representation matters |
| Proper score | Brier | Squared error between probability vector and observed class indicator | Bounded; ordinary score requires labels; its induced divergence is squared probability distance |
| Proper score | CRPS | Integrated Brier score over all thresholds for a scalar numerical outcome | Requires ordered/numerical outcomes; scale-dependent; ordinary score requires observations |
| Proper score | Energy score | Observation-to-forecast distances minus a forecast-spread correction; generalises CRPS | Requires an outcome distance; may have weak finite-sample sensitivity to some dependence errors |
| Supplementary diagnostic | Calibration | Agreement of predicted probabilities with observed frequencies | Good calibration alone does not imply useful or fully correct predictions |
| Supplementary diagnostic | Coverage | Frequency with which observed outcomes lie inside prediction intervals/sets | Very wide intervals can obtain high coverage; examine width too |
| Supplementary diagnostic | PIT | Evaluate predictive CDF at the observation; uniform under correct continuous conditional forecasts | Marginal uniformity alone does not establish conditional correctness; discrete outcomes require adapted PIT |

Proper scores S can induce distribution discrepancies through expected regret: E_reference[S(candidate,Y)-S(reference,Y)]. Thus these families are connected, but their raw outputs and required information differ.

## Suggested short oral presentation

“My provisional interest is how the choice of diagnostic changes the assessment of predictive fidelity. I want to compare reverse KL with forward KL, JS and proper-scoring-rule alternatives, looking at what each measure penalises and under what assumptions it is informative.

I would begin theoretically, deriving the scoring-rule connections and constructing small examples where the diagnostics behave differently. I am also interested in whether those differences explain which synthetic-data failures can be detected or missed, although that extension is still exploratory.

We now have a small TabPFN pilot with known conditional truth and controlled label noise. I would use it to illustrate theoretical claims, with repeated seeds before claiming robust empirical results. The immediate shared needs are an agreed model version, common generator, test inputs and metric conventions.”

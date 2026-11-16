# What “implementation checks passed” means

This phrase means the experiment executed as specified. It does not mean that a seed supports the hypothesis, that reverse KL works, or that a scientific conclusion is statistically established. Seeds are chosen in advance and all results are retained.

| Check | What it catches | What it does not prove |
|---|---|---|
| Reconstruct labels from flip masks | Wrong corruption labels or severity bookkeeping | A monotone effect on a finite model |
| Reconstruct X2 from saved permutation maps; verify X1 and labels unchanged | Accidentally changing the wrong columns or labels | That feature dependence was destroyed perfectly in a finite sample |
| Sort and compare X2 values; count labels | Accidental marginal-distribution or label-balance changes | Preservation of the joint distribution or predictive utility |
| Verify unselected rows unchanged and selected masks nested | Incorrect partial-shuffle selection | Nested assignments: permutations are redrawn at each severity |
| Compare model-state fingerprints | Unexpected neural parameter differences across runs or prediction | That preprocessing is identical or predictions are accurate |
| Compare saved test/control arrays and source-file fingerprints | Accidentally changing queries or refitting/replacing controls | Generalisation beyond these sampled inputs and contexts |
| Check class order, output shape, finite probabilities and row sums | Misread columns or malformed predictions | Calibration or agreement with truth |
| Verify expected log loss minus oracle entropy equals mean KL(truth || forecast) | Incorrect score/KL direction or calculation | That candidate/reference reverse KL equals utility loss |
| Verify binary Brier regret and signed-gap decomposition | Incorrect conventions, signs or baselines | Statistical significance |
| Recompute all metrics from saved prediction arrays | Disagreement between written tables and stored results | An independent scientific replication |
| Inspect plots | Clipping, mislabelling, misleading axes or unexpected behaviour | A formal statistical test |

Test labels and true probabilities are used for evaluation only. They are not passed to TabPFN fit() or predict_proba(). A broader investigation still needs repeated contexts/interventions, appropriate uncertainty analysis, carefully specified targets and empirical/theoretical reasoning.

Expected scores integrate possible Y outcomes using the known DGP at sampled test X. They remove realised-label noise but retain test-input Monte Carlo error, context sampling variation and TabPFN approximation error.

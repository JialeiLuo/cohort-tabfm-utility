# Record of the first TabPFN pilot

Run date: 19 October 2026. The script ran successfully through the shell execution tool available to this Codex chat, using local CPU inference. No hosted TabPFN inference service was used. Internet access was used for installing packages and downloading the checkpoint.

## Location and files

Project root: `/Users/luojialei/.codex/.chatgpt-projects/g-p-6ad498ba1d3081918927dd5c9fe245ed`.

- Executed code: `outputs/tabpfn_pilot.py`.
- Environment: `work/tabpfn-py312/`, created separately from existing Python installations.
- Downloaded checkpoint: `work/model-cache/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`.
- Results: `outputs/pilot_results.csv`.
- Plot: `outputs/pilot_probabilities.png`.
- Settings: `outputs/pilot_metadata.json`.
- Installed package snapshot: `outputs/requirements-pilot.txt`.
- Notebook: `outputs/tabpfn_pilot.ipynb`. This is an unexecuted wrapper that runs the script and displays its saved results. The script was executed; the notebook itself was not.

No UAI manuscript or paper was created. Console output was returned in the chat tool record; a separate full console log was not saved.

## Python clarification

The initial check used `python3`, resolving to `/usr/local/bin/python3`, version 3.7.5. A later check found that `python` resolves to `/Users/luojialei/miniforge3/bin/python`, version 3.12.12; `/usr/local/bin/python3.10` is version 3.10.4. Shell startup and environment activation can change resolution, so these checks do not prove what an independently opened user Terminal selects.

The actual pilot used the bundled Python 3.12.14 to create a separate environment, and ran with:

```sh
work/tabpfn-py312/bin/python outputs/tabpfn_pilot.py
```

Existing Python installations were not upgraded or replaced. Synced files under sources/ were not changed.

## Why V2

The available execution architecture reported x86_64. During installation, the package resolver backtracked from TabPFN 9.2.0 to 6.4.1 and selected PyTorch 2.2.2. NumPy and several numerical/plotting dependencies were then pinned to compatible versions; pip check reported no broken requirements.

V2 was explicitly chosen as a pragmatic checkpoint for a first runnable pilot. This was not a comparison of checkpoints, does not establish that V2 is best, and does not establish that all newer models are incompatible. Package version 6.4.1 and model version V2 are different version numbers. The cohort should agree on a package/checkpoint combination before treating it as shared infrastructure.

## Experimental scope

The original conditional probability is sigmoid(2x), with X standard normal. There are 256 context rows and 512 independently sampled evaluation inputs. One reference context, one independent clean context, and two label-corrupted contexts were evaluated with two ensemble estimators and seed 42. Corrupted contexts share reference X rows. Nominal flip probabilities 0.1 and 0.3 yielded realised flip fractions 0.1171875 and 0.32421875.

Each classification prediction is a probability vector over labels. KL is summed over the two labels and then averaged over the same independent evaluation inputs. Probabilities are clipped at 1e-12 and renormalised for KL/log loss. The run does not average over repeated contexts or seeds and does not estimate the project brief's full expectation over repeatedly generated datasets.

The pilot computed both KL directions against the reference and truth, Jensen–Shannon divergence against the reference, squared probability distance, expected binary Brier loss under known truth, and observed test log loss. It did not implement Wasserstein, TV, Hellinger, CRPS, MMD, energy score, calibration, coverage or PIT.

The independent clean context was closer to truth than the reference. Increasing the two tested noise levels increased candidate/reference KL. These are observations from one pilot, not established general results.

## Desktop relocation

On 19 October 2026 the outputs and model/cache folders moved to `/Users/luojialei/Desktop/ChatGPT/Codex/Cohort Project`. The outputs paths above describe the original run location. The isolated Python environment remains at the original path and is linked from the Desktop folder, avoiding relocation of its absolute-path entry points. The original outputs path is now a compatibility link. Synced sources were not moved or edited.

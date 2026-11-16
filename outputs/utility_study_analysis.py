from pathlib import Path
import csv
import json
import os
import shutil
ROOT = Path('/Users/luojialei/Desktop/ChatGPT/Codex/Cohort Project')
OUT = ROOT/'outputs/utility-study-2026-11-16'
os.environ['MPLCONFIGDIR'] = str(ROOT/'work/matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows = list(csv.DictReader((OUT/'per_seed_results.csv').open()))
assert len(rows)==70
lookup = {(int(r['seed']),r['condition']):r for r in rows}
assert len(lookup)==70
data=np.load(OUT/'data_and_predictions.npz')
for seed in range(42,52):
    reference=lookup[seed,'reference']
    oracle=lookup[seed,'oracle']
    assert float(reference['kl_candidate_reference'])==0
    assert abs(float(oracle['expected_excess_log_loss']))<1e-10
    for condition in ['reference','independent_clean','label_noise_0.10','label_noise_0.30','label_noise_0.50']:
        r=lookup[seed,condition]
        assert float(r['expected_log_loss'])+1e-10>=float(oracle['expected_log_loss'])
        assert float(r['expected_binary_brier'])+1e-10>=float(oracle['expected_binary_brier'])
        assert data[f'seed_{seed}_{condition}_probabilities'].shape==(512,2)

lines=['# Selected cases and the next research question','',
    'Cases were selected after inspecting the ten-seed results. They are exploratory illustrations, not independent confirmation or evidence that noise generally helps. No further model fitting was performed.','',
    '## Case 1: disagreement rises while expected utility improves (seed 43)','',
    '| Context | KL(candidate || reference) | Expected log loss | Expected binary Brier | Observed accuracy |',
    '|---|---:|---:|---:|---:|']
for name in ['reference','independent_clean','label_noise_0.10','label_noise_0.30']:
    r=lookup[43,name]
    lines.append('| '+name+' | '+' | '.join(f'{float(r[k]):.5f}' for k in ['kl_candidate_reference','expected_log_loss','expected_binary_brier','accuracy'])+' |')
lines += ['',
    'The reference is not the oracle. Both an independent clean context and the 10%-corrupted context improve expected log loss relative to the reference in this seed while having positive reference disagreement. This is not an artefact of realised test labels: expected log loss integrates Y under the known original conditional truth at each sampled test input. Monte Carlo input uncertainty and finite-context variation remain.',
    'A possible mechanism is that corruption moves an overconfident finite-sample forecast toward truth. The saved curves let us inspect that hypothesis; this run does not establish that mechanism or a general regularisation benefit.','',
    '## Case 2: accuracy is unchanged while probability quality deteriorates (seed 48)','',
    '| Context | Observed accuracy | Expected log loss | Expected binary Brier |',
    '|---|---:|---:|---:|']
for name in ['reference','label_noise_0.10','label_noise_0.30']:
    r=lookup[48,name]
    lines.append('| '+name+' | '+' | '.join(f'{float(r[k]):.5f}' for k in ['accuracy','expected_log_loss','expected_binary_brier'])+' |')
ref=data['seed_48_reference_probabilities'].argmax(axis=1)
noisy=data['seed_48_label_noise_0.30_probabilities'].argmax(axis=1)
same=int(np.sum(ref==noisy))
lines += ['',f'The reference and 30%-noise context have the same number of correct test labels. Their hard predictions agree at {same}/512 inputs; equal accuracy does not generally imply identical decisions.', '',
    '## Derivation suggested by the experiment','',
    'Write p(x)=P(Y=1|X=x). If labels are independently flipped with probability eta, the corrupted-population conditional is', '',
    '    p_eta(x) = (1-eta)p(x) + eta(1-p(x)) = eta + (1-2eta)p(x).', '',
    'Thus p_eta(x)-1/2=(1-2eta)(p(x)-1/2). For eta<1/2, its ideal population decision boundary is unchanged. Accuracy can therefore remain high even when predicted probabilities shrink toward 1/2. Finite TabPFN decisions can differ because it learns from a finite context.', '',
    'If a predictor exactly returns p_eta, its original-population binary Brier regret is eta^2 E_X[(1-2p(X))^2]. Its expected excess log loss is E_X KL(Bernoulli(p(X)) || Bernoulli(p_eta(X))). These are nonnegative and vanish at eta=0. They compare against original truth, not against a finite reference model.', '',
    'Observed improvements relative to the finite reference do not contradict these oracle identities: reference predictions are not exactly p and the corrupted-context TabPFN is not exactly p_eta.', '',
    '## Progress check and next bounded experiment','',
    '- [x] Reproduce the pilot with its original model and package.',
    '- [x] Repeat ten seeds and save paired utility measurements.',
    '- [x] Inspect a finite-reference counterexample and an accuracy-insensitivity case.',
    '- [x] Connect the observed pattern to the symmetric-noise conditional formula.',
    '- [ ] Next: remove one input region from a 256-row candidate context while keeping the reference and original test distribution fixed. Use rejection sampling to keep candidate size 256, and include an independent full-population clean context of size 256. Report original-truth log/Brier regret both overall and inside the removed region. This isolates coverage loss from training sample count.',
    '- [ ] Repeat across seeds before interpreting the coverage result. Only then decide whether to introduce a learned synthetic generator or a different DGP.', '',
    'The point of this next intervention is to test whether a global average hides a concentrated utility failure. No diagnostic is declared reliable or given a pass/fail threshold from the present ten seeds.', '']
(OUT/'CASE_STUDIES.md').write_text('\n'.join(lines))
fig, axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
for ax,seed in zip(axes,[43,48]):
    x=data[f'seed_{seed}_test_x'][:,0]; order=np.argsort(x)
    ax.plot(x[order],data[f'seed_{seed}_truth_p'][order],'k-',linewidth=2,label='Original truth')
    for name,label in [('reference','Reference'),('independent_clean','Independent clean'),('label_noise_0.10','10% label noise'),('label_noise_0.30','30% label noise')]:
        ax.plot(x[order],data[f'seed_{seed}_{name}_probabilities'][order,1],label=label,alpha=.85)
    ax.set(xlabel='x',ylabel='P(Y=1 | x)',ylim=(-.02,1.02),title=f'Post-hoc case: seed {seed}')
    ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.savefig(OUT/'case_probabilities.png',dpi=160)
plt.close(fig)
report=(OUT/'REPORT.md').read_text().replace('- [ ] Inspect representative successes and counterexamples before choosing the next intervention.', '- [x] Inspect representative successes and counterexamples; see CASE_STUDIES.md.')
report += '\nSee CASE_STUDIES.md and case_probabilities.png for the selected seed-43 and seed-48 cases and the next experiment design.\n'
(OUT/'REPORT.md').write_text(report)
shutil.copy2(ROOT/'outputs/utility-study-launch.log',OUT/'run.log')
checks={'seed_condition_rows':len(rows),'unique_seed_conditions':len(lookup),'all_probability_arrays_correct_shape':True,'oracle_expected_loss_lower_bounds_checked':True,'reference_self_KL_zero_checked':True,'log_regret_identity_checked_during_run':True}
(OUT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
print('\n'.join(lines))
print('All verification checks passed.')

"""Repeated known-truth TabPFN study; run with the original pilot environment."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
os.environ['TABPFN_MODEL_CACHE_DIR'] = str(ROOT / 'work/model-cache')
os.environ['HF_HOME'] = str(ROOT / 'work/huggingface')
os.environ['MPLCONFIGDIR'] = str(ROOT / 'work/matplotlib')
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import csv
import hashlib
import json
import platform
import time
from importlib.metadata import version
import numpy as np
import torch
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

OUT = ROOT / 'outputs/utility-study-2026-11-16'
CHECKPOINT = ROOT / 'work/model-cache/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt'
SEEDS = list(range(42, 52))
N_CONTEXT, N_TEST, MODEL_SEED = 256, 512, 42

def sample(rng, n):
    x = rng.normal(size=(n, 1))
    return x, rng.binomial(1, expit(2*x[:, 0]))

def norm(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1)
    return p / p.sum(axis=1, keepdims=True)

def kl(a, b):
    a, b = norm(a), norm(b)
    return float(np.mean(np.sum(a*np.log(a/b), axis=1)))

def predict(x, y, tx):
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, model_path=str(CHECKPOINT), device='cpu',
        n_estimators=2, random_state=MODEL_SEED,
    )
    model.fit(x, y)
    pred = model.predict_proba(tx)
    assert np.array_equal(model.classes_, [0, 1])
    assert pred.shape == (len(tx), 2) and np.isfinite(pred).all()
    assert np.allclose(pred.sum(axis=1), 1, atol=1e-5)
    return pred

def measure(pred, reference, p, y):
    q = norm(pred)
    truth = np.column_stack([1-p, p])
    positive = q[:, 1]
    label = q.argmax(axis=1)
    entropy = float(np.mean(-np.sum(norm(truth)*np.log(norm(truth)), axis=1)))
    expected_log = float(np.mean(-np.sum(truth*np.log(q), axis=1)))
    brier_regret = float(np.mean((positive-p)**2))
    brier_oracle = float(np.mean(p*(1-p)))
    excess_log = kl(truth, q)
    assert np.isclose(expected_log-entropy, excess_log, atol=1e-10)
    result = {
        'accuracy': float(np.mean(label == y)),
        'expected_accuracy': float(np.mean(np.where(label == 1, p, 1-p))),
        'observed_log_loss': float(np.mean(-np.log(q[np.arange(len(y)), y]))),
        'expected_log_loss': expected_log,
        'expected_excess_log_loss': excess_log,
        'observed_binary_brier': float(np.mean((positive-y)**2)),
        'expected_binary_brier': brier_oracle+brier_regret,
        'binary_brier_regret': brier_regret,
        'kl_candidate_reference': kl(pred, reference),
        'kl_reference_candidate': kl(reference, pred),
        'js_candidate_reference': .5*kl(pred, (pred+reference)/2)+.5*kl(reference, (pred+reference)/2),
        'squared_probability_distance': float(np.mean(np.sum((pred-reference)**2, axis=1))),
    }
    assert all(np.isfinite(value) for value in result.values())
    return result

def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    started = time.perf_counter()
    metadata = {
        'seeds': SEEDS, 'model_seed': MODEL_SEED, 'n_context': N_CONTEXT, 'n_test': N_TEST,
        'process': 'X ~ Normal(0,1); Y|X=x ~ Bernoulli(sigmoid(2x))',
        'model': 'TabPFN V2; CPU; 2 estimators; 4 torch threads',
        'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        'python': platform.python_version(),
        'versions': {name: version(name) for name in ['tabpfn','torch','numpy','scipy','scikit-learn']},
        'design': 'Each seed independently samples reference, independent clean context and test set. Noise contexts share reference X and nested label flips. All conditions share the same test set within a seed. Ensemble seed stays 42.',
        'conventions': 'Natural logs; KL over labels then mean over original-population test inputs; probability floor 1e-12. Brier uses scalar binary convention. Expected scores integrate Y analytically but average X by Monte Carlo.',
        'limitations': 'Ten data seeds; one DGP, context size and fixed probe/checkpoint. Descriptive variability, no significance claims or calibrated diagnostic thresholds. Corrupted contexts are controlled interventions, not learned synthetic generators.',
    }
    (OUT/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    rows, arrays = [], {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x, y = sample(rng, N_CONTEXT)
        cx, cy = sample(rng, N_CONTEXT)
        tx, ty = sample(rng, N_TEST)
        p = expit(2*tx[:, 0])
        flips = rng.uniform(size=N_CONTEXT)
        reference = predict(x, y, tx)
        conditions = [('reference', 0., x, y), ('independent_clean', 0., cx, cy)]
        conditions += [(f'label_noise_{eta:.2f}', eta, x, np.where(flips < eta, 1-y, y)) for eta in [.1, .3, .5]]
        for key, value in {'reference_x':x, 'reference_y':y, 'clean_x':cx, 'clean_y':cy, 'test_x':tx, 'test_y':ty, 'truth_p':p, 'flip_uniforms':flips}.items():
            arrays[f'seed_{seed}_{key}'] = value
        for name, eta, xx, yy in conditions:
            pred = reference if name == 'reference' else predict(xx, yy, tx)
            arrays[f'seed_{seed}_{name}_probabilities'] = pred
            rows.append(dict(seed=seed, condition=name, flip_probability=eta,
                actual_flip_fraction=float(np.mean(yy != y)) if name.startswith('label_noise') else 0.,
                **measure(pred, reference, p, ty)))
        for name, pred in [('oracle', np.column_stack([1-p,p])), ('constant_0.5', np.full((N_TEST,2), .5))]:
            rows.append(dict(seed=seed, condition=name, flip_probability=0., actual_flip_fraction=0., **measure(pred, reference, p, ty)))
        with (OUT/'per_seed_results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        print(f'Completed seed {seed}: {SEEDS.index(seed)+1}/{len(SEEDS)}', flush=True)
    np.savez_compressed(OUT/'data_and_predictions.npz', **arrays)
    names = list(dict.fromkeys(r['condition'] for r in rows))
    keys = [k for k in rows[0] if k not in ['seed','condition']]
    summaries = []
    for name in names:
        group = [r for r in rows if r['condition'] == name]
        for key in keys:
            values = np.array([r[key] for r in group])
            summaries.append(dict(condition=name, metric=key, n=len(values), mean=values.mean(), sd=values.std(ddof=1), minimum=values.min(), maximum=values.max()))
    with (OUT/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    def stat(name, key):
        r = next(r for r in summaries if r['condition']==name and r['metric']==key)
        return f"{r['mean']:.5f} ± {r['sd']:.5f}"
    lookup = {(r['seed'],r['condition']):r for r in rows}
    clean_better = sum(lookup[s,'independent_clean']['expected_excess_log_loss'] < lookup[s,'reference']['expected_excess_log_loss'] for s in SEEDS)
    monotone_kl = sum(all(lookup[s,a]['kl_candidate_reference'] <= lookup[s,b]['kl_candidate_reference'] for a,b in zip(names[1:5], names[2:5])) for s in SEEDS)
    monotone_log = sum(all(lookup[s,a]['expected_log_loss'] <= lookup[s,b]['expected_log_loss'] for a,b in zip(['reference','label_noise_0.10','label_noise_0.30'], ['label_noise_0.10','label_noise_0.30','label_noise_0.50'])) for s in SEEDS)
    # Reproduce saved seed-42 measurements without rerunning or changing the old pilot.
    with (ROOT/'outputs/pilot_results.csv').open() as f:
        old = list(csv.DictReader(f))
    reproduction = []
    for r in old:
        for key in ['kl_candidate_reference','expected_binary_brier','observed_log_loss']:
            reproduction.append(abs(float(r[key])-lookup[42,r['condition']][key]))
    max_difference = max(reproduction)
    lines = ['# Controlled downstream-utility study — 16 November 2026', '',
        '## Pipeline and progress checks', '',
        '- [x] Install and verify local TabPFN (Iris smoke test).',
        '- [x] Fix one environment/checkpoint: original TabPFN 6.4.1 / V2 checkpoint; no mixing with Iris scores.',
        '- [x] Repeat the known-truth controlled study across ten data seeds (42–51).',
        '- [x] Measure actual predictive utility alongside context disagreement; add oracle and uninformative controls.',
        '- [x] Save per-seed data, probabilities, metrics, model hash and descriptive summaries.',
        '- [ ] Inspect representative successes and counterexamples before choosing the next intervention.',
        '- [ ] Extend to one new failure type or a learned synthetic-data generator; keep original-population evaluation fixed.',
        '- [ ] Expand replications and prespecify tolerances before claiming diagnostic reliability.', '',
        'The original ChatGPT checklist could not be recovered: its assistant messages are cached reference placeholders. This is an empirical continuation reconstructed from the local pilot and latest discussion.', '',
        '## Results', '', 'Mean ± sample SD across ten data seeds. This SD is variability across runs, not a confidence interval.', '',
        '| Context | Accuracy | Observed log loss | Expected log loss | Expected binary Brier | KL(candidate || reference) |',
        '|---|---:|---:|---:|---:|---:|']
    for name in names:
        lines.append('| '+name+' | '+' | '.join(stat(name,k) for k in ['accuracy','observed_log_loss','expected_log_loss','expected_binary_brier','kl_candidate_reference'])+' |')
    lines += ['', f'Independent clean beat reference in expected log loss in {clean_better}/10 runs. This compares two equally sized clean samples, not a superior data-generation method.',
        f'Candidate/reference KL was nondecreasing along independent-clean → 10% → 30% → 50% noise in {monotone_kl}/10 runs. The independent-clean baseline differs in its inputs as well as labels.',
        f'Expected log loss was nondecreasing along reference → 10% → 30% → 50% noise in {monotone_log}/10 runs.',
        f'Maximum absolute difference from the saved seed-42 pilot across four original conditions and three key metrics: {max_difference:.3g}. Four CPU threads are now explicitly fixed; no exact bitwise-reproduction claim.', '',
        '## Interpretation and next decision', '',
        'Prioritise expected loss against the original truth when studying utility. Accuracy can conceal probability deterioration: symmetric label noise gives p_eta(x)=eta+(1-2eta)p(x), preserving the ideal Bayes boundary for eta<0.5 while shrinking probabilities toward 0.5. A finite TabPFN may also change its decision boundary.',
        'Reference disagreement is a different target. The reference has zero disagreement with itself but positive truth error. An independent clean context may improve truth risk despite nonzero reference disagreement. Neither disagreement nor one clean draw is a pass/fail threshold.',
        'At 50% corruption, labels are independent of X in the corrupted population. Finite training samples can still induce spurious predictive variation; the original evaluation population retains its predictive signal.',
        'Use the saved per-seed comparisons to select a concrete case to inspect next. If studying failure modes, a focused next extension is input-region removal, with utility reported both overall and within the removed region. Do not infer metric reliability from a monotonic aggregate trend alone.', '',
        '## Metric targets', '',
        'For original truth P_x, reference F_x and candidate G_x, candidate/reference KL is mean_x KL(G_x||F_x). Inputs are independent draws from the original P_X. This is not the label-averaged log-loss regret.',
        'Expected excess log loss is mean_x KL(P_x||G_x). Expected binary Brier is mean_x[(g(x)-p(x))^2+p(x)(1-p(x))]; its regret is mean_x(g-p)^2. Expected scores integrate over Y exactly at the sampled test inputs. Observed scores use the realised test labels.',
        'The oracle minimises conditional expected proper loss. It need not beat every candidate on every finite observed-label sample. Constant-0.5 is an uninformative benchmark, not a fitted TabPFN.', '',
        '## Scope', '', metadata['limitations'], '',
        'No original outputs were overwritten. Inference used only the existing local checkpoint; no new account, network download or hosted inference was needed.', '',
        '## Files', '',
        '- per_seed_results.csv: one row per seed/condition.',
        '- summary.csv: means, SDs and ranges for each metric.',
        '- data_and_predictions.npz: full contexts, evaluation data, truth and model probabilities.',
        '- metadata.json: exact environment, checkpoint hash and design.',
        '- utility_overview.png: per-seed points and mean ± SD.',
        '- run.log: execution record.', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    fig, axes = plt.subplots(2,2,figsize=(12,8), constrained_layout=True)
    plot_names = names[:5]
    for ax, key, label in zip(axes.ravel(), ['accuracy','expected_log_loss','expected_binary_brier','kl_candidate_reference'], ['Observed accuracy ↑','Expected log loss ↓','Expected binary Brier ↓','KL(candidate || reference)']):
        for j,name in enumerate(plot_names):
            vals = [r[key] for r in rows if r['condition']==name]
            ax.scatter(j+np.linspace(-.1,.1,len(vals)), vals, alpha=.6,s=18)
            ax.errorbar(j,np.mean(vals),yerr=np.std(vals,ddof=1),fmt='ko',capsize=4)
        if key != 'kl_candidate_reference':
            for name,color in [('oracle','green'),('constant_0.5','gray')]:
                baseline = np.mean([r[key] for r in rows if r['condition']==name])
                ax.axhline(baseline,color=color,linestyle='--',label=name)
            ax.legend(fontsize=8)
        ax.set_xticks(range(5), ['Reference','Clean','10% flips','30% flips','50% flips'],rotation=15)
        ax.set_title(label); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Controlled TabPFN utility: ten data seeds; one fixed V2 probe')
    fig.savefig(OUT/'utility_overview.png', dpi=160)
    plt.close(fig)
    metadata['elapsed_seconds'] = time.perf_counter()-started
    (OUT/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('\n'.join(lines[lines.index('## Results'):lines.index('## Interpretation and next decision')]), flush=True)
    print(f'Finished in {metadata["elapsed_seconds"]:.1f}s; outputs: {OUT}',flush=True)

if __name__ == '__main__':
    main()

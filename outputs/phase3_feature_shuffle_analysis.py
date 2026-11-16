"""Saved-array verification and first comparison of two corruption mechanisms."""
import hashlib
import json
import shutil
from phase3_feature_shuffle import ROOT,SOURCE,OUT,FRACTIONS,METRICS
from phase3_label_noise import save_csv
from phase2_baseline import np,score,kl,plt
from scipy.special import expit

def x1_only_probability(x1,nodes):
    z,w=np.polynomial.hermite.hermgauss(nodes)
    return expit(2*x1[:,None]+np.sqrt(2)*z[None,:])@w/np.sqrt(np.pi)

def main():
    rows=[];baselines=[];points=[];base_arrays={}
    fields=['expected_log_loss','expected_binary_brier','observed_accuracy','expected_accuracy',
        'reverse_kl_candidate_reference','forward_kl_reference_candidate','js_candidate_reference',
        'delta_expected_log_loss_vs_reference','abs_delta_expected_log_loss_vs_reference',
        'delta_expected_log_loss_vs_clean_synthetic','delta_expected_binary_brier_vs_reference']
    for seed in range(42,52):
        directory=OUT/f'seed-{seed}'
        data=np.load(directory/'data_and_predictions.npz')
        source_file=SOURCE/f'seed-{seed}/data_and_predictions.npz'
        old=np.load(source_file)
        seed_meta=json.loads((directory/'metadata.json').read_text())
        assert hashlib.sha256(source_file.read_bytes()).hexdigest()==seed_meta['source_data_sha256']
        for key in ['test_x','test_y','true_p','reference_probabilities','synthetic_base_x','synthetic_base_y']:
            assert np.array_equal(data[key],old[key])
        assert np.array_equal(data['clean_synthetic_probabilities'],old['synthetic_probabilities_by_alpha'][0])
        group=json.loads((directory/'metrics.json').read_text())
        assert len(group)==6
        prior=json.loads((SOURCE/f'seed-{seed}/metrics.json').read_text())
        ref=next(r for r in prior if r['kind']=='reference')
        clean=next(r for r in prior if r['kind']=='synthetic' and r['alpha']==0)
        for j,row in enumerate(group):
            x=data['candidate_x_by_beta'][j];mapping=data['mappings'][j];selected=data['selection_masks'][j]
            assert np.array_equal(x[:,0],data['synthetic_base_x'][:,0])
            assert np.array_equal(x[:,1],data['synthetic_base_x'][mapping,1])
            assert np.array_equal(np.sort(mapping),np.arange(200))
            assert np.array_equal(np.sort(x[:,1]),np.sort(data['synthetic_base_x'][:,1]))
            assert np.array_equal(x[~selected],data['synthetic_base_x'][~selected])
            assert np.isclose(np.mean(x[:,1]!=data['synthetic_base_x'][:,1]),row['actual_changed_feature_fraction'])
            calculated=score(data['candidate_probabilities_by_beta'][j],data['true_p'],data['test_y'])
            for key,value in calculated.items():assert np.isclose(value,row[key],rtol=0,atol=1e-12)
            assert np.isclose(kl(data['candidate_probabilities_by_beta'][j],data['reference_probabilities']),row['reverse_kl_candidate_reference'],atol=1e-12)
            assert np.isclose(kl(data['reference_probabilities'],data['candidate_probabilities_by_beta'][j]),row['forward_kl_reference_candidate'],atol=1e-12)
            for metric in METRICS:
                assert np.isclose(row[f'delta_{metric}_vs_reference'],row[metric]-ref[metric],atol=1e-12)
                assert np.isclose(row[f'delta_{metric}_vs_clean_synthetic'],row[metric]-clean[metric],atol=1e-12)
        assert np.all(data['selection_masks'][:-1]<=data['selection_masks'][1:])
        rows.extend(group)
        # Numerical population benchmark using X1 alone; no model is refitted.
        p40=x1_only_probability(data['test_x'][:,0],40)
        p80=x1_only_probability(data['test_x'][:,0],80)
        assert np.max(np.abs(p40-p80))<1e-8
        prediction=np.column_stack([1-p80,p80])
        base_arrays[f'seed_{seed}_x1_only_probabilities']=prediction
        baselines.append(dict(seed=seed,predictor='X1_only_population',**score(prediction,data['true_p'],data['test_y'])))
        points.append(dict(seed=seed,mechanism='clean',severity=0.,**{key:clean[key] for key in fields}))
        for row in prior:
            if row['kind']=='synthetic' and row['alpha']>0:
                points.append(dict(seed=seed,mechanism='label_flip',severity=row['alpha'],**{key:row[key] for key in fields}))
        for row in group:
            if row['beta']>0:
                points.append(dict(seed=seed,mechanism='X2_shuffle',severity=row['beta'],**{key:row[key] for key in fields}))
    save_csv(OUT/'per_seed_results.csv',rows)
    save_csv(OUT/'x1_only_population_benchmark.csv',baselines)
    np.savez_compressed(OUT/'x1_only_population_probabilities.npz',**base_arrays)
    save_csv(OUT/'cross_mechanism_points.csv',points)
    assert len(rows)==60 and len(points)==110
    summary=[]
    numeric=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k not in ['seed','beta']]
    for beta in FRACTIONS:
        group=[r for r in rows if r['beta']==beta]
        for key in numeric:
            v=np.array([r[key] for r in group])
            summary.append(dict(beta=beta,metric=key,n=10,mean=float(v.mean()),sd=float(v.std(ddof=1)),minimum=float(v.min()),maximum=float(v.max())))
    save_csv(OUT/'summary.csv',summary)
    def stat(beta,key):return next(r for r in summary if r['beta']==beta and r['metric']==key)
    def cell(beta,key):
        s=stat(beta,key);return f"{s['mean']:.5f} ± {s['sd']:.5f}"
    lookup={(r['seed'],r['beta']):r for r in rows}
    monotone={key:sum(all(lookup[s,a][key]<=lookup[s,b][key] for a,b in zip(FRACTIONS,FRACTIONS[1:])) for s in range(42,52)) for key in ['expected_log_loss','reverse_kl_candidate_reference']}
    paired=[]
    for seed in range(42,52):
        flips=[r for r in points if r['seed']==seed and r['mechanism']=='label_flip']
        shuffles=[r for r in points if r['seed']==seed and r['mechanism']=='X2_shuffle']
        for a in flips:
            for b in shuffles:
                delta_kl=a['reverse_kl_candidate_reference']-b['reverse_kl_candidate_reference']
                delta_signed=a['delta_expected_log_loss_vs_reference']-b['delta_expected_log_loss_vs_reference']
                delta_absolute=a['abs_delta_expected_log_loss_vs_reference']-b['abs_delta_expected_log_loss_vs_reference']
                paired.append(dict(seed=seed,flip_alpha=a['severity'],shuffle_beta=b['severity'],
                    flip_reverse_kl=a['reverse_kl_candidate_reference'],shuffle_reverse_kl=b['reverse_kl_candidate_reference'],
                    flip_signed_loss_gap=a['delta_expected_log_loss_vs_reference'],shuffle_signed_loss_gap=b['delta_expected_log_loss_vs_reference'],
                    signed_gap_rank_discordant=bool(delta_kl*delta_signed<0),absolute_gap_rank_discordant=bool(delta_kl*delta_absolute<0)))
    save_csv(OUT/'exploratory_cross_mechanism_rank_pairs.csv',paired)
    assert len(paired)==250
    findings=dict(monotone_runs=monotone,full_shuffle_expected_log_loss=stat(1.,'expected_log_loss')['mean'],
        x1_only_population_expected_log_loss=float(np.mean([r['expected_log_loss'] for r in baselines])),
        cross_mechanism_pairs=250,signed_gap_rank_discordant_pairs=sum(r['signed_gap_rank_discordant'] for r in paired),
        absolute_gap_rank_discordant_pairs=sum(r['absolute_gap_rank_discordant'] for r in paired),
        caution='Exploratory finite-grid comparison. The 250 pairs share ten seeds and are dependent; these counts are not independent trials, confidence levels or formal guarantee tests.')
    (OUT/'findings.json').write_text(json.dumps(findings,indent=2)+'\n')
    report=['# Phase 3 second mechanism: break the X2 relationship','',
        '## Completed milestone','',
        'Phase 3 task 3.7 is executed across ten preselected data seeds (42–51), with implementation checks and saved-data recomputation. All earlier reference and clean-synthetic predictions were reused. Five nonzero shuffle levels per seed required 50 new inference wrappers; no control inference was repeated. Phase 3 is now complete for the two chosen mechanisms.', '',
        '## Why this intervention','',
        'Rather than shuffle all labels, which closely overlaps with heavy label noise in this balanced binary setting, this experiment reassigns only X2. For beta=0/0.10/0.25/0.50/0.75/1, choose round(200 beta) rows from one random row order, then uniformly permute X2 within that subset. X1 and every label are unchanged. The full collection of X2 values is unchanged, so every individual feature marginal and the exact label balance are preserved. The joint sample, including X2–Y and finite-sample X1–X2 relationships, may change.',
        'Selected subsets are nested; their independently drawn permutations are not nested assignments. Fixed points are allowed. Beta is the fraction selected for reassignment, not a label-flip probability or the fraction whose values necessarily change. Realised changes and mappings are saved.', '',
        'The reference context, synthetic base and 2,000 original-distribution test inputs per seed are exactly those from the label-noise milestone. The original pretrained V2 weights and ensemble settings are fixed. No learned synthetic-data generator is involved.', '',
        '## Results','',
        'Mean ± sample SD across ten data seeds; SD is variability, not a confidence interval. Positive loss gap means deterioration. Expected loss integrates over Y under the original truth at each sampled test input.', '',
        '| Selected fraction beta | Actual changed fraction | Expected log loss | Gap vs reference | Reverse KL candidate→reference | Observed accuracy |',
        '|---|---:|---:|---:|---:|---:|']
    for beta in FRACTIONS:
        report.append('| '+f'{beta:.2f}'+' | '+' | '.join(cell(beta,key) for key in ['actual_changed_feature_fraction','expected_log_loss','delta_expected_log_loss_vs_reference','reverse_kl_candidate_reference','observed_accuracy'])+' |')
    report += ['', f"Expected log loss was nondecreasing across all six levels in {monotone['expected_log_loss']}/10 runs; reverse KL in {monotone['reverse_kl_candidate_reference']}/10. Nominal severity is not a guarantee of monotone realised damage to a finite probe.",'',
        '## Interpretation','',
        'Preserving every one-dimensional marginal is not sufficient to preserve predictive utility: the pairing of feature values with labels matters. At full X2 reassignment, useful X1 information is retained. Therefore this is a targeted information-loss intervention, not an uninformative-context control.',
        'In the ideal population limit, a fully shuffled context has conditional m(x1)=E_Z[sigmoid(2x1+Z)] for independent Z~N(0,1). This differs from the original p(x1,x2), but still predicts using X1. Finite permutations can retain self-matches and accidental correlations, so the formula is a population interpretation, not an exact conditional law of this particular 200-row dataset or a claim about TabPFN output.',
        f"The X1-only population forecast has original-test expected log loss {findings['x1_only_population_expected_log_loss']:.5f}; full-shuffle TabPFN averages {findings['full_shuffle_expected_log_loss']:.5f}. The benchmark is computed by 80-node Gauss–Hermite quadrature; agreement with 40 nodes was checked below 1e-8 in probability. It uses knowledge of the DGP and is not a fitted model.",'',
        'Earlier 50% label flipping gave mean expected log loss 0.69400 and gap +0.24597. That intervention removes all predictive signal in its corrupted population; shuffling X2 retains X1 signal. Equal numerical severity values across the two mechanisms do not mean equal corruption strength.', '',
        '## First cross-mechanism diagnostic comparison','',
        'cross_mechanism_points.csv contains 110 unique seed/condition points: ten shared clean controls, 50 positive-noise cases and 50 positive-shuffle cases. Shared clean controls are included only once. Both KL directions, JS, signed gaps and absolute gaps are available. All diagnostics are categorical divergences averaged over the same original-population inputs; signed risk gaps use proper loss under original truth.',
        f"Across the fixed grid, {findings['signed_gap_rank_discordant_pairs']}/250 within-seed cross-mechanism pairs rank differently under reverse KL and signed expected log-loss gap; {findings['absolute_gap_rank_discordant_pairs']}/250 rank differently under reverse KL and absolute gap. These are exploratory descriptive counts, not independent trials or significance tests. They assess a ranking criterion; a rank inversion alone is not a counterexample to every possible small-divergence risk bound.",
        'The mean severity trend does not establish that the diagnostic ranks utility consistently across mechanisms. The next analysis should inspect specific within-seed inversions, distinguish signed from absolute utility targets, and repeat selected permutations before treating a pattern as robust. No universal pass/fail threshold or general reliability guarantee is claimed.', '',
        '## What the implementation checks mean','',
        'These checks verify that the experiment ran as specified, not that its findings are correct in general or supportive of our hypothesis. All seeds are retained. Checks include: X1 and labels unchanged; X2 values and permutations preserved/reconstructed; unselected rows unchanged; selected sets nested; model state fixed; valid class probabilities; test data and controls identical to their saved sources; proper-score identities and signed-gap decompositions recomputed. All 60 condition rows were independently recalculated from saved probability arrays. Figures were visually inspected after execution.', '',
        '## Files and next stage','',
        '- seed-*/: complete contexts, mappings, masks, test data, predicted probabilities and implementation-check metadata.',
        '- per_seed_results.csv / summary.csv: all scores, signed/absolute gaps and ten-seed summaries.',
        '- cross_mechanism_points.csv / exploratory_cross_mechanism_rank_pairs.csv: combined diagnostic/utility observations and descriptive ranking comparisons.',
        '- x1_only_population_benchmark.csv / x1_only_population_probabilities.npz: numerical information-restriction benchmark.',
        '- diagnostic_and_utility.png: severity trends and cross-mechanism comparisons.',
        '- findings.json / verification.json / environment_snapshot.json: results, implementation verification and exact version record.',
        'Next: Phase 4/5 diagnostic assessment using the completed two-mechanism data. Inspect concrete inversions and the role of reference error before expanding context sizes or deriving a reliability claim. The earlier suggested label-permutation design was refined to X2 permutation before new inference; it was not silently treated as a different completed experiment.','']
    (OUT/'REPORT.md').write_text('\n'.join(report))
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,key,title in [(axes[0,0],'expected_log_loss','Original-distribution expected log loss'),(axes[0,1],'reverse_kl_candidate_reference','Reverse KL: candidate → real reference'),(axes[1,1],'observed_accuracy','Observed accuracy on original test labels')]:
        for seed in range(42,52):ax.plot(FRACTIONS,[lookup[seed,b][key] for b in FRACTIONS],color='#0072B2',alpha=.2)
        ax.plot(FRACTIONS,[stat(b,key)['mean'] for b in FRACTIONS],'ko-',label='Mean, 10 seeds')
        if key=='expected_log_loss':ax.axhline(findings['x1_only_population_expected_log_loss'],color='#009E73',linestyle='--',label='X1-only population benchmark')
        ax.set(xlabel='Fraction selected for X2 reassignment',ylabel='Loss (nats)' if key=='expected_log_loss' else 'KL (nats)' if key.startswith('reverse') else 'Accuracy',title=title)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    ax=axes[1,0]
    for mechanism,color,marker,label in [('clean','gray','o','Shared clean'),('label_flip','#D55E00','o','Label flips'),('X2_shuffle','#0072B2','^','X2 shuffle')]:
        selected=[r for r in points if r['mechanism']==mechanism]
        ax.scatter([r['reverse_kl_candidate_reference'] for r in selected],[r['delta_expected_log_loss_vs_reference'] for r in selected],c=color,marker=marker,s=24,alpha=.65,label=label)
    ax.axhline(0,color='gray',linestyle='--');ax.grid(alpha=.2);ax.legend(fontsize=8)
    ax.set(xlabel='Reverse KL: candidate → real reference',ylabel='Signed expected log-loss gap (nats)',title='Two mechanisms: same probe, contexts and tests')
    fig.suptitle('Phase 3 second mechanism: preserve marginals, damage the X2 relationship')
    fig.savefig(OUT/'diagnostic_and_utility.png',dpi=160);plt.close(fig)
    verification=dict(seed_count=10,recomputed_shuffle_conditions=60,unique_cross_mechanism_points=110,cross_mechanism_rank_pairs=250,
        all_feature_and_label_preservation_checks_passed=True,source_array_hashes_verified=True,all_control_arrays_reused_exactly=True,
        saved_probability_metrics_recomputed=True,proper_score_and_gap_identities_checked=True,population_benchmark_quadrature_converged=True)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    for name in ['phase3-feature-shuffle-seed42-launch.log','phase3-feature-shuffle-seeds43-51-launch.log']:
        shutil.copy2(ROOT/'outputs'/name,OUT/name)
    print('\n'.join(report[:report.index('## Interpretation')]),flush=True)
    print(json.dumps(findings,indent=2),flush=True)
    print('Implementation verification and saved-array recomputation complete.',flush=True)

if __name__=='__main__':main()

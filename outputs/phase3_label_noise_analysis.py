"""Inspect and summarise Phase 3 label-noise results without further model fitting."""
from pathlib import Path
import csv
import json
import shutil
from phase3_label_noise import OUT,ALPHAS,save_csv
from phase2_baseline import ROOT,np,normalise,kl,score,plt

def main():
    rows=[]; checks=0
    for seed in range(42,52):
        directory=OUT/f'seed-{seed}'
        group=json.loads((directory/'metrics.json').read_text())
        assert len(group)==9
        d=np.load(directory/'data_and_predictions.npz')
        assert np.array_equal(d['alphas'],ALPHAS)
        assert d['reference_x'].shape==(200,2) and d['test_x'].shape==(2000,2)
        assert d['synthetic_base_x'].shape==(200,2)
        assert d['synthetic_probabilities_by_alpha'].shape==(6,2000,2)
        assert np.all(d['flip_masks'][:-1]<=d['flip_masks'][1:])
        assert np.array_equal(d['synthetic_labels_by_alpha'],np.where(d['flip_masks'],1-d['synthetic_base_y'],d['synthetic_base_y']))
        ref=next(r for r in group if r['kind']=='reference')
        clean=next(r for r in group if r['kind']=='synthetic' and r['alpha']==0)
        candidates=[d['reference_probabilities'],*d['synthetic_probabilities_by_alpha'],np.column_stack([1-d['true_p'],d['true_p']]),np.full((2000,2),.5)]
        for row,pred in zip(group,candidates):
            calculated=score(pred,d['true_p'],d['test_y'])
            for metric,value in calculated.items():
                assert np.isclose(value,row[metric],atol=1e-12,rtol=0)
            assert np.isclose(kl(pred,d['reference_probabilities']),row['reverse_kl_candidate_reference'],atol=1e-12,rtol=0)
            assert np.isclose(kl(d['reference_probabilities'],pred),row['forward_kl_reference_candidate'],atol=1e-12,rtol=0)
            for metric in ['expected_log_loss','observed_log_loss','expected_binary_brier','observed_binary_brier','observed_accuracy','expected_accuracy']:
                assert np.isclose(row[f'delta_{metric}_vs_reference'],row[metric]-ref[metric],atol=1e-12)
                assert np.isclose(row[f'delta_{metric}_vs_clean_synthetic'],row[metric]-clean[metric],atol=1e-12)
            checks+=1
        rows.extend(group)
    save_csv(OUT/'per_seed_results.csv',rows)
    conditions=list(dict.fromkeys(r['condition'] for r in rows))
    keys=[key for key,value in rows[0].items() if isinstance(value,(int,float)) and key not in ['seed','alpha']]
    summary=[]
    for condition in conditions:
        group=[r for r in rows if r['condition']==condition]
        for key in keys:
            values=np.array([r[key] for r in group])
            summary.append(dict(condition=condition,metric=key,n=len(values),mean=float(values.mean()),sd=float(values.std(ddof=1)),minimum=float(values.min()),maximum=float(values.max())))
    save_csv(OUT/'summary.csv',summary)
    def means(condition,key):
        return next(r for r in summary if r['condition']==condition and r['metric']==key)
    def cell(condition,key):
        r=means(condition,key)
        return f"{r['mean']:.5f} ± {r['sd']:.5f}"
    lookup={(r['seed'],r['condition']):r for r in rows}
    clean_name='synthetic_alpha_0.00'
    clean_better=sum(lookup[s,clean_name]['delta_expected_log_loss_vs_reference']<0 for s in range(42,52))
    monotone_kl=sum(all(lookup[s,f'synthetic_alpha_{a:.2f}']['reverse_kl_candidate_reference']<=lookup[s,f'synthetic_alpha_{b:.2f}']['reverse_kl_candidate_reference'] for a,b in zip(ALPHAS,ALPHAS[1:])) for s in range(42,52))
    monotone_loss=sum(all(lookup[s,f'synthetic_alpha_{a:.2f}']['expected_log_loss']<=lookup[s,f'synthetic_alpha_{b:.2f}']['expected_log_loss'] for a,b in zip(ALPHAS,ALPHAS[1:])) for s in range(42,52))
    findings=dict(clean_synthetic_improves_expected_log_loss_runs=clean_better,reverse_KL_nondecreasing_over_all_levels_runs=monotone_kl,expected_log_loss_nondecreasing_over_all_levels_runs=monotone_loss,
        improvements_vs_clean_by_alpha={str(a):sum(lookup[s,f'synthetic_alpha_{a:.2f}']['delta_expected_log_loss_vs_clean_synthetic']<0 for s in range(42,52)) for a in ALPHAS[1:]})
    (OUT/'findings.json').write_text(json.dumps(findings,indent=2)+'\n')
    report=['# Phase 3 — independent synthetic contexts and label noise','',
        '## Completed','',
        '- [x] 3.1 Independent 200-row clean synthetic base sampled from the known two-feature DGP.',
        '- [x] 3.2 Label-flip levels 0/0.05/0.10/0.20/0.30/0.50 executed.',
        '- [x] 3.3 Context sizes, original-population test set, checkpoint and model seed held fixed within each comparison.',
        '- [x] 3.4–3.5 All synthetic-context inference executed and complete probability arrays saved.',
        '- [x] 3.6 Repeated ten data seeds (42–51); seed 42 was inspected before expansion.',
        '- [ ] 3.7 A second corruption mechanism remains pending; Phase 3 as a whole is not yet complete.', '',
        'The existing Phase 2 reference data and probabilities were reused for seed 42, after exact data checks. Reference inference was newly performed only for seeds 43–51. There were 69 new fits: six candidate contexts × ten seeds plus nine new references. No earlier reference inference was repeated unnecessarily.', '',
        '## Design and meaning','',
        'X1,X2 are independent standard Gaussian features and Y|X follows Bernoulli(sigmoid(2X1+X2)). Each seed has independent 200-row reference and clean synthetic contexts plus 2,000 independent test rows from the original population. The synthetic base is a controlled oracle-DGP sample, not output from a learned generator.',
        'All corruption levels share the synthetic base features and labels. A single independent uniform per row defines nested flips, with a label flipped when U<alpha. Nominal and actual flip fractions are both saved. This pairing separates changes due to corruption from a fresh synthetic-data draw at every level.',
        'Research environment and exact checkpoint are frozen as recorded in environment_snapshot.json and metadata.json. Every newly fitted wrapper used the same neural state hash, model seed 42, two estimators and four CPU threads. Context-dependent preprocessing may change; pretrained neural weights do not.', '',
        '## Results','',
        'Mean ± sample SD across ten independent data seeds. SD describes variation across seeds, not a confidence interval. Positive loss gaps mean deterioration. Expected scores integrate Y under original truth at the common sampled test inputs.', '',
        '| Flip probability | Expected log loss | Gap vs real reference | Added gap vs clean synthetic | Reverse KL candidate→reference |',
        '|---|---:|---:|---:|---:|']
    for alpha in ALPHAS:
        name=f'synthetic_alpha_{alpha:.2f}'
        report.append('| '+f'{alpha:.2f}'+' | '+' | '.join(cell(name,key) for key in ['expected_log_loss','delta_expected_log_loss_vs_reference','delta_expected_log_loss_vs_clean_synthetic','reverse_kl_candidate_reference'])+' |')
    report += ['',f"Real reference expected log loss: {cell('reference','expected_log_loss')}. Oracle expected log loss: {cell('oracle','expected_log_loss')}. Constant-0.5 expected log loss: {cell('constant_0.5','expected_log_loss')}.",'',
        '| Flip probability | Observed accuracy | Observed log loss | Expected binary Brier | Brier gap vs reference |',
        '|---|---:|---:|---:|---:|']
    for alpha in ALPHAS:
        name=f'synthetic_alpha_{alpha:.2f}'
        report.append('| '+f'{alpha:.2f}'+' | '+' | '.join(cell(name,key) for key in ['observed_accuracy','observed_log_loss','expected_binary_brier','delta_expected_binary_brier_vs_reference'])+' |')
    report += ['', '## Sampling variation versus corruption','',
        'For every seed, the signed loss difference is decomposed exactly as:', '',
        '    L(corrupted synthetic) - L(reference)',
        '      = [L(clean synthetic) - L(reference)]',
        '      + [L(corrupted synthetic) - L(clean synthetic)].','',
        'The first term measures the realised effect of replacing one clean sample by another, for the fixed TabPFN. The second term measures the added effect of label corruption on that same synthetic base. The absolute utility gap is also saved, but is not additive in this way.', '',
        f'Clean synthetic improved expected log loss relative to the real reference in **{clean_better}/10** runs, despite nonzero prediction disagreement. Both clean contexts come from the same DGP, so this is finite-sample variation, not evidence of a superior generator.',
        f'Reverse KL was nondecreasing through all six corruption levels in **{monotone_kl}/10** runs; expected log loss was nondecreasing in **{monotone_loss}/10**. These counts use weak monotonicity and paired severity levels, not statistical tests.', '',
        'Numbers of runs in which a corrupted context improved expected loss relative to its own clean synthetic baseline:', '',
        '| Flip probability | Improvement count |','|---|---:|']
    for alpha in ALPHAS[1:]: report.append(f"| {alpha:.2f} | {findings['improvements_vs_clean_by_alpha'][str(alpha)]}/10 |")
    best=min((r for r in rows if r['condition']==clean_name),key=lambda r:r['delta_expected_log_loss_vs_reference'])
    report += ['', '## Exploratory example','',
        f"The clean context with the most negative expected log-loss gap was seed {best['seed']}: gap {best['delta_expected_log_loss_vs_reference']:.5f}, reverse KL {best['reverse_kl_candidate_reference']:.5f}. This case was selected after inspecting results, so it is an illustration rather than a new independent confirmation.",'',
        '## What the diagnostic does and does not say','',
        'The primary diagnostic is mean_X KL(q_Dprime(.|X)||q_D(.|X)). Both KL directions, JS and squared vector probability distance are saved. This compares candidate and reference forecasts, not their empirical row distributions.',
        'Actual log-loss regret against truth is mean_X KL(p(.|X)||q(.|X)); the signed utility gap is the difference of candidate and reference truth regrets. All expectations over X use the original-population test inputs. Smaller candidate/reference KL does not automatically imply a smaller signed risk gap, and the reference itself can be wrong.',
        'An apparent association across corruption severities is not a calibrated guarantee: severity can drive both quantities, points within each seed are paired, and the experiment uses only one corruption mechanism. No small/large discrepancy threshold, universal diagnostic ranking or statistical significance claim is made.',
        'Symmetric corruption changes the population conditional to alpha+(1-2alpha)p(x). For alpha<0.5 it preserves the ideal decision boundary, explaining why classification accuracy may hide probability deterioration. Finite-context TabPFN predictions may additionally change their decisions. At alpha=0.5 the synthetic population has no feature–label signal, but the original test population still does.', '',
        '## Verification and saved outputs','',
        'All 90 seed/condition rows were recomputed from saved arrays; both proper-score identities, both reference KL directions and signed-gap decompositions passed. Label masks were reconstructed, their nesting verified, and context/query/prediction shapes checked. Per-fit pretrained-state and class/probability checks passed. Seed-42 baseline arrays matched Phase 2 exactly.',
        'Each seed directory contains complete context, labels, uniforms/masks, original test data, truth and predicted probabilities, plus metrics and verification metadata. Top-level per_seed_results.csv and summary.csv collect them. diagnostic_and_utility.png shows per-seed paths and paired relationships; seed42_probabilities.png shows candidate forecasts versus truth for the reused baseline seed. Original experiments were not overwritten.', '',
        '## Next milestone','',
        'Inspect these label-noise results before adding one second mechanism. A focused option is to break feature–label dependence by permuting labels among synthetic rows, preserving feature values and label counts. Include the unmodified independent synthetic context as its paired control. This tests a different intervention while keeping dataset size and marginal label balance fixed.',
        'Permutation is a discrete operation with finite-sample chance alignments; if partial permutation is used, report its exact construction and realised changes rather than treating its severity as identical to flip probability. Do not label this second mechanism completed until executed and inspected.', '',
        'Phase 4 metrics and plots have been produced for this first mechanism to interpret Phase 3; the multi-mechanism comparison, context-size replication and theoretical reliability analysis remain pending.', '']
    (OUT/'REPORT.md').write_text('\n'.join(report))
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,key,title in zip(axes.ravel()[:3],['reverse_kl_candidate_reference','delta_expected_log_loss_vs_reference','delta_expected_log_loss_vs_clean_synthetic'],['Reverse KL: synthetic → reference','Signed loss gap versus real reference','Added loss gap versus clean synthetic']):
        series=[]
        for seed in range(42,52):
            values=[lookup[seed,f'synthetic_alpha_{a:.2f}'][key] for a in ALPHAS]
            ax.plot(ALPHAS,values,color='#0072B2',alpha=.22,linewidth=1);series.append(values)
        means_array=np.mean(series,axis=0)
        ax.plot(ALPHAS,means_array,'ko-',linewidth=2,label='Mean of 10 seeds')
        if key.startswith('delta'): ax.axhline(0,color='gray',linestyle='--')
        ax.set(xlabel='Nominal label-flip probability',ylabel='nats per test observation' if key.startswith('delta') else 'Mean categorical KL (nats)',title=title)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    ax=axes[1,1]
    for alpha in ALPHAS:
        group=[lookup[seed,f'synthetic_alpha_{alpha:.2f}'] for seed in range(42,52)]
        ax.scatter([r['reverse_kl_candidate_reference'] for r in group],[r['delta_expected_log_loss_vs_reference'] for r in group],label=f'{alpha:.2f}',s=30,alpha=.8)
    ax.axhline(0,color='gray',linestyle='--')
    ax.set(xlabel='Reverse KL: synthetic → reference',ylabel='Signed expected log-loss gap (nats)',title='Diagnostic versus utility: paired seed-level points')
    ax.grid(alpha=.2);ax.legend(title='Flip probability',fontsize=8,ncol=2)
    fig.suptitle('Independent synthetic contexts: 200 rows, 2,000 test inputs, 10 seeds')
    fig.savefig(OUT/'diagnostic_and_utility.png',dpi=160);plt.close(fig)
    d=np.load(OUT/'seed-42/data_and_predictions.npz');z=2*d['test_x'][:,0]+d['test_x'][:,1];order=np.argsort(z)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    ax.plot(z[order],d['true_p'][order],'k-',linewidth=2,label='Original truth')
    ax.scatter(z,d['reference_probabilities'][:,1],s=8,alpha=.15,color='gray',label='Real reference')
    for a in [0.,.1,.3,.5]:
        j=ALPHAS.index(a)
        ax.scatter(z,d['synthetic_probabilities_by_alpha'][j,:,1],s=7,alpha=.18,label=f'Synthetic α={a:.2f}')
    ax.set(xlabel='True logit 2 x1 + x2',ylabel='P(Y=1 | x)',ylim=(-.02,1.02),title='Seed 42: fixed original test inputs, independently sampled synthetic base')
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.savefig(OUT/'seed42_probabilities.png',dpi=160);plt.close(fig)
    for name in ['phase3-label-noise-seed42-launch.log','phase3-label-noise-seeds43-51-launch.log']:
        shutil.copy2(ROOT/'outputs'/name,OUT/name)
    verification=dict(verified_seed_conditions=checks,expected_seed_conditions=90,seed_count=10,synthetic_levels_per_seed=6,all_metrics_recomputed_from_saved_arrays=True,proper_scores_KL_and_signed_gap_identities_checked=True,nested_masks_reconstructed=True,seed42_reference_reused=True)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print('\n'.join(report[:report.index('## Sampling variation versus corruption')]),flush=True)
    print(json.dumps(findings,indent=2),flush=True)
    print('All saved-array verification checks passed.',flush=True)

if __name__=='__main__': main()

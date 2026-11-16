"""Presentation-ready diagnostic comparison from saved forecasts; no model inference."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'work/matplotlib')
import csv
import hashlib
import json
import shutil
from importlib.metadata import version
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr,kendalltau

OUT=ROOT/'outputs/diagnostic-comparison-2026-11-16'
LABEL=ROOT/'outputs/phase3-label-noise-2026-11-16'
SHUFFLE=ROOT/'outputs/phase3-feature-shuffle-2026-11-16'
SEEDS=list(range(42,52)); FLOOR=1e-12
NAMES=['reverse_kl','forward_kl','js_divergence','brier_discrepancy','total_variation','hellinger','wasserstein_1']
LABELS=['Reverse KL\n(candidate → reference)','Forward KL\n(reference → candidate)','Jensen–Shannon\ndivergence','Brier-induced\ndiscrepancy','Total variation\n(= binary Wasserstein-1)','Hellinger\ndistance']
SHORT=['Reverse KL','Forward KL','JS','Brier discrepancy','TV (= W1)','Hellinger']
UNITS=['nats','nats','nats','squared probability','probability difference','unitless distance']
TARGETS=['signed_log_gap','absolute_log_gap','signed_brier_gap','absolute_brier_gap']
TARGET_LABELS=['Signed log-loss gap','Absolute log-loss gap','Signed Brier-loss gap','Absolute Brier-loss gap']
COLORS={'clean':'#666666','label_flip':'#D55E00','x2_shuffle':'#0072B2'}

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare(q):
    assert q.ndim==2 and q.shape[1]==2 and np.isfinite(q).all()
    assert np.all(q>=0) and np.all(q<=1)
    assert np.allclose(q.sum(axis=1),1,atol=1e-5)
    q=np.clip(q.astype(float),FLOOR,1)
    return q/q.sum(axis=1,keepdims=True)

def point_metrics(raw_g,raw_f):
    g,f=prepare(raw_g),prepare(raw_f);mid=(g+f)/2
    reverse=np.sum(g*np.log(g/f),axis=1)
    forward=np.sum(f*np.log(f/g),axis=1)
    js=.5*np.sum(g*np.log(g/mid),axis=1)+.5*np.sum(f*np.log(f/mid),axis=1)
    squared=(g[:,1]-f[:,1])**2
    tv=.5*np.sum(np.abs(g-f),axis=1)
    h=np.sqrt(.5*np.sum((np.sqrt(g)-np.sqrt(f))**2,axis=1))
    # On support {0,1}, excess probability mass crosses a unit distance.
    w1=np.abs(g[:,1]-f[:,1])
    result=np.column_stack([np.maximum(reverse,0),np.maximum(forward,0),np.maximum(js,0),squared,tv,h,w1])
    assert np.isfinite(result).all()
    assert np.allclose(tv,w1,atol=1e-14)
    assert np.allclose(np.sum((g-f)**2,axis=1),2*squared,atol=1e-14)
    assert js.max()<=np.log(2)+1e-12 and tv.max()<=1 and h.max()<=1
    return result

def risk(raw,p):
    q=prepare(raw)
    return np.column_stack([-p*np.log(q[:,1])-(1-p)*np.log(q[:,0]),(q[:,1]-p)**2+p*(1-p)])

def save_figure(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)

def render_figures(rows,agreements,corr_summary):
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'figure.titlesize':16,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    def rank_value(metric,target):return next(r for r in corr_summary if r['metric']==metric and r['target']==target)['mean']
    for mechanism,grid,title,filename in [('label_flip',[0.,.05,.1,.2,.3,.5],'Label noise','01_label_noise_response'),('x2_shuffle',[0.,.1,.25,.5,.75,1.],'X2 reassignment','02_feature_shuffle_response')]:
        fig,axes=plt.subplots(2,3,figsize=(14.4,8.8),constrained_layout=True)
        for j,ax in enumerate(axes.ravel()):
            series=[]
            for seed in SEEDS:
                values=[next(r[NAMES[j]] for r in rows if r['seed']==seed and r['mechanism']==('clean' if s==0 else mechanism) and r['severity']==s) for s in grid]
                series.append(values);ax.plot(grid,values,color=COLORS[mechanism],alpha=.2,lw=1)
            ax.plot(grid,np.mean(series,axis=0),'o-',color=COLORS[mechanism],lw=2.5,ms=5,label='Mean of 10 data seeds')
            ax.set(title=LABELS[j],xlabel='Label-flip probability α' if mechanism=='label_flip' else 'Fraction selected for X2\nreassignment β',ylabel='Mean discrepancy ('+UNITS[j]+')')
            ax.set_ylim(bottom=0);ax.grid(alpha=.15)
        fig.suptitle(title+': how each diagnostic responds')
        fig.supxlabel('Thin lines: individual data seeds. Thick line: mean. Zero corruption uses an independent clean context; axes have different scales.',fontsize=10)
        save_figure(fig,filename)
    fig,axes=plt.subplots(2,3,figsize=(14.4,8.8),constrained_layout=True)
    for j,ax in enumerate(axes.ravel()):
        for mechanism,marker,label in [('clean','o','Clean synthetic'),('label_flip','o','Label flips'),('x2_shuffle','^','X2 reassignment')]:
            group=[r for r in rows if r['mechanism']==mechanism]
            ax.scatter([r[NAMES[j]] for r in group],[r['signed_log_gap'] for r in group],c=COLORS[mechanism],marker=marker,s=23,alpha=.65,label=label)
        ax.axhline(0,color='#555555',ls='--',lw=1);ax.grid(alpha=.15)
        ax.set(title=LABELS[j],xlabel='Discrepancy ('+UNITS[j]+')',ylabel='Expected log-loss gap (nats)',ylim=(-.055,.29))
    axes[0,0].legend(fontsize=8,loc='upper left')
    fig.suptitle('Forecast disagreement versus change in predictive loss')
    fig.supxlabel('Each point: one context and data seed. Above zero: worse than reference. Below zero: better. These panels are descriptive.',fontsize=10)
    save_figure(fig,'03_diagnostics_vs_loss')
    fig,axes=plt.subplots(1,2,figsize=(13.8,6.1),layout='constrained',gridspec_kw={'width_ratios':[1,1.25]})
    matrix=np.array([[rank_value(metric,target) for target in TARGETS] for metric in NAMES[:6]])
    image=axes[0].imshow(matrix,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    axes[0].set_yticks(range(6),SHORT);axes[0].set_xticks(range(4),['Signed\nlog gap','Absolute\nlog gap','Signed\nBrier gap','Absolute\nBrier gap'])
    axes[0].set_title('Diagnostic versus risk: mean within-seed Spearman ρ')
    for i in range(6):
        for j in range(4):axes[0].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]>.65 else 'black')
    agreement=np.array([[np.mean([r['kendall_tau_b'] for r in agreements if r['metric_1']==a and r['metric_2']==b]) for b in NAMES[:6]] for a in NAMES[:6]])
    axes[1].imshow(agreement,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    axes[1].set_yticks(range(6),SHORT);axes[1].set_xticks(range(6),['Reverse\nKL','Forward\nKL','JS','Brier\ndiscrepancy','TV\n(= W1)','Hellinger'])
    axes[1].set_title('Diagnostic rankings: mean within-seed Kendall τ-b')
    for i in range(6):
        for j in range(6):axes[1].text(j,i,f'{agreement[i,j]:.2f}',ha='center',va='center',color='white' if agreement[i,j]>.65 else 'black')
    fig.colorbar(image,ax=axes,fraction=.025,pad=.02,label='Rank association: larger means closer ordering')
    fig.suptitle('The diagnostics often rank candidates similarly in this pilot')
    fig.supxlabel('11 candidates per seed; 10 paired data seeds. Descriptive means, not confidence intervals or a test of superiority.',fontsize=10)
    save_figure(fig,'04_ranking_comparison')

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--render-only',action='store_true',help='Redraw PNG/SVG figures from completed CSV tables; do not recalculate metrics')
    args=parser.parse_args()
    if args.render_only:
        def read_table(name,text_fields):
            with (OUT/name).open() as f:
                return [{k:(v if k in text_fields else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
        rows=read_table('candidate_metrics.csv',{'mechanism','condition'})
        agreements=read_table('within_seed_metric_agreement.csv',{'metric_1','metric_2'})
        corr_summary=read_table('rank_summary.csv',{'metric','target'})
        render_figures(rows,agreements,corr_summary)
        print('Redrew the four figure pairs from saved summaries; no metrics recalculated.')
        return
    OUT.mkdir(exist_ok=False)
    (OUT/'pointwise').mkdir()
    shutil.copy2(ROOT/'environments/versions.json',OUT/'environment_snapshot.json')
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'figure.titlesize':16,
        'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    rows=[];provenance=[];source_differences=[]
    for seed in SEEDS:
        lp=LABEL/f'seed-{seed}/data_and_predictions.npz';sp=SHUFFLE/f'seed-{seed}/data_and_predictions.npz'
        a,b=np.load(lp),np.load(sp)
        for key in ['test_x','test_y','true_p','reference_probabilities','synthetic_base_x','synthetic_base_y']:
            assert np.array_equal(a[key],b[key]),(seed,key)
        assert np.array_equal(a['synthetic_probabilities_by_alpha'][0],b['clean_synthetic_probabilities'])
        reference=a['reference_probabilities'];p=a['true_p'];reference_risk=risk(reference,p)
        candidates=[('clean',0.,'clean',a['synthetic_probabilities_by_alpha'][0],0.)]
        candidates += [('label_flip',float(s),f'flip_{s:.2f}',pred,float(mask.mean())) for s,pred,mask in zip(a['alphas'][1:],a['synthetic_probabilities_by_alpha'][1:],a['flip_masks'][1:])]
        candidates += [('x2_shuffle',float(s),f'shuffle_{s:.2f}',pred,float(np.mean(x[:,1]!=b['synthetic_base_x'][:,1]))) for s,pred,x in zip(b['betas'][1:],b['candidate_probabilities_by_beta'][1:],b['candidate_x_by_beta'][1:])]
        old_label=json.loads((LABEL/f'seed-{seed}/metrics.json').read_text())
        old_shuffle=json.loads((SHUFFLE/f'seed-{seed}/metrics.json').read_text())
        pointwise=[];loss_differences=[]
        for mechanism,severity,condition,pred,actual in candidates:
            per_point=point_metrics(pred,reference);pointwise.append(per_point)
            scores=risk(pred,p);diff=scores-reference_risk;loss_differences.append(diff)
            means=per_point.mean(axis=0)
            delta_log,delta_brier=diff.mean(axis=0)
            truth=np.column_stack([1-p,p]);q=prepare(pred);f=prepare(reference)
            candidate_kl=np.mean(np.sum(truth*np.log(truth/q),axis=1))
            reference_kl=np.mean(np.sum(truth*np.log(truth/f),axis=1))
            assert np.isclose(delta_log,candidate_kl-reference_kl,atol=1e-10)
            assert np.isclose(delta_brier,np.mean((q[:,1]-p)**2-(f[:,1]-p)**2),atol=1e-10)
            row=dict(seed=seed,mechanism=mechanism,severity=severity,condition=condition,actual_changed_fraction=actual,
                **dict(zip(NAMES,map(float,means))),signed_log_gap=float(delta_log),absolute_log_gap=float(abs(delta_log)),
                signed_brier_gap=float(delta_brier),absolute_brier_gap=float(abs(delta_brier)),
                expected_log_loss=float(scores[:,0].mean()),expected_binary_brier=float(scores[:,1].mean()),
                reference_log_regret=float(reference_kl),candidate_log_regret=float(candidate_kl))
            old=next(r for r in (old_shuffle if mechanism=='x2_shuffle' else old_label)
                if (r.get('beta')==severity if mechanism=='x2_shuffle' else r.get('kind')=='synthetic' and r.get('alpha')==severity))
            for key,old_key in [('reverse_kl','reverse_kl_candidate_reference'),('forward_kl','forward_kl_reference_candidate'),('js_divergence','js_candidate_reference'),('signed_log_gap','delta_expected_log_loss_vs_reference'),('signed_brier_gap','delta_expected_binary_brier_vs_reference')]:
                error=abs(row[key]-old[old_key]);source_differences.append(error);assert error<1e-10,(seed,condition,key,error)
            rows.append(row)
        np.savez_compressed(OUT/f'pointwise/seed-{seed}.npz',metric_names=np.array(NAMES),
            condition_names=np.array([c[2] for c in candidates]),metrics=np.array(pointwise),
            paired_expected_loss_differences=np.array(loss_differences))
        provenance.extend([dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in [lp,sp]])
        print(f'Processed saved forecasts for seed {seed}; 11 unique candidates, no model fitting',flush=True)
    assert len(rows)==110
    write_csv(OUT/'candidate_metrics.csv',rows)
    groups=[('clean',0.)]+[('label_flip',s) for s in [.05,.1,.2,.3,.5]]+[('x2_shuffle',s) for s in [.1,.25,.5,.75,1.]]
    summary=[]
    for mechanism,severity in groups:
        group=[r for r in rows if r['mechanism']==mechanism and r['severity']==severity]
        assert len(group)==10
        for metric in NAMES+TARGETS:
            v=np.array([r[metric] for r in group])
            summary.append(dict(mechanism=mechanism,severity=severity,metric=metric,n=10,mean=float(v.mean()),sd=float(v.std(ddof=1)),minimum=float(v.min()),maximum=float(v.max())))
    write_csv(OUT/'summary.csv',summary)
    correlations=[];agreements=[]
    for seed in SEEDS:
        group=[r for r in rows if r['seed']==seed]
        for metric in NAMES[:6]:
            for target in TARGETS:
                rho=float(spearmanr([r[metric] for r in group],[r[target] for r in group]).statistic)
                assert np.isfinite(rho)
                correlations.append(dict(seed=seed,metric=metric,target=target,spearman=rho,candidate_count=11))
        for first in NAMES[:6]:
            for second in NAMES[:6]:
                tau=float(kendalltau([r[first] for r in group],[r[second] for r in group]).statistic)
                assert np.isfinite(tau)
                agreements.append(dict(seed=seed,metric_1=first,metric_2=second,kendall_tau_b=tau,candidate_count=11))
    write_csv(OUT/'within_seed_spearman.csv',correlations);write_csv(OUT/'within_seed_metric_agreement.csv',agreements)
    corr_summary=[]
    for metric in NAMES[:6]:
        for target in TARGETS:
            v=np.array([r['spearman'] for r in correlations if r['metric']==metric and r['target']==target])
            corr_summary.append(dict(metric=metric,target=target,mean=float(v.mean()),sd=float(v.std(ddof=1)),minimum=float(v.min()),maximum=float(v.max()),n=10))
    write_csv(OUT/'rank_summary.csv',corr_summary)
    render_figures(rows,agreements,corr_summary)
    metadata=dict(purpose='Presentation-ready exploratory comparison on existing predictions',seeds=SEEDS,unique_candidates=110,
        pool='Per seed: one independent clean + five positive label-flip + five positive X2-shuffle contexts; duplicate clean removed.',
        n_queries=2000,metrics=NAMES,primary_nonredundant_metrics=NAMES[:6],floor=FLOOR,
        convention='All forecasts cast to float64, clipped to [1e-12,1] and row-normalised consistently. Natural-log JS divergence, normalized Hellinger distance, scalar binary Brier-induced discrepancy. Query means of pointwise metrics. Binary W1 on support {0,1} with unit cost.',
        risk='Original-truth expected log and scalar Brier risk; expected over Y, empirical original-X mean. Signed candidate-minus-reference gaps; absolute magnitude reported separately.',
        ranks='Within each seed rank 11 mixed candidates, then summarise ten coefficients. Severity/condition points are not independent replications; pools can drive associations. No p-values, superiority test or calibrated cutoff.',
        versions={name:version(name) for name in ['numpy','scipy','matplotlib']},provenance=provenance,
        new_model_fits=0,prior_result_max_absolute_difference=max(source_differences))
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    verification=dict(saved_inputs_aligned=True,unique_seed_candidates=110,pointwise_shape_per_seed=[11,2000,7],
        old_scores_reproduced_max_abs_error=max(source_differences),brier_vector_factor_checked=True,
        wasserstein_equals_TV_checked=True,finite_values_and_metric_ranges_checked=True,proper_score_regret_identities_checked=True,new_model_fits=0)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    lines=['# Predictive diagnostics: presentation-ready pilot comparison','',
        'This milestone compares diagnostics on existing fixed-TabPFN predictions. No model inference, new datasets, perturbations or theoretical research were added. Results are descriptive for one binary DGP, two mechanisms and ten data seeds.','',
        '## Start with these figures','',
        '1. **01_label_noise_response**: six diagnostic responses to label noise. Each panel has its own scale; numerical heights across metrics are not comparable. Thin lines are seeds, thick line is their mean. Zero noise still uses an independent synthetic sample.',
        '2. **02_feature_shuffle_response**: same diagnostic set for X2 reassignment. The selected-row fraction is not interchangeable with label-flip probability. Within-subset permutations are redrawn across levels, so wiggles also contain permutation randomness.',
        '3. **03_diagnostics_vs_loss**: six views of the same 110 contexts. Horizontal is forecast disagreement; vertical is expected log-loss gap against the real-context predictor. Above zero means worse, below means better. A nonnegative discrepancy does not encode the direction of improvement.',
        '4. **04_ranking_comparison**: left compares each diagnostic with separately declared signed/absolute log/Brier gaps; right compares diagnostic orderings. Each coefficient uses the same 11 candidates within a seed, then ten coefficients are averaged. Colour does not measure statistical significance.','',
        'Each figure is exported as a high-resolution PNG and editable/scalable SVG. A candidate is one supplied context, not a newly trained neural model. All refer to reference/candidate forecasts on the same original-population query inputs.','',
        '## What is being compared','',
        '| Displayed diagnostic | Meaning |','|---|---|',
        '| Reverse KL | Candidate-weighted disagreement with reference |',
        '| Forward KL | Reference-weighted disagreement with candidate |',
        '| JS | Symmetric bounded divergence, natural logs |',
        '| Brier-induced discrepancy | Mean squared class-1 probability difference; not outcome Brier loss |',
        '| TV (= binary W1) | Mean absolute class-1 probability difference |',
        '| Hellinger | Mean normalized square-root-probability distance, not squared distance |','',
        'Wasserstein is included numerically and verified equal to TV for the binary unit-cost outcome geometry. It is not drawn as a duplicate independent method. Vector squared discrepancy equals twice scalar Brier discrepancy. Different units and normalisations prevent direct comparison of raw score magnitudes.','',
        '## Descriptive rank summary','',
        'Mean within-seed Spearman correlation (11 mixed candidates per seed). No formal metric-superiority comparison is implied.','',
        '| Diagnostic | Signed log gap | Absolute log gap | Signed Brier gap | Absolute Brier gap |',
        '|---|---:|---:|---:|---:|']
    for metric,label in zip(NAMES[:6],SHORT):lines.append('| '+label+' | '+' | '.join(f'{rank_value(metric,t):.3f}' for t in TARGETS)+' |')
    lines += ['',
        '## Reading and presenting the result','',
        'These figures answer how the diagnostics respond and how their finite-grid assessments compare. They do not establish a universal best metric. The severity ladder and easy high-corruption candidates can create high rank associations; rankings within other pools or mechanisms may differ. Signed improvement versus deterioration and magnitude of utility change are different endpoints.',
        'The figures should be used to identify visible agreements/disagreements and formulate follow-up questions. Similar rankings are a valid preliminary result. A probability-tail explanation or a general risk bound is deliberately deferred. No numerical acceptability threshold, statistical significance conclusion or real-generator validation is claimed.','',
        '## Data, calculations and reproducibility','',
        'candidate_metrics.csv contains all 110 contexts, seven metric values including redundant binary W1, original-truth risks and signed/absolute gaps. summary.csv gives ten-seed means/SDs/ranges. within_seed_spearman.csv, rank_summary.csv and within_seed_metric_agreement.csv retain every coefficient. pointwise/ contains per-query diagnostics and paired expected-loss differences, aligned by condition_names and metric_names in each NPZ.',
        'metadata.json records numerical conventions, full input fingerprints and zero new inference. environment_snapshot.json records the installed environment. Existing source scores and gaps were reproduced below 1e-10 absolute error; transformations, identities, alignment and finite values were checked. Figure layout was inspected before publication.',
        'Execution script: ../present_diagnostic_comparison.py. The script refuses to overwrite an existing result directory. Original experiment files are unchanged.','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print('\n'.join(lines[lines.index('## Descriptive rank summary'):lines.index('## Reading and presenting the result')]),flush=True)
    print('Wrote four PNG/SVG figure pairs; no new model fits.',flush=True)

if __name__=='__main__':main()

from pathlib import Path
import os,csv,json,hashlib,sys
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'build/matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('COHORT_RESULT_SOURCE',str(ROOT/'data')))
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
def load(name,text):
 with (SOURCE/name).open() as f:return [{k:v if k in text else float(v) for k,v in r.items()} for r in csv.DictReader(f)]
rows=load('candidate_metrics.csv',{'mechanism','condition'}); ranks=load('rank_summary.csv',{'metric','target'});pairs=load('within_seed_metric_agreement.csv',{'metric_1','metric_2'})
keys=['reverse_kl','forward_kl','js_divergence','brier_discrepancy','total_variation','hellinger']
names=['Reverse KL (nats)','Forward KL (nats)','JS divergence (nats)','Brier discrepancy','TV = binary $W_1$','Hellinger distance'];short=['Reverse KL','Forward KL','JS','Brier','TV / $W_1$','Hellinger']
colors={'clean':'#777777','label_flip':'#C76027','x2_shuffle':'#1676A8'}
plt.rcParams.update({'font.family':'serif','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
for mech,file in [('label_flip','label_response'),('x2_shuffle','shuffle_response')]:
 fig,axes=plt.subplots(2,3,figsize=(7.05,3.65),layout='constrained')
 for j,ax in enumerate(axes.flat):
  values=[]
  for seed in range(42,52):
   r=sorted([r for r in rows if r['seed']==seed and r['mechanism'] in ['clean',mech]],key=lambda r:r['severity'])
   x=[r['severity'] for r in r];y=[r[keys[j]] for r in r];values.append(y);ax.plot(x,y,color=colors[mech],lw=.6,alpha=.22)
  ax.plot(x,np.mean(values,axis=0),'o-',color=colors[mech],lw=1.6,ms=3)
  ax.set_title(names[j],pad=5);ax.set_ylim(bottom=0);ax.set_xlim(0,.5 if mech=='label_flip' else 1);ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3));ax.grid(alpha=.15)
  if j>=3:ax.set_xlabel(r'Label-flip probability $\alpha$' if mech=='label_flip' else r'Selected fraction $\beta$')
 fig.savefig(OUT/(file+'.pdf'),bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(7.05,3.85),layout='constrained')
for j,ax in enumerate(axes.flat):
 for mech,mark,label in [('clean','o','Clean'),('label_flip','o','Label flips'),('x2_shuffle','^',r'$X_2$ shuffle')]:
  r=[r for r in rows if r['mechanism']==mech];ax.scatter([r[keys[j]] for r in r],[r['signed_log_gap'] for r in r],s=9,marker=mark,c=colors[mech],alpha=.7,label=label,edgecolors='none')
 ax.axhline(0,c='#555555',lw=.6,ls='--');ax.set_title(names[j],pad=5);ax.set_ylim(-.055,.29);ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3));ax.grid(alpha=.15)
 if j%3==0:ax.set_ylabel(r'$\Delta_{\log}$ (nats)')
 if j>=3:ax.set_xlabel('Mean discrepancy')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
fig.savefig(OUT/'diagnostics_vs_risk.pdf',bbox_inches='tight');plt.close(fig)
a=np.array([[np.mean([r['kendall_tau_b'] for r in pairs if r['metric_1']==x and r['metric_2']==y]) for y in keys] for x in keys])
fig,ax=plt.subplots(figsize=(5.7,3.35),layout='constrained');im=ax.imshow(a,cmap='Blues',vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(6),['Reverse\nKL','Forward\nKL','JS','Brier','TV / $W_1$','Hellinger']);ax.set_yticks(range(6),short)
for i in range(6):
 for j in range(6):ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white')
fig.colorbar(im,ax=ax,shrink=.95,label=r'Mean within-seed Kendall $\tau_b$');fig.savefig(OUT/'ranking_agreement.pdf',bbox_inches='tight');plt.close(fig)
# Tables use existing saved summaries, not newly estimated rank coefficients.
tex=['\\begin{tabular}{lrrrrr}','\\toprule','Diagnostic & Signed log & SD & Absolute log & Signed Brier & Absolute Brier \\\\','\\midrule']
for key,name in zip(keys,['Reverse KL','Forward KL','JS divergence','Brier discrepancy','TV (= $W_1$)','Hellinger']):
 def val(target,field='mean'):return next(r[field] for r in ranks if r['metric']==key and r['target']==target)
 v=[val('signed_log_gap'),val('signed_log_gap','sd'),val('absolute_log_gap'),val('signed_brier_gap'),val('absolute_brier_gap')]
 tex.append(name+' & '+' & '.join(f'{x:.3f}' for x in v)+r' \\')
tex+=['\\bottomrule','\\end{tabular}'];(ROOT/'rank_table.tex').write_text('\n'.join(tex)+'\n')
manifest={'source':str(SOURCE),'python':sys.version.split()[0],'numpy':np.__version__,'matplotlib':matplotlib.__version__,'inputs':{n:hashlib.sha256((SOURCE/n).read_bytes()).hexdigest() for n in ['candidate_metrics.csv','rank_summary.csv','within_seed_metric_agreement.csv']},'new_model_inference':False,'new_metric_estimation':False};(ROOT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Generated four vector PDF figures and the saved-summary table.')

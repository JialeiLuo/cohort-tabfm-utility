"""Phase 1 only: two-feature binary classification and nested context sizes."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
os.environ['TABPFN_MODEL_CACHE_DIR'] = str(ROOT/'work/model-cache')
os.environ['HF_HOME'] = str(ROOT/'work/huggingface')
os.environ['MPLCONFIGDIR'] = str(ROOT/'work/matplotlib')
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import csv
import hashlib
import json
import platform
import sys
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

OUT = ROOT/'outputs/phase1-context-sizes-2026-11-16'
CHECKPOINT = ROOT/'work/model-cache/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt'
SIZES = [20,50,100]

def weights_hash(model):
    h=hashlib.sha256()
    for module in model.models_:
        for name,tensor in sorted(module.state_dict().items()):
            h.update(name.encode()); h.update(str(tensor.dtype).encode())
            h.update(str(tuple(tensor.shape)).encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def normalise(q):
    q=np.clip(q.astype(float),1e-12,1)
    return q/q.sum(axis=1,keepdims=True)

def kl(a,b):
    a,b=normalise(a),normalise(b)
    return float(np.mean(np.sum(a*np.log(a/b),axis=1)))

def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    rng_context, rng_test=np.random.default_rng(42), np.random.default_rng(20261116)
    context_x=rng_context.normal(size=(100,2))
    context_p=expit(2*context_x[:,0]+context_x[:,1])
    context_y=rng_context.binomial(1,context_p)
    test_x=rng_test.normal(size=(512,2))
    p=expit(2*test_x[:,0]+test_x[:,1])
    y=rng_test.binomial(1,p)
    truth=np.column_stack([1-p,p])
    example_x=np.array([[-1.,0.],[0.,-1.],[0.,0.],[0.,1.],[1.,0.]])
    example_p=expit(2*example_x[:,0]+example_x[:,1])
    slice_x=np.column_stack([np.linspace(-3,3,201),np.zeros(201)])
    queries=np.concatenate([test_x,example_x,slice_x])
    test_hash=hashlib.sha256(test_x.tobytes()).hexdigest()
    result_rows, example_rows, checks=[],[],[]
    stored=dict(context_x=context_x,context_y=context_y,context_true_p=context_p,test_x=test_x,test_y=y,true_p=p,example_x=example_x,example_true_p=example_p,slice_x=slice_x)
    fingerprints=[]
    started=time.perf_counter()
    for n in SIZES:
        model=TabPFNClassifier.create_default_for_version(ModelVersion.V2,
            model_path=str(CHECKPOINT),device='cpu',n_estimators=2,random_state=42,fit_mode='fit_preprocessors')
        model.fit(context_x[:n],context_y[:n])
        before=weights_hash(model)
        raw=model.predict_proba(queries)
        after=weights_hash(model)
        assert before==after
        assert np.array_equal(model.classes_,[0,1])
        assert raw.shape==(len(queries),2) and np.isfinite(raw).all()
        assert np.allclose(raw.sum(axis=1),1,atol=1e-5)
        assert hashlib.sha256(test_x.tobytes()).hexdigest()==test_hash
        fingerprints.append(before)
        stored[f'probabilities_n{n}']=raw[:512]
        stored[f'example_probabilities_n{n}']=raw[512:517]
        stored[f'slice_probabilities_n{n}']=raw[517:]
        q=normalise(raw[:512]); g=q[:,1]
        expected_log=float(np.mean(-np.sum(truth*np.log(q),axis=1)))
        entropy=float(np.mean(-np.sum(truth*np.log(truth),axis=1)))
        brier_regret=float(np.mean((g-p)**2))
        brier_oracle=float(np.mean(p*(1-p)))
        assert np.isclose(expected_log-entropy,kl(truth,q),atol=1e-10)
        row=dict(context_size=n,context_positive_fraction=float(context_y[:n].mean()),
            observed_accuracy=float(np.mean(q.argmax(axis=1)==y)),
            observed_log_loss=float(np.mean(-np.log(q[np.arange(512),y]))),
            expected_log_loss=expected_log,oracle_expected_log_loss=entropy,
            observed_binary_brier=float(np.mean((g-y)**2)),
            expected_binary_brier=brier_oracle+brier_regret,oracle_expected_binary_brier=brier_oracle,
            binary_brier_regret=brier_regret,kl_truth_model=kl(truth,q),kl_model_truth=kl(q,truth),
            probability_mae=float(np.mean(np.abs(g-p))))
        result_rows.append(row)
        for i,(x,pp,qq) in enumerate(zip(example_x,example_p,raw[512:517])):
            example_rows.append(dict(context_size=n,query_index=i,x1=x[0],x2=x[1],true_p_y1=pp,predicted_p_y0=float(qq[0]),predicted_p_y1=float(qq[1])))
        checks.append(dict(context_size=n,test_inputs_sha256=test_hash,parameter_sha256_before_predict=before,parameter_sha256_after_predict=after,probability_shape=list(raw[:512].shape),probabilities_finite_and_normalised=True))
        print(json.dumps(row),flush=True)
    assert len(set(fingerprints))==1, 'Loaded neural-network parameters differed across context sizes'
    for filename,rows in [('metrics.csv',result_rows),('example_probabilities.csv',example_rows)]:
        with (OUT/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT/'data_and_predictions.npz',**stored)
    metadata=dict(phase=1,context_sizes=SIZES,n_test=512,n_features=2,
        dgp='X1,X2 iid N(0,1); Y|X ~ Bernoulli(sigmoid(2X1+X2))',
        context_seed=42,test_seed=20261116,model_seed=42,device='cpu',n_estimators=2,torch_threads=4,
        design='Nested prefixes of one 100-row context; identical independent test inputs/labels across sizes. One data seed; no corruption. Extra query examples and x2=0 slice are for explanation only, excluded from metrics.',
        checkpoint=str(CHECKPOINT),checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        python=platform.python_version(),python_executable=sys.executable,
        versions={k:version(k) for k in ['tabpfn','torch','numpy','scipy','scikit-learn']},
        elapsed_seconds=time.perf_counter()-started,checks=checks,
        parameter_hash_same_across_sizes=True,
        conventions='Natural logs; binary scalar Brier; probabilities clipped at 1e-12 and renormalised for scores/KL; expected scores integrate Y analytically at the fixed sampled test X.',
        limitations='One nested context draw, not a context-size learning curve averaged across draws. Query labels are excluded from model inputs. This is not Phase 2: no 200-row reference or 2000-row test set was run.')
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    colors=['#0072B2','#D55E00','#009E73']
    for n,color in zip(SIZES,colors):
        axes[0].scatter(p,stored[f'probabilities_n{n}'][:,1],alpha=.22,s=12,color=color,label=f'n={n}')
        axes[1].plot(slice_x[:,0],stored[f'slice_probabilities_n{n}'][:,1],color=color,label=f'n={n}')
    axes[0].plot([0,1],[0,1],'k--',label='Perfect agreement')
    axes[0].set(xlabel='True P(Y=1 | x)',ylabel='TabPFN P(Y=1 | x)',title='Same 512 independent test inputs',xlim=(-.02,1.02),ylim=(-.02,1.02))
    axes[1].plot(slice_x[:,0],expit(2*slice_x[:,0]),'k--',linewidth=2,label='Known truth')
    axes[1].set(xlabel='x1 (x2 held at 0)',ylabel='P(Y=1 | x1, x2=0)',title='Common query slice; excluded from scores',ylim=(-.02,1.02))
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.15)
    fig.suptitle('Phase 1: fixed TabPFN V2, changing labelled context size')
    fig.savefig(OUT/'context_size_probabilities.png',dpi=160); plt.close(fig)
    print('PROBABILITY EXAMPLES',flush=True)
    for row in example_rows: print(json.dumps(row),flush=True)
    print('All output and frozen-parameter checks passed.',flush=True)

if __name__=='__main__': main()

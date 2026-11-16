"""Phase 2 only: a fixed 200-row reference and independent 2,000-row test set."""
from pathlib import Path
import csv
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version

# Reuse Phase 1's model setup, numerical safeguards and frozen-state verification.
# Importing this module does not execute its experiment.
from phase1_context_sizes import (
    ROOT, CHECKPOINT, normalise, kl, weights_hash, np, torch,
    expit, TabPFNClassifier, ModelVersion, plt,
)

OUT=ROOT/'outputs/phase2-baseline-2026-11-16'
DATA_SEED, MODEL_SEED=42,42
N_REFERENCE,N_TEST=200,2000

def make_rngs(seed):
    """Independent child streams for real context, test set and future synthetic data."""
    streams=np.random.SeedSequence(seed).spawn(3)
    return tuple(np.random.default_rng(s) for s in streams)

def sample_dgp(rng,n):
    x=rng.normal(size=(n,2))
    p=expit(2*x[:,0]+x[:,1])
    y=rng.binomial(1,p)
    return x,y,p

def score(q,p,y):
    q=normalise(q)
    truth=np.column_stack([1-p,p]); positive=q[:,1]
    expected_log=float(np.mean(-np.sum(truth*np.log(q),axis=1)))
    entropy=float(np.mean(-np.sum(truth*np.log(truth),axis=1)))
    expected_brier=float(np.mean((positive-p)**2+p*(1-p)))
    oracle_brier=float(np.mean(p*(1-p)))
    result=dict(observed_accuracy=float(np.mean(q.argmax(axis=1)==y)),
        expected_accuracy=float(np.mean(np.where(q.argmax(axis=1)==1,p,1-p))),
        observed_log_loss=float(np.mean(-np.log(q[np.arange(len(y)),y]))),
        expected_log_loss=expected_log,expected_excess_log_loss=expected_log-entropy,
        observed_binary_brier=float(np.mean((positive-y)**2)),
        expected_binary_brier=expected_brier,binary_brier_regret=expected_brier-oracle_brier,
        kl_truth_predictor=kl(truth,q),kl_predictor_truth=kl(q,truth),
        probability_mae=float(np.mean(np.abs(positive-p))))
    assert np.isclose(result['expected_excess_log_loss'],result['kl_truth_predictor'],atol=1e-10)
    assert np.isclose(result['binary_brier_regret'],np.mean((positive-p)**2),atol=1e-10)
    assert all(np.isfinite(v) for v in result.values())
    return result

def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    reference_rng,test_rng,_=make_rngs(DATA_SEED)
    reference_x,reference_y,reference_p=sample_dgp(reference_rng,N_REFERENCE)
    test_x,test_y,p=sample_dgp(test_rng,N_TEST)
    assert reference_x.shape==(200,2) and test_x.shape==(2000,2)
    assert np.array_equal(np.unique(reference_y),[0,1])
    # The future synthetic stream is allocated but not sampled in this phase.
    started=time.perf_counter()
    model=TabPFNClassifier.create_default_for_version(ModelVersion.V2,
        model_path=str(CHECKPOINT),device='cpu',n_estimators=2,
        random_state=MODEL_SEED,fit_mode='fit_preprocessors')
    model.fit(reference_x,reference_y)
    before=weights_hash(model)
    raw=model.predict_proba(test_x)
    after=weights_hash(model)
    assert before==after
    assert np.array_equal(model.classes_,[0,1])
    assert raw.shape==(2000,2) and np.isfinite(raw).all()
    assert np.allclose(raw.sum(axis=1),1,atol=1e-5)
    phase1=json.loads((ROOT/'outputs/phase1-context-sizes-2026-11-16/metadata.json').read_text())
    assert before==phase1['checks'][0]['parameter_sha256_before_predict']
    oracle=np.column_stack([1-p,p]); constant=np.full((N_TEST,2),.5)
    rows=[dict(predictor=name,**score(q,p,test_y)) for name,q in [('reference_tabpfn',raw),('oracle_truth',oracle),('constant_0.5',constant)]]
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT/'metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
    np.savez_compressed(OUT/'data_and_predictions.npz',reference_x=reference_x,reference_y=reference_y,reference_true_p=reference_p,
        test_x=test_x,test_y=test_y,true_p=p,reference_probabilities=raw)
    with (OUT/'reference_context.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['x1','x2','observed_y','true_p_y1']); w.writerows(zip(reference_x[:,0],reference_x[:,1],reference_y,reference_p))
    with (OUT/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['test_row','x1','x2','observed_y','true_p_y1','q_D_y0','q_D_y1'])
        w.writerows(zip(range(N_TEST),test_x[:,0],test_x[:,1],test_y,p,raw[:,0],raw[:,1]))
    metadata=dict(phase=2,n_reference=N_REFERENCE,n_test=N_TEST,n_features=2,
        dgp='X1,X2 iid N(0,1); Y|X ~ Bernoulli(sigmoid(2X1+X2))',
        data_seed=DATA_SEED,rng='NumPy SeedSequence(42).spawn(3): child 0 reference; child 1 test; child 2 reserved for synthetic base. Each sample draws X then Y.',
        model_seed=MODEL_SEED,python=platform.python_version(),python_executable=sys.executable,
        versions={k:version(k) for k in ['tabpfn','torch','numpy','scipy','scikit-learn']},
        checkpoint=str(CHECKPOINT),checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        parameter_sha256_before_predict=before,parameter_sha256_after_predict=after,
        test_x_sha256=hashlib.sha256(test_x.tobytes()).hexdigest(),
        device='cpu',n_estimators=2,torch_threads=4,elapsed_seconds=time.perf_counter()-started,
        reference_positive_fraction=float(reference_y.mean()),test_positive_fraction=float(test_y.mean()),
        conventions='Natural logs. Scalar binary Brier. Numerical probabilities clipped at 1e-12 and renormalised. Expected scores integrate Y under known truth at each sampled X; expectation over original P_X is approximated by the 2000 test inputs.',
        limitations='One context seed. Fresh reference/test draw, not a nested continuation of Phase 1; scores must not be used as a 100-vs-200 context comparison. No synthetic context or corruption is evaluated yet.',
        checks=dict(correct_shapes=True,classes_0_1=True,finite_normalised_probabilities=True,parameters_unchanged_by_prediction=True,parameters_match_phase1=True,proper_score_regret_identities=True,test_labels_not_passed_to_model=True))
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7),constrained_layout=True)
    axes[0].scatter(p,raw[:,1],s=10,alpha=.25,color='#0072B2')
    axes[0].plot([0,1],[0,1],'k--',label='Exact truth agreement')
    axes[0].set(xlabel='True P(Y=1 | x)',ylabel='Reference TabPFN P(Y=1 | x)',title='2,000 independent original-population inputs',xlim=(-.02,1.02),ylim=(-.02,1.02))
    axes[0].legend(fontsize=8)
    z=2*test_x[:,0]+test_x[:,1]; order=np.argsort(z)
    axes[1].plot(z[order],p[order],'k-',linewidth=2,label='Known truth')
    axes[1].scatter(z,raw[:,1],s=10,alpha=.25,label='Reference TabPFN',color='#0072B2')
    axes[1].set(xlabel='True logit: 2 x1 + x2',ylabel='P(Y=1 | x)',title='Forecasts against the known DGP',ylim=(-.02,1.02))
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.15)
    fig.suptitle('Phase 2 baseline: 200-row clean reference, fixed TabPFN V2')
    fig.savefig(OUT/'baseline_probabilities.png',dpi=160); plt.close(fig)
    print(json.dumps(rows,indent=2),flush=True)
    print('All Phase 2 baseline verification checks passed.',flush=True)

if __name__=='__main__': main()

"""Phase 3: independent synthetic contexts with paired label-corruption levels."""
import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
from phase2_baseline import (
    ROOT,CHECKPOINT,make_rngs,sample_dgp,score,np,torch,
    normalise,kl,weights_hash,TabPFNClassifier,ModelVersion,
)

OUT=ROOT/'outputs/phase3-label-noise-2026-11-16'
ALPHAS=[0.,.05,.10,.20,.30,.50]
MODEL_SEED=42
N_CONTEXT,N_TEST=200,2000

def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def predict(x,y,tx,expected_hash):
    model=TabPFNClassifier.create_default_for_version(ModelVersion.V2,
        model_path=str(CHECKPOINT),device='cpu',n_estimators=2,random_state=MODEL_SEED,
        fit_mode='fit_preprocessors')
    model.fit(x,y)
    before=weights_hash(model)
    assert before==expected_hash
    pred=model.predict_proba(tx)
    assert weights_hash(model)==before
    assert np.array_equal(model.classes_,[0,1])
    assert pred.shape==(N_TEST,2) and np.isfinite(pred).all()
    assert np.allclose(pred.sum(axis=1),1,atol=1e-5)
    return pred

def run_seed(seed,expected_hash):
    destination=OUT/f'seed-{seed}'
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite completed/partial seed directory: {destination}')
    reference_rng,test_rng,synthetic_rng=make_rngs(seed)
    rx,ry,rp=sample_dgp(reference_rng,N_CONTEXT)
    tx,ty,p=sample_dgp(test_rng,N_TEST)
    reused=(seed==42)
    if reused:
        saved=np.load(ROOT/'outputs/phase2-baseline-2026-11-16/data_and_predictions.npz')
        for name,value in [('reference_x',rx),('reference_y',ry),('test_x',tx),('test_y',ty),('true_p',p)]:
            assert np.array_equal(value,saved[name]),f'Phase 2 data mismatch: {name}'
        reference=saved['reference_probabilities'].copy()
    else:
        reference=predict(rx,ry,tx,expected_hash)
    sx,sy,sp=sample_dgp(synthetic_rng,N_CONTEXT)
    uniforms=synthetic_rng.uniform(size=N_CONTEXT)
    masks=np.array([uniforms<alpha for alpha in ALPHAS])
    labels=np.array([np.where(mask,1-sy,sy) for mask in masks])
    assert not masks[0].any() and np.array_equal(labels[0],sy)
    assert np.all(masks[:-1]<=masks[1:])
    assert not np.array_equal(sx,rx),'Synthetic context must be independently sampled'
    predictions=[]
    for alpha,label in zip(ALPHAS,labels):
        predictions.append(predict(sx,label,tx,expected_hash))
        print(f'Seed {seed}: alpha={alpha:.2f} complete',flush=True)
    clean=predictions[0]
    ref_scores=score(reference,p,ty); clean_scores=score(clean,p,ty)
    rows=[]
    contexts=[('reference','reference',None,0.,reference)]
    contexts += [(f'synthetic_alpha_{alpha:.2f}','synthetic',alpha,float(mask.mean()),pred) for alpha,mask,pred in zip(ALPHAS,masks,predictions)]
    contexts += [('oracle','oracle',None,0.,np.column_stack([1-p,p])),('constant_0.5','constant',None,0.,np.full((N_TEST,2),.5))]
    gap_metrics=['expected_log_loss','observed_log_loss','expected_binary_brier','observed_binary_brier','observed_accuracy','expected_accuracy']
    for name,kind,alpha,fraction,pred in contexts:
        scores=score(pred,p,ty)
        row=dict(seed=seed,condition=name,kind=kind,alpha=alpha,actual_flip_fraction=fraction,**scores,
            reverse_kl_candidate_reference=kl(pred,reference),forward_kl_reference_candidate=kl(reference,pred),
            js_candidate_reference=.5*kl(pred,(pred+reference)/2)+.5*kl(reference,(pred+reference)/2),
            squared_probability_distance=float(np.mean(np.sum((pred-reference)**2,axis=1))))
        for metric in gap_metrics:
            gap=scores[metric]-ref_scores[metric]
            row[f'delta_{metric}_vs_reference']=gap
            row[f'abs_delta_{metric}_vs_reference']=abs(gap)
            row[f'delta_{metric}_vs_clean_synthetic']=scores[metric]-clean_scores[metric]
            assert np.isclose(gap,(scores[metric]-clean_scores[metric])+(clean_scores[metric]-ref_scores[metric]),atol=1e-12)
        rows.append(row)
    destination.mkdir()
    save_csv(destination/'metrics.csv',rows)
    (destination/'metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
    np.savez_compressed(destination/'data_and_predictions.npz',
        reference_x=rx,reference_y=ry,reference_true_p=rp,
        test_x=tx,test_y=ty,true_p=p,reference_probabilities=reference,
        synthetic_base_x=sx,synthetic_base_y=sy,synthetic_true_p=sp,
        flip_uniforms=uniforms,flip_masks=masks,synthetic_labels_by_alpha=labels,
        synthetic_probabilities_by_alpha=np.array(predictions),alphas=np.array(ALPHAS))
    details=dict(seed=seed,reference_reused_from_phase2=reused,
        n_context=N_CONTEXT,n_test=N_TEST,alphas=ALPHAS,
        test_x_sha256=hashlib.sha256(tx.tobytes()).hexdigest(),
        parameter_sha256=expected_hash,
        checks=dict(seed42_saved_data_matched=True if reused else None,
            all_model_parameters_fixed=True,classes_0_1=True,prediction_shapes_valid=True,
            finite_normalised_probabilities=True,nested_flips=True,zero_noise_labels_unchanged=True,
            synthetic_features_independent_of_reference=True,
            test_labels_never_used_for_prediction=True,score_regret_and_gap_decomposition_identities=True))
    (destination/'metadata.json').write_text(json.dumps(details,indent=2)+'\n')
    print(f'Completed seed {seed}; reference reused: {reused}',flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--seeds',type=int,nargs='+',required=True)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds): raise ValueError('Duplicate seeds')
    torch.set_num_threads(4)
    baseline=json.loads((ROOT/'outputs/phase2-baseline-2026-11-16/metadata.json').read_text())
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==baseline['checkpoint_sha256']
    snapshot=json.loads((ROOT/'environments/versions.json').read_text())
    active=snapshot['environments']['research']
    assert active['python']==baseline['python']
    normalised_packages={k.lower().replace('_','-'):v for k,v in active['packages'].items()}
    for name,version in baseline['versions'].items():
        assert normalised_packages[name.lower().replace('_','-')]==version
    OUT.mkdir(exist_ok=True)
    environment_file=OUT/'environment_snapshot.json'
    if environment_file.exists():
        assert json.loads(environment_file.read_text())['environments']['research']==active
    else:
        shutil.copy2(ROOT/'environments/versions.json',environment_file)
    metadata=dict(phase=3,n_context=N_CONTEXT,n_test=N_TEST,n_features=2,
        dgp='X1,X2 iid N(0,1); Y|X ~ Bernoulli(sigmoid(2X1+X2))',
        alphas=ALPHAS,planned_seeds=list(range(42,52)),model_seed=MODEL_SEED,
        rng='SeedSequence(seed).spawn(3): child 0 reference; child 1 test; child 2 synthetic. Sample X then Y; synthetic child then samples one uniform per row for nested flips.',
        model='TabPFN V2; CPU; 2 estimators; 4 threads; fit_preprocessors',
        checkpoint_sha256=baseline['checkpoint_sha256'],parameter_sha256=baseline['parameter_sha256_before_predict'],
        design='Reference and synthetic base are independent equal-sized DGP draws. Within each seed, all severities use the same synthetic X/base labels and independent-across-row shared flip uniforms. Every predictor is evaluated on the same original-population test X/Y. Fixed pretrained weights and ensemble seed.',
        conventions='Natural logs, scalar binary Brier. KL is over labels then averaged over original-population test X. Numerical floor 1e-12 and renormalisation. Expected scores integrate Y analytically at each test X. Positive loss gap means worse; positive accuracy gap means better.',
        utility_decomposition='candidate loss - reference loss = (clean synthetic loss - reference loss) + (candidate loss - clean synthetic loss). Both signed and absolute reference gaps are saved.',
        limitations='Controlled oracle-DGP synthetic data, not a fitted synthetic generator. One DGP and one fixed probe; ten data seeds are descriptive, not a universal reliability or significance claim. Second corruption mechanism remains pending.')
    metadata_path=OUT/'metadata.json'
    if metadata_path.exists(): assert json.loads(metadata_path.read_text())==metadata
    else: metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
    started=time.perf_counter()
    for seed in args.seeds: run_seed(seed,metadata['parameter_sha256'])
    print(f'Finished requested seeds in {time.perf_counter()-started:.1f}s',flush=True)

if __name__=='__main__': main()

"""Phase 3 second mechanism: reassign X2 within random nested subsets."""
import argparse
import hashlib
import json
import shutil
import time
from phase3_label_noise import predict,save_csv
from phase2_baseline import ROOT,CHECKPOINT,np,torch,score,kl

SOURCE=ROOT/'outputs/phase3-label-noise-2026-11-16'
OUT=ROOT/'outputs/phase3-feature-shuffle-2026-11-16'
FRACTIONS=[0.,.10,.25,.50,.75,1.]
METRICS=['expected_log_loss','observed_log_loss','expected_binary_brier','observed_binary_brier','observed_accuracy','expected_accuracy']

def run_seed(seed,state_hash):
    destination=OUT/f'seed-{seed}'
    if destination.exists(): raise FileExistsError(destination)
    d=np.load(SOURCE/f'seed-{seed}/data_and_predictions.npz')
    x=d['synthetic_base_x'];y=d['synthetic_base_y'];tx=d['test_x'];ty=d['test_y'];p=d['true_p']
    reference=d['reference_probabilities'];clean=d['synthetic_probabilities_by_alpha'][0]
    old=json.loads((SOURCE/f'seed-{seed}/metrics.json').read_text())
    ref_scores=next(r for r in old if r['kind']=='reference')
    clean_scores=next(r for r in old if r['kind']=='synthetic' and r['alpha']==0)
    rng=np.random.default_rng(np.random.SeedSequence([20261116,seed,37]))
    order=rng.permutation(len(x)); mappings=[]; selections=[]; changed_x=[]; probabilities=[];rows=[]
    # Selection sets are nested. Permutations are newly sampled within each selected
    # set, so individual assignments need not remain changed as severity increases.
    for beta in FRACTIONS:
        selected=order[:int(round(beta*len(x)))]
        mapping=np.arange(len(x))
        mapping[selected]=rng.permutation(selected)
        candidate=x.copy();candidate[:,1]=x[mapping,1]
        selected_mask=np.zeros(len(x),dtype=bool);selected_mask[selected]=True
        assert np.array_equal(candidate[:,0],x[:,0])
        assert np.array_equal(np.sort(candidate[:,1]),np.sort(x[:,1]))
        assert np.array_equal(candidate[~selected_mask],x[~selected_mask])
        assert np.array_equal(np.sort(mapping),np.arange(len(x)))
        pred=clean.copy() if beta==0 else predict(candidate,y,tx,state_hash)
        current=score(pred,p,ty)
        row=dict(seed=seed,condition=f'x2_shuffle_{beta:.2f}',kind='feature_shuffle',beta=beta,
            selected_fraction=float(selected_mask.mean()),actual_changed_feature_fraction=float(np.mean(candidate[:,1]!=x[:,1])),
            actual_changed_label_fraction=0.,**current,
            reverse_kl_candidate_reference=kl(pred,reference),forward_kl_reference_candidate=kl(reference,pred),
            js_candidate_reference=.5*kl(pred,(pred+reference)/2)+.5*kl(reference,(pred+reference)/2),
            squared_probability_distance=float(np.mean(np.sum((pred-reference)**2,axis=1))))
        for metric in METRICS:
            gap=current[metric]-ref_scores[metric]
            row[f'delta_{metric}_vs_reference']=gap
            row[f'abs_delta_{metric}_vs_reference']=abs(gap)
            row[f'delta_{metric}_vs_clean_synthetic']=current[metric]-clean_scores[metric]
            assert np.isclose(gap,row[f'delta_{metric}_vs_clean_synthetic']+clean_scores[metric]-ref_scores[metric],atol=1e-12)
        if beta==0:
            for metric in METRICS:
                assert np.isclose(current[metric],clean_scores[metric],atol=1e-12)
        rows.append(row);mappings.append(mapping);selections.append(selected_mask);changed_x.append(candidate);probabilities.append(pred)
        print(f'Seed {seed}: X2 shuffle beta={beta:.2f}, changed rows={int(np.sum(candidate[:,1]!=x[:,1]))}/200',flush=True)
    assert np.all(np.array(selections)[:-1]<=np.array(selections)[1:])
    destination.mkdir()
    save_csv(destination/'metrics.csv',rows)
    (destination/'metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
    np.savez_compressed(destination/'data_and_predictions.npz',
        synthetic_base_x=x,synthetic_base_y=y,reference_x=d['reference_x'],reference_y=d['reference_y'],
        test_x=tx,test_y=ty,true_p=p,reference_probabilities=reference,clean_synthetic_probabilities=clean,
        subset_order=order,mappings=np.array(mappings),selection_masks=np.array(selections),
        candidate_x_by_beta=np.array(changed_x),candidate_probabilities_by_beta=np.array(probabilities),betas=np.array(FRACTIONS))
    details=dict(seed=seed,source=str((SOURCE/f'seed-{seed}').relative_to(ROOT)),
        reference_and_clean_predictions_reused=True,parameter_sha256=state_hash,
        test_x_sha256=hashlib.sha256(tx.tobytes()).hexdigest(),
        source_data_sha256=hashlib.sha256((SOURCE/f'seed-{seed}/data_and_predictions.npz').read_bytes()).hexdigest(),
        checks=dict(x1_unchanged=True,labels_unchanged=True,x2_values_and_all_univariate_marginals_preserved=True,
            nested_selection_masks=True,valid_permutation_mappings=True,unselected_rows_unchanged=True,
            fixed_model_state_checked_for_every_new_prediction=True,clean_control_matches_prior_metrics=True))
    (destination/'metadata.json').write_text(json.dumps(details,indent=2)+'\n')
    print(f'Completed feature-shuffle seed {seed}',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',nargs='+',type=int,required=True)
    args=parser.parse_args()
    assert len(args.seeds)==len(set(args.seeds))
    torch.set_num_threads(4)
    source_meta=json.loads((SOURCE/'metadata.json').read_text())
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==source_meta['checkpoint_sha256']
    snapshot=json.loads((ROOT/'environments/versions.json').read_text())
    assert snapshot['environments']['research']==json.loads((SOURCE/'environment_snapshot.json').read_text())['environments']['research']
    OUT.mkdir(exist_ok=True)
    if not (OUT/'environment_snapshot.json').exists():
        shutil.copy2(ROOT/'environments/versions.json',OUT/'environment_snapshot.json')
    metadata=dict(phase=3,task='3.7',mechanism='Partial within-subset permutation of X2; X1 and y unchanged',
        betas=FRACTIONS,planned_seeds=list(range(42,52)),n_context=200,n_test=2000,
        rng='NumPy SeedSequence([20261116,seed,37]); one random order gives nested selected subsets; fresh within-subset permutations at each nonzero size.',
        dgp=source_meta['dgp'],checkpoint_sha256=source_meta['checkpoint_sha256'],parameter_sha256=source_meta['parameter_sha256'],
        model=source_meta['model'],model_seed=42,
        design='Reuse all ten earlier reference, synthetic-base and original-test datasets and both control predictions. For beta, select round(200 beta) rows and randomly reassign their X2 values among them. Each feature marginal, label count and the entire (X1,Y) sample are preserved. Feature joint sample and X2-label dependence may change. Report realised changed fraction, not just selected fraction.',
        interpretation='Population limit at full random X2 reassignment: conditional becomes E_Z sigmoid(2x1+Z), retaining X1 signal. This differs from 50% label noise which removes all feature-label signal. Finite permutations can retain fixed points and chance correlations.',
        caveats='Beta is selected-row fraction, not label-flip probability. Selected sets are nested but assignments are not nested. Equal nominal fractions across mechanisms do not represent matched severity. Only one draw of the permutation per seed and severity; no diagnostic threshold or reliability guarantee.')
    path=OUT/'metadata.json'
    if path.exists():assert json.loads(path.read_text())==metadata
    else:path.write_text(json.dumps(metadata,indent=2)+'\n')
    started=time.perf_counter()
    for seed in args.seeds:run_seed(seed,metadata['parameter_sha256'])
    print(f'Finished requested seeds in {time.perf_counter()-started:.1f}s',flush=True)

if __name__=='__main__':main()

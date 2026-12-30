"""Original CNN only: nested paired development evaluation. --run trains manually."""
import argparse
import csv
import json
from datetime import datetime, timezone
import numpy as np
from cnn_core import ROOT, StandardScaler
from train_temporal_cnn import TemporalCNN, SIGNAL_GROUPS, load_windows, score, hash_file

SETTINGS = {
    'dataset': 'cleaned_10', 'seeds': [7,21,42],
    'epoch_candidates': [40,100,200,300], 'batch_size':64, 'threshold':.5,
    'output': 'Results/original_cnn/grouped_runs',
}
RECIPE = {'learning_rate':.003, 'alpha':.1, 'filters':4, 'kernel_size':3}
PAIRS = [(1,6),(2,8),(3,15),(11,13),(12,14)]


def fold_inputs(raw, fit, held):
    channels = raw.shape[2]
    scaler = StandardScaler().fit(raw[fit].reshape(-1, channels))
    transform = lambda mask: scaler.transform(raw[mask].reshape(-1,channels)).reshape(raw[mask].shape)
    return transform(fit), transform(held), scaler


def ensemble_checkpoints(train, labels, held, epochs):
    scores = {epoch:[] for epoch in epochs}
    members = []
    for seed in SETTINGS['seeds']:
        model = TemporalCNN(train.shape[2], seed, dict(RECIPE,batch_size=SETTINGS['batch_size']))
        for epoch in range(1,max(epochs)+1):
            model.train_epoch(train,labels)
            if epoch in epochs:
                scores[epoch].append(model.predict(held).copy())
        members.append([p.tolist() for p in model.parameters])
    return {epoch:np.mean(values,axis=0) for epoch,values in scores.items()}, members


def main():
    epochs = SETTINGS['epoch_candidates']
    if SETTINGS['threshold'] != .5 or not epochs or any(type(e) is not int or e<1 for e in epochs) or len(set(epochs))!=len(epochs):
        raise ValueError('Use distinct positive epoch counts and threshold .50')
    if type(SETTINGS['batch_size']) is not int or SETTINGS['batch_size'] < 1:
        raise ValueError('Batch size must be a positive integer')
    print('Training settings:', json.dumps(dict(SETTINGS, recipe=RECIPE)), flush=True)
    signals = SIGNAL_GROUPS['all_9']
    values, targets, rows, protected = load_windows(signals,dataset=SETTINGS['dataset'])
    development = rows['train']+rows['validation']
    raw = np.concatenate([values['train'],values['validation']])
    labels = np.concatenate([targets['train'],targets['validation']])
    experiments = np.array([int(r['experiment_id']) for r in development])
    assert not set(experiments)&{10,17,18}
    scored = np.isin(experiments,[e for pair in PAIRS for e in pair])
    predictions = np.full(len(labels),np.nan)
    report = {'settings':dict(SETTINGS,window_samples=raw.shape[1]),'recipes':{'temporal_cnn':RECIPE},
        'raw_signal_order':signals,'models':{},'notes':['Original unweighted CNN only.',
        'Scalers fitted inside each training fold. Inner folds select epochs; outer pairs are never used for stopping.',
        'Experiment 9 is training-only. Earlier choices used development data; results remain exploratory.',
        'No test data loaded or evaluated.']}
    output = ROOT/SETTINGS['output']/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    folds = []
    for pair in PAIRS:
        print('Outer pair:',pair,flush=True)
        outer = np.isin(experiments,pair)
        inner_predictions = {epoch:np.full(len(labels),np.nan) for epoch in epochs}
        for inner_pair in PAIRS:
            if inner_pair == pair: continue
            inner = np.isin(experiments,inner_pair)
            fit = ~(outer|inner)
            train, held, _ = fold_inputs(raw,fit,inner)
            probabilities,_ = ensemble_checkpoints(train,labels[fit],held,epochs)
            for epoch in epochs: inner_predictions[epoch][inner]=probabilities[epoch]
        measured = {epoch:score(labels[np.isfinite(p)],p[np.isfinite(p)],.5) for epoch,p in inner_predictions.items()}
        selected = max(epochs,key=lambda e:(measured[e]['macro_f1'],measured[e]['balanced_accuracy'],-e))
        fit = ~outer
        train,held,scaler = fold_inputs(raw,fit,outer)
        probabilities,members = ensemble_checkpoints(train,labels[fit],held,[selected])
        predictions[outer]=probabilities[selected]
        metrics = score(labels[outer],probabilities[selected],.5)
        folds.append({'pair':pair,'epochs':selected,'inner_scores':measured,'outer_metrics':metrics})
        artifact = {'name':'temporal_cnn','recipe':RECIPE,'common_settings':report['settings'],
            'held_pair':pair,'epochs':selected,'training_experiments':sorted(set(experiments[fit].tolist())),
            'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
            'feature_order':signals,'parameter_order':['kernels','conv_bias','output_weights','output_bias'],'members':members}
        (output/f'temporal_cnn_pair{pair[0]}_{pair[1]}.json').write_text(json.dumps(artifact,indent=2,allow_nan=False),encoding='utf-8')
        print('epochs:',selected,'macro F1:',metrics['macro_f1'],flush=True)
    assert np.isfinite(predictions[scored]).all()
    aggregate = score(labels[scored],predictions[scored],.5)
    per_experiment = {}
    for e in sorted(set(experiments[scored].tolist())):
        mask=experiments==e
        mean=float(predictions[mask].mean())
        per_experiment[str(e)]={'metrics':score(labels[mask],predictions[mask],.5),'mean_worn_score':mean,
            'run_correct':bool((mean>=.5)==bool(labels[mask][0]))}
    aggregate['experiments_correct']=sum(r['run_correct'] for r in per_experiment.values())
    report['models']['temporal_cnn']={'aggregate':aggregate,'per_experiment':per_experiment,'folds':folds}
    assert all(hash_file(path)==digest for path,digest in protected.items())
    report['protected_hashes']={str(p.relative_to(ROOT)):h for p,h in protected.items()}
    (output/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    with (output/'outer_predictions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['model','window_id','experiment_id','actual','worn_score','prediction'])
        writer.writeheader()
        for i in np.flatnonzero(scored):
            writer.writerow(dict(model='temporal_cnn',window_id=development[i]['window_id'],experiment_id=int(experiments[i]),
                actual=int(labels[i]),worn_score=float(predictions[i]),prediction=int(predictions[i]>=.5)))
    print('AGGREGATE:',json.dumps(aggregate))
    print('Saved:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.run: main()
    else: parser.print_help()

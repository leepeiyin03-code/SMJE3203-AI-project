"""Saved grouped CNN scores -> five-second monitoring updates. No training."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from cnn_core import ROOT, read_rows
from prepare_clean_dataset import STAGE
from train_temporal_cnn import score


def main(folder):
    hashes={}
    def track(path):
        hashes[path]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    report=json.loads(track(folder/'comparison.json').read_text())
    assert report['settings']['dataset']=='cleaned_10' and report['settings']['threshold']==.5
    metadata={r['window_id']:r for split in ('train','validation')
        for r in read_rows(track(ROOT/'Dataset/cleaned_10'/f'{split}_features.csv'))}
    expected_experiments={1,2,3,6,8,11,12,13,14,15}
    source=[r for r in read_rows(track(folder/'outer_predictions.csv')) if r['model']=='temporal_cnn']
    expected={key for key,r in metadata.items() if int(r['experiment_id']) in expected_experiments}
    assert len(source)==len({r['window_id'] for r in source})==len(expected)
    assert {r['window_id'] for r in source}==expected
    grouped={}
    for r in source:
        info=metadata[r['window_id']]
        p=float(r['worn_score'])
        assert np.isfinite(p) and 0<=p<=1 and int(r['prediction'])==int(p>=.5)
        e,label=int(r['experiment_id']),int(r['actual'])
        assert e==int(info['experiment_id']) and label==int(info['tool_worn']) and int(info['n_samples'])==10
        grouped.setdefault(e,[]).append(dict(window_id=r['window_id'],end=int(info['end_sample'])*.1,score=p,label=label,stage=info['machining_process']))
    updates=[]
    for e,windows in sorted(grouped.items()):
        raw=read_rows(track(ROOT/'Dataset'/f'experiment_{e:02d}.csv'))
        end=(len(raw)-1)*.1
        for tick in range(1,math.ceil(end/5.)+1):
            time=tick*5.
            first=max(0,math.floor((time-5.)/.1+1e-8)+1)
            last=min(len(raw)-1,math.floor(time/.1+1e-8))
            cutting=False
            for i in range(first,last+1):
                match=STAGE.fullmatch((raw[i].get('Machining_Process') or '').strip())
                if match and int(match[1]) in (1,2,3): cutting=True
            active=time<=end+1e-8 and cutting
            recent=[r for r in windows if time-5.<r['end']<=time+1e-8]
            p=float(np.mean([r['score'] for r in recent])) if recent else None
            updates.append(dict(experiment_id=e,tick_seconds=time,actual=windows[0]['label'],active_within_recording=active,
                count=len(recent),window_ids=';'.join(sorted(r['window_id'] for r in recent)),
                stages=';'.join(sorted({r['stage'] for r in recent})),worn_score=p,prediction=int(p>=.5) if p is not None else None))
    active=[r for r in updates if r['active_within_recording']]
    covered=[r for r in active if r['count']]
    def measured(rows):
        return score(np.array([r['actual'] for r in rows]),np.array([r['worn_score'] for r in rows]),.5) if rows else None
    result={'source_folder':str(folder),'settings':dict(update_seconds=5.,lookback_seconds=5.,threshold=.5,sample_interval_seconds=.1),
        'coverage':dict(scheduled_updates=len(updates),active_updates=len(active),matched_scored_updates=len(covered),
            active_abstentions=len(active)-len(covered),active_coverage=len(covered)/len(active)),
        'metrics':measured(covered),'per_experiment':{str(e):measured([r for r in covered if r['experiment_id']==e]) for e in sorted(grouped)},
        'source_hashes':{str(p.relative_to(ROOT)):h for p,h in hashes.items()},
        'notes':['Original CNN only. Five-second mean of completed scores in (tick-5,tick].',
                 'No future values, interpolation or stale carry-forward. Missing updates abstain.',
                 'Mean may combine stages. Exclude beyond-recording and inactive ticks from metrics.',
                 'Exploratory development update-level metrics, not an independent final test.']}
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    activation=report['recipes']['temporal_cnn'].get('activation','relu')
    parent='Results/leaky_relu_cnn/update_runs' if activation=='leaky_relu' else 'Results/original_cnn/update_runs'
    output=ROOT/parent/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    (output/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    with (output/'updates.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(updates[0]));writer.writeheader();writer.writerows(updates)
    print(json.dumps({k:result[k] for k in ('coverage','metrics')},indent=2))
    print('Saved:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'Results/leaky_relu_cnn/reference')
    args=parser.parse_args()
    main(args.results.resolve())

"""Compare fixed 5s and trailing 30s decisions using saved Leaky ReLU scores.

No training, threshold selection, test use or filling unavailable updates.
The 30s score is an equal-weight mean of available 5s update scores, not a
direct mean over all one-second windows. This matches the friend's smoothing rule.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from cnn_core import ROOT, read_rows
from train_temporal_cnn import score

THRESHOLD = .50
LOOKBACK = 30.
EXPERIMENTS = {1,2,3,6,8,11,12,13,14,15}


def recent_updates(history, experiment, time):
    return [r for r in history if r['experiment_id']==experiment
            and time-LOOKBACK < r['tick_seconds'] <= time]


def measured(rows, field):
    return score(np.array([r['actual'] for r in rows]),
                 np.array([r[field] for r in rows]), THRESHOLD) if rows else None


def main(folder):
    paths = [folder/'updates.csv',folder/'metrics.json']
    hashes = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    source = json.loads(paths[1].read_text())
    assert source['settings']['threshold']==THRESHOLD
    assert source['settings']['lookback_seconds']==source['settings']['update_seconds']==5.
    records, seen = [], set()
    for r in read_rows(paths[0]):
        e,t,label,count = int(r['experiment_id']),float(r['tick_seconds']),int(r['actual']),int(r['count'])
        assert e in EXPERIMENTS and (e,t) not in seen and label in (0,1) and count>=0
        assert np.isfinite(t) and t>0 and np.isclose(t%5.,0.)
        assert r['active_within_recording'] in ('True','False')
        seen.add((e,t))
        p = float(r['worn_score']) if count else None
        if count:
            assert np.isfinite(p) and 0<=p<=1 and int(r['prediction'])==int(p>=THRESHOLD)
        else:
            assert r['worn_score']==r['prediction']==''
        records.append(dict(experiment_id=e,tick_seconds=t,actual=label,count=count,
            active_within_recording=r['active_within_recording']=='True',score_5s=p,stages=r['stages']))
    records.sort(key=lambda r:(r['experiment_id'],r['tick_seconds']))
    for e in EXPERIMENTS:
        assert len({r['actual'] for r in records if r['experiment_id']==e})==1
    active = [r for r in records if r['active_within_recording']]
    covered = [r for r in active if r['count']]
    assert len(records)==source['coverage']['scheduled_updates']
    assert len(active)==source['coverage']['active_updates']
    assert len(covered)==source['coverage']['matched_scored_updates']
    assert measured(covered,'score_5s')==source['metrics']
    for r in records:
        if not r['active_within_recording'] or not r['count']:
            # A past score must not turn a currently unavailable tick into a prediction.
            r.update(score_30s=None,prediction_5s=None,prediction_30s=None,
                     contributing_updates=0,earliest_update_seconds=None,contributing_stages='')
            continue
        recent = recent_updates(covered,r['experiment_id'],r['tick_seconds'])
        r.update(score_30s=float(np.mean([p['score_5s'] for p in recent])),
                 contributing_updates=len(recent),earliest_update_seconds=min(p['tick_seconds'] for p in recent),
                 contributing_stages=';'.join(sorted({s for p in recent for s in p['stages'].split(';') if s})))
        r['prediction_5s']=int(r['score_5s']>=THRESHOLD)
        r['prediction_30s']=int(r['score_30s']>=THRESHOLD)
    changes = {
        'became_correct':sum(r['prediction_5s']!=r['actual'] and r['prediction_30s']==r['actual'] for r in covered),
        'became_incorrect':sum(r['prediction_5s']==r['actual'] and r['prediction_30s']!=r['actual'] for r in covered)}
    report = {'source_folder':str(folder),'settings':{'threshold':THRESHOLD,'update_seconds':5.,'trailing_history_seconds':LOOKBACK,
        'rule':'Equal-weight mean of available scored active 5s updates in (tick-30,tick].'},
        'coverage':source['coverage'],'metrics':{key:measured(covered,'score_'+key) for key in ('5s','30s')},
        'changes':changes,'history_support':{
            'six_contributing_updates':sum(r['contributing_updates']==6 for r in covered),
            'fewer_than_six':sum(r['contributing_updates']<6 for r in covered)},
        'per_experiment':{str(e):{key:measured([r for r in covered if r['experiment_id']==e],'score_'+key)
            for key in ('5s','30s')} for e in sorted(EXPERIMENTS)},
        'source_hashes':{str(p):h for p,h in hashes.items()},
        'notes':['Same scored active ticks and unchanged .50 threshold; no new availability claimed.',
            'No future scores or crossing experiments. Missing current scores continue to abstain.',
            'Early run/gap histories may contain fewer than six updates; support is recorded.',
            'History can span stages and gaps within 30s; no interpolation or gap reset is applied.',
            'Longer history may delay changes. Fixed-condition recordings cannot measure true onset detection delay.',
            'These are update-level developmental results; correlated updates and repeated comparisons limit independent evidence.',
            'No training, test data, weight search or threshold adjustment.']}
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    output = ROOT/'Results/leaky_relu_cnn/lookback_comparisons'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    (output/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    with (output/'updates.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print(json.dumps({k:report[k] for k in ('coverage','metrics','changes','history_support')},indent=2))
    print('Saved:',output)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'Results/leaky_relu_cnn/selected')
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--run',action='store_true')
    action.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        history=[dict(experiment_id=e,tick_seconds=t,score_5s=p) for e,t,p in
                 [(1,5,.9),(1,10,.2),(1,35,.6),(1,40,.8),(1,45,.1),(2,40,.99)]]
        recent=recent_updates(history,1,40.)
        assert [r['tick_seconds'] for r in recent]==[35,40]
        assert np.isclose(np.mean([r['score_5s'] for r in recent]),.7)
        assert recent_updates(history,1,100.)==[]
        assert recent_updates(history,1,5.)==history[:1]
        print('Toy causal timing, open-left boundary, experiment isolation and short histories passed. No saved results processed.')
    elif args.run:
        main(args.results.resolve())
    else:
        parser.print_help()

"""Compare original ReLU and candidate monitoring updates, using saved scores only."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from cnn_core import ROOT, read_rows
from train_temporal_cnn import score

EXPERIMENTS={1,2,3,6,8,11,12,13,14,15}


def changes(rows):
    return {
        'became_correct':sum(r['original_prediction']!=r['actual'] and r['candidate_prediction']==r['actual'] for r in rows),
        'became_incorrect':sum(r['original_prediction']==r['actual'] and r['candidate_prediction']!=r['actual'] for r in rows),
        'both_wrong':sum(r['original_prediction']!=r['actual'] and r['candidate_prediction']!=r['actual'] for r in rows),
        'both_correct':sum(r['original_prediction']==r['actual'] and r['candidate_prediction']==r['actual'] for r in rows)}


def measured(rows, prefix):
    return score(np.array([r['actual'] for r in rows]), np.array([r[prefix+'_score'] for r in rows]), .5) if rows else None


def main(candidate_folder):
    original_folder=ROOT/'Results/original_cnn/reference'
    paths=[original_folder/'five_second_updates.csv',original_folder/'five_second_metrics.json',
           candidate_folder/'updates.csv',candidate_folder/'metrics.json']
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    original_report=json.loads(paths[1].read_text())
    candidate_report=json.loads(paths[3].read_text())
    assert original_report['settings']==candidate_report['settings']
    assert original_report['settings']['threshold']==.5
    maps=[]
    for path in (paths[0],paths[2]):
        records=read_rows(path)
        mapping={(int(r['experiment_id']),float(r['tick_seconds'])):r for r in records}
        assert len(mapping)==len(records) and {k[0] for k in mapping}==EXPERIMENTS
        maps.append(mapping)
    assert set(maps[0])==set(maps[1])
    joined=[]
    for key in sorted(maps[0]):
        old,new=maps[0][key],maps[1][key]
        for field in ('actual','active_within_recording','count','window_ids','stages'):
            assert old[field]==new[field], (key,field)
        assert old['active_within_recording'] in ('True','False')
        count=int(old['count'])
        ids=old['window_ids'].split(';') if old['window_ids'] else []
        assert count>=0 and len(ids)==len(set(ids))==count
        values={}
        for prefix,row,score_key,prediction_key in [
            ('original',old,'original_cnn_score','original_cnn_prediction'),
            ('candidate',new,'worn_score','prediction')]:
            p=float(row[score_key]) if count else None
            if count:
                assert np.isfinite(p) and 0<=p<=1 and int(row[prediction_key])==int(p>=.5)
            else:
                assert row[score_key]==row[prediction_key]==''
            values[prefix+'_score']=p
            values[prefix+'_prediction']=int(p>=.5) if count else None
        joined.append(dict(experiment_id=key[0],tick_seconds=key[1],actual=int(old['actual']),
            active_within_recording=old['active_within_recording']=='True',count=count,
            window_ids=old['window_ids'],stages=old['stages'],**values))
    active=[r for r in joined if r['active_within_recording']]
    covered=[r for r in active if r['count']]
    assert len(covered)==original_report['coverage']['matched_scored_updates']==candidate_report['coverage']['matched_scored_updates']
    result={'source_folders':{'original':str(original_folder),'candidate':str(candidate_folder)},
        'candidate_model_source':candidate_report['source_folder'],'coverage':candidate_report['coverage'],
        'metrics':{p:measured(covered,p) for p in ('original','candidate')},
        'changes':changes(covered),'per_experiment':{},
        'notes':['Identical experiment/tick, labels, contributing windows, stages and coverage verified.',
                 'Fixed five-second means and threshold .50; no training, tuning or test data use.',
                 'Repeated development analysis is exploratory; correlated updates are not independent runs.']}
    assert result['metrics']['original']==original_report['metrics']
    assert result['metrics']['candidate']==candidate_report['metrics']
    table=[]
    for e in sorted(EXPERIMENTS):
        rows=[r for r in covered if r['experiment_id']==e]
        assert len({r['actual'] for r in rows})==1
        summary={'experiment_id':e,'condition':'Worn' if rows[0]['actual'] else 'Unworn',
            'scored_updates':len(rows),'original_incorrect':sum(r['original_prediction']!=r['actual'] for r in rows),
            'candidate_incorrect':sum(r['candidate_prediction']!=r['actual'] for r in rows),**changes(rows)}
        table.append(summary)
        result['per_experiment'][str(e)]={'summary':summary,**{p:measured(rows,p) for p in ('original','candidate')}}
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    result['source_hashes']={str(p):h for p,h in hashes.items()}
    output=ROOT/'Results/cnn_update_comparisons'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    (output/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for name,records in [('per_experiment.csv',table),('matched_updates.csv',joined)]:
        with (output/name).open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print('Experiment Condition Updates Original errors Candidate errors Corrected Spoiled')
    for r in table:
        print(f"{r['experiment_id']:10} {r['condition']:9} {r['scored_updates']:7} {r['original_incorrect']:15} {r['candidate_incorrect']:16} {r['became_correct']:9} {r['became_incorrect']:7}")
    print('TOTAL CHANGES:',json.dumps(result['changes']))
    print('Saved:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=ROOT/'Results/leaky_relu_cnn/reference')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        toy=[{'actual':0,'original_prediction':a,'candidate_prediction':b} for a,b in [(0,0),(0,1),(1,0),(1,1)]]
        assert changes(toy)==dict(became_correct=1,became_incorrect=1,both_wrong=1,both_correct=1)
        print('Toy correctness/change counts passed. No saved results processed or training run.')
    elif args.candidate:
        main(args.candidate.resolve())
    else:
        parser.error('Supply --candidate, or use --check')

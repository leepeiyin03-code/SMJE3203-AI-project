"""Describe matched-stage signals; this script does not fit an ANN."""

import csv
from datetime import datetime, timezone

import numpy as np

from train_ann import ROOT, load_data


SETTINGS = {
    'dataset': 'cleaned',
    'experiments': [11, 12, 17, 18],
    'features': ['X1_OutputCurrent__mean', 'Y1_OutputCurrent__mean',
                 'S1_OutputPower__mean'],
}


def main():
    _, splits = load_data(ROOT / 'Dataset' / SETTINGS['dataset'])
    rows = [row for subset in splits.values() for row in subset
            if int(row['experiment_id']) in SETTINGS['experiments']]
    stages = sorted({row['machining_process'] for row in rows})
    records = []
    print('Descriptive audit: same feed rate, different pressures/conditions.')
    print('Experiments 11/12/17 are unworn; experiment 18 is worn.')
    print('Means below average prepared window statistics, not raw instantaneous readings.')
    for stage in stages:
        print(f'\n{stage}')
        for feature in SETTINGS['features']:
            print(f'  {feature}')
            for experiment in SETTINGS['experiments']:
                subset = [row for row in rows if int(row['experiment_id']) == experiment
                          and row['machining_process'] == stage]
                if not subset:
                    print(f'    Experiment {experiment}: no complete windows')
                    records.append({'stage': stage, 'feature': feature,
                                    'experiment': experiment, 'windows': 0})
                    continue
                values = np.array([float(row[feature]) for row in subset])
                record = {
                    'stage': stage, 'feature': feature, 'experiment': experiment,
                    'windows': len(values), 'condition': subset[0]['tool_condition'],
                    'split': subset[0]['split'], 'feedrate': subset[0]['feedrate'],
                    'clamp_pressure': subset[0]['clamp_pressure'],
                    'mean': float(values.mean()), 'std': float(values.std()),
                    'min': float(values.min()), 'max': float(values.max()),
                }
                records.append(record)
                print(f"    Experiment {experiment}: n={len(values):2d}, "
                      f"mean={record['mean']:.6g}, std={record['std']:.6g}, "
                      f"range=[{record['min']:.6g}, {record['max']:.6g}]")
    folder = ROOT / 'Results' / 'audits'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = folder / f'stage_audit_{stamp}.csv'
    fields = ['stage', 'feature', 'experiment', 'windows', 'condition', 'split',
              'feedrate', 'clamp_pressure', 'mean', 'std', 'min', 'max']
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f'\nSaved: {path}')
    print('Small, correlated samples: differences do not establish their cause.')
    print('Experiments 17/18 are diagnostic here; do not use them to select features '
          'and later claim an untouched test.')


if __name__ == '__main__':
    main()

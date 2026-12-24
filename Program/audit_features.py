"""Describe unworn feature distributions without training a model.

Run manually: python audit_features.py
Large differences are descriptive flags, not proof of a faulty sensor or cause.
"""

import csv
from datetime import datetime, timezone

import numpy as np

from train_ann import ROOT, load_data, matrix


SETTINGS = {
    'dataset': 'cleaned',
    'focus_experiment': 17,
    'flag_standard_deviations': 2.0,
    'show_top': 12,
}


def main():
    manifest, splits = load_data(ROOT / 'Dataset' / SETTINGS['dataset'])
    features = manifest['compact_sensor_features']
    reference_rows = [row for row in splits['train'] if int(row['tool_worn']) == 0]
    reference = matrix(reference_rows, features)
    means, scales = reference.mean(axis=0), reference.std(axis=0)
    lower, upper = reference.min(axis=0), reference.max(axis=0)
    # These describe pooled training windows; long experiments contribute more.
    unworn_rows = [row for rows in splits.values() for row in rows
                   if int(row['tool_worn']) == 0]
    experiments = sorted({int(row['experiment_id']) for row in unworn_rows})
    records = []
    for experiment in experiments:
        rows = [row for row in unworn_rows if int(row['experiment_id']) == experiment]
        values = matrix(rows, features)
        for column, feature in enumerate(features):
            mean = float(values[:, column].mean())
            constant = bool(scales[column] == 0)
            shift = None if constant else float((mean - means[column]) / scales[column])
            outside = float(np.mean((values[:, column] < lower[column])
                                    | (values[:, column] > upper[column])))
            records.append({
                'experiment_id': experiment, 'split': rows[0]['split'],
                'windows': len(rows), 'feature': feature,
                'mean': mean, 'std': float(values[:, column].std()),
                'min': float(values[:, column].min()), 'max': float(values[:, column].max()),
                'training_unworn_mean': float(means[column]),
                'training_unworn_std': float(scales[column]),
                'training_unworn_min': float(lower[column]),
                'training_unworn_max': float(upper[column]),
                'mean_shift_in_training_std': shift,
                'training_constant': constant,
                'fraction_outside_training_range': outside,
                'flag_large_mean_shift': (abs(shift) >= SETTINGS['flag_standard_deviations']
                                          if shift is not None else mean != means[column]),
            })
    output = ROOT / 'Results' / 'audits'
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = output / f'feature_audit_{stamp}.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print('Reference: unworn TRAINING windows only; no model fitting.')
    print('Included unworn experiments:', experiments)
    print('Means are weighted by window count; correlated windows are not independent evidence.')
    focus = [record for record in records
             if record['experiment_id'] == SETTINGS['focus_experiment']]
    focus.sort(key=lambda row: (
        row['flag_large_mean_shift'] and row['training_constant'],
        abs(row['mean_shift_in_training_std']) if row['mean_shift_in_training_std'] is not None else 0),
        reverse=True)
    print(f"\nExperiment {SETTINGS['focus_experiment']}: largest descriptive mean shifts")
    for record in focus[:SETTINGS['show_top']]:
        shift = record['mean_shift_in_training_std']
        text = 'constant reference' if shift is None else f'{shift:+.2f} SD'
        print(f"{record['feature']:35s} {text:>18s} | "
              f"outside training range {record['fraction_outside_training_range']:.1%}")
    print(f'\nAll per-experiment statistics saved: {path}')
    print('Flags are descriptive, not significance tests or feature-selection recommendations.')
    print('Keep experiment 17 diagnostic; using it to guide changes makes it development data.')


if __name__ == '__main__':
    main()

"""Describe raw cutting signals and source warning flags; no training or edits."""

import csv
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from train_ann import ROOT


SETTINGS = {
    'experiments': [1, 2, 3, 6, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18],
    'signals': [f'{axis}_{signal}' for axis in ('X1', 'Y1', 'S1')
                for signal in ('OutputCurrent', 'CurrentFeedback')]
               + ['S1_OutputPower'],
    'print_experiments': [11, 12, 17, 18],
}
STAGES = {f'Layer {layer} {direction}' for layer in (1, 2, 3)
          for direction in ('Up', 'Down')}


def number(row, name):
    try:
        value = float(row[name])
        return value if np.isfinite(value) else None
    except (ValueError, TypeError, KeyError):
        return None


def main():
    records = []
    for experiment in SETTINGS['experiments']:
        path = ROOT / 'Dataset' / f'experiment_{experiment:02d}.csv'
        with path.open(newline='', encoding='utf-8-sig') as stream:
            cutting = [row for row in csv.DictReader(stream)
                       if row.get('Machining_Process', '').strip() in STAGES]
        for stage in ['ALL CUTTING'] + sorted(STAGES):
            rows = cutting if stage == 'ALL CUTTING' else [row for row in cutting
                    if row['Machining_Process'].strip() == stage]
            groups = {'all': rows, 'source_flagged': [], 'source_unflagged': []}
            unknown = 0
            for row in rows:
                feed = number(row, 'M1_CURRENT_FEEDRATE')
                position = number(row, 'X1_ActualPosition')
                program = number(row, 'M1_CURRENT_PROGRAM_NUMBER')
                if feed is None or position is None or program is None:
                    unknown += 1
                    continue
                flagged = feed == 50 or position == 198 or program != 0
                groups['source_flagged' if flagged else 'source_unflagged'].append(row)
            for group, subset in groups.items():
                for signal in SETTINGS['signals']:
                    values = [number(row, signal) for row in subset]
                    valid = [value for value in values if value is not None]
                    frequencies = Counter(valid)
                    common = frequencies.most_common(3)
                    records.append({
                        'experiment': experiment, 'stage': stage, 'group': group,
                        'signal': signal, 'rows': len(subset), 'valid': len(valid),
                        'missing_or_nonfinite': len(subset) - len(valid),
                        'unknown_warning_status_in_stage': unknown,
                        'distinct_values': len(frequencies),
                        'min': min(valid) if valid else '',
                        'max': max(valid) if valid else '',
                        'mean': float(np.mean(valid)) if valid else '',
                        'std': float(np.std(valid)) if valid else '',
                        'most_common_values_counts': str(common),
                        'top_value_fraction': common[0][1] / len(valid) if valid else '',
                    })
        if experiment in SETTINGS['print_experiments']:
            print(f'\nExperiment {experiment}: raw cutting rows={len(cutting)}')
            for record in records:
                if (record['experiment'] == experiment and record['stage'] == 'ALL CUTTING'
                        and record['group'] == 'all'):
                    print(f"  {record['signal']}: unique={record['distinct_values']}, "
                          f"range=[{record['min']}, {record['max']}], "
                          f"top values/counts={record['most_common_values_counts']}")
    folder = ROOT / 'Results' / 'audits'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = folder / f'raw_signal_audit_{stamp}.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f'\nFull stage/flag breakdown saved: {path}')
    print('Raw cutting rows are audited before cleaner exclusions.')
    print('Source warning union includes nonzero program numbers; this differs from cleaner exclusions.')
    print('Repeated values can reflect rounding or stable operation; they do not prove clipping.')
    print('Units are not independently verified. These diagnostics must not be used as final test scores.')


if __name__ == '__main__':
    main()

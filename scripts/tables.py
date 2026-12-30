"""
The tables of the paper, from results/windows/*.csv.gz. Needs neither the datasets nor a GPU.

  python scripts/tables.py            -> results/tables/*.csv and results/RESULTS.md

Every number is computed per recording for each of the three training repeats, averaged over the repeats and then over the recordings.
The estimates of several networks are never averaged, so the errors are those of ONE network.
"""
import pandas as pd

from duobeat.evaluation import MAIN, NAMES, calibration, per_recording, summary
from duobeat.paths import RESULTS

OUT = RESULTS / 'tables'
OUT.mkdir(parents=True, exist_ok=True)
pct = lambda v: f'{100 * v:.0f}%'
lines = ['# Results', '', 'Written by `scripts/tables.py`. MAE in BPM. Reported: share of the windows with a confidence of at least 0.8.', '']


def table(title, note, head, rows):
    lines.extend([f'## {title}', '', *([note, ''] if note else []), '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)])
    lines.extend('| ' + ' | '.join(map(str, r)) + ' |' for r in rows)
    lines.append('')


def main_rows(s):
    return [[NAMES[r.dataset], r.recordings, f'{r.mae_reported:.2f} ± {r.mae_reported_sd:.2f}', f'{r.mae_reported_median:.2f}', pct(r.reported),
             pct(r.within_5), f'{100 * r.above_10:.1f}%', f'{r.mae_every_window:.2f} ± {r.mae_every_window_sd:.2f}'] for r in s.itertuples()]


HEAD = ['Test set', 'Recordings', 'MAE of the reported values', 'Median', 'Reported', 'Within 5 BPM', 'More than 10 BPM off', 'MAE of every window']
folds = pd.read_csv(RESULTS / 'windows' / 'folds.csv.gz')
s = summary(folds)
s.to_csv(OUT / 'main.csv', index=False, float_format='%.5f')
table('People the network had never seen', 'Cross-validation over people, 15 folds and 3 training repeats (`models/folds`).', HEAD, main_rows(s[s.dataset.isin(MAIN)]))

for name, title, note in (
        ('unseen', 'Datasets the network had never seen', 'The whole dataset, all people and devices, was left out of training (`models/unseen`).'),
        ('one_model', 'One network for all datasets', 'Trained once on a fixed group of people and tested on everybody else (`models/one_model`).')):
    s = summary(pd.read_csv(RESULTS / 'windows' / f'{name}.csv.gz'))
    s.to_csv(OUT / f'{name}.csv', index=False, float_format='%.5f')
    table(title, note, HEAD, main_rows(s[s.dataset.isin(MAIN)]))

rows = []
for act, g in folds[folds.dataset != 'ieee_test'].groupby('activity', sort=False):
    s = summary(g)
    rows.append(s.assign(activity=act))
act = pd.concat(rows, ignore_index=True)
act = act[act.dataset.isin(MAIN)]
act.to_csv(OUT / 'activities.csv', index=False, float_format='%.5f')
for d in MAIN[:3]:
    g = act[act.dataset == d].sort_values('mae_reported')
    table(f'Activities, {NAMES[d]}', '', ['Activity', 'People', 'MAE of the reported values', 'Reported', 'MAE of every window'],
          [[r.activity.replace('_', ' ').lower(), r.recordings, f'{r.mae_reported:.2f}', pct(r.reported), f'{r.mae_every_window:.2f}'] for r in g.itertuples()])

c = calibration(folds)
c['gap'] = (c.confidence - c.right).abs() * c.share
e = c.groupby(['dataset', 'repeat']).gap.sum().groupby('dataset').mean()
c.to_csv(OUT / 'calibration.csv', index=False, float_format='%.5f')
table('Is the confidence honest?', 'Average distance between the stated probability and how often the HR really was within 5 BPM, in percentage points.',
      ['Test set', 'Distance'], [[NAMES[d], f'{100 * e[d]:.1f}'] for d in MAIN])

lines.extend(['![Confidence against the share that was right](../assets/calibration.png)', '', '## Error against the share reported', '',
              '![Error against the share of the windows reported](../assets/error_share.png)', ''])

p = per_recording(folds)
p.to_csv(OUT / 'per_person.csv', index=False, float_format='%.5f')
f = OUT / 'devices.csv'
if f.exists():
    d = pd.read_csv(f)
    table('Against the heart rate of the devices', 'Same windows for both: those DuoBeat reports and the device has a value for (`scripts/compare_devices.py`).',
          ['Device', 'Recordings', 'MAE of the device', 'MAE of DuoBeat', 'DuoBeat better for'],
          [[f'{r.device}, {NAMES[r.dataset].split(",")[0]}', r.people, f'{r.device_mae:.2f}', f'{r.duobeat_mae:.2f}', f'{r.better_for} of {r.people}'] for r in d.itertuples()])
(RESULTS / 'RESULTS.md').write_text('\n'.join(lines))
print('\n'.join(lines))

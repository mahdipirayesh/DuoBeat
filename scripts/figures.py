"""
The figures of the README, from the files in results/. Needs neither the datasets nor a GPU.

  python scripts/figures.py [--only session,activities,error_share,calibration]        -> assets/*.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from duobeat.evaluation import MAIN, NAMES, calibration as calibration_table, error_against_share
from duobeat.paths import RESULTS

OUT = Path(__file__).resolve().parents[1] / 'assets'
INK, MUTED, GRID = '#191919', '#5c5c5c', '#e6e6e6'
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'
STYLE = {'dalia': (BLUE, 'o', '-'), 'galaxy': (ORANGE, 's', '-'), 'galaxy_e4': (GREEN, 'D', '-'), 'ieee_test': ('#4a4a4a', '^', (0, (3, 1.5)))}
THRESHOLD = 0.8
FONT = next(f for f in ('Nimbus Sans', 'Helvetica', 'Arial', 'DejaVu Sans') if f in font_manager.get_font_names())
plt.rcParams.update({'font.family': FONT, 'font.size': 8, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.edgecolor': '#b5b5b5', 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 0, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'legend.fontsize': 8, 'lines.solid_capstyle': 'round', 'hatch.linewidth': 0.5})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=220, facecolor='white')
    plt.close(fig)
    print(OUT / f'{name}.png')


def session():
    """Heart rate over time for two people: ECG, DuoBeat after rejection, and the device."""
    w = pd.read_csv(RESULTS / 'windows' / 'folds.csv.gz')
    w = w.merge(pd.read_csv(RESULTS / 'windows' / 'devices.csv.gz'), on=['file', 'window_end_s'], how='left', validate='one_to_one')
    rest, daily, exercise = '#d5dbf0', '#e9e9e9', '#fbd9c3'
    names = {'sitting': ('Rest (sitting)', rest), 'stairs': ('Stairs', exercise), 'table_soccer': ('Table\nsoccer', exercise), 'cycling': ('Cycling', exercise),
             'driving': ('Driving', daily), 'lunch': ('Lunch', daily), 'walking': ('Walking', exercise), 'working': ('Desk work', daily), 'Rest': ('Rest', rest),
             'treadmill_walking': ('Walking', exercise), 'treadmill_jogging': ('Jogging', exercise), 'treadmill_running': ('Running', exercise)}
    day = w[w.recording == 'dalia_S2'].sort_values('t_unix')
    run = w[w.recording == 'galaxy_P18'].sort_values('t_unix')
    act = run.activity.to_numpy()                  # from the rest before the treadmill to the end
    k = np.flatnonzero(act == 'treadmill_walking')[0]
    k = np.flatnonzero(act[:k] == 'Rest')[-1]
    run = run.iloc[np.flatnonzero(act[:k] != 'Rest')[-1] + 1:]

    width, height = 7.16, 6.18
    fig = plt.figure(figsize=(width, height))
    box = lambda top, h: fig.add_axes([0.47 / width, (height - top - h) / height, (width - 0.57) / width, h / height])
    for g, title, device, every, step, minor, tops in ((day, '(a) Daily life, PPG-DaLiA', 'Empatica E4', 60, 10, 5, (0.27, 2.01)),
                                                       (run, '(b) Treadmill, GalaxyPPG', 'Galaxy Watch 5', 10, 2, 1, (3.95,))):
        t = (g.t_unix - g.t_unix.iloc[0]).to_numpy() / 60
        end, act = t[-1] + np.median(np.diff(t)), g.activity.to_numpy()
        ref, dev, us = g.reference.to_numpy(), g.device_hr.to_numpy(), np.where(g.confidence_0 >= THRESHOLD, g.hr_0, np.nan)
        cut = lambda y: np.where(np.r_[np.diff(t) > 5 / 60, False], np.nan, y)       # no line across missing data
        pick = lambda shift: np.unique(np.clip(np.searchsorted(t, np.arange(every * shift / 60, t[-1], every / 60)), 0, len(t) - 1))
        parts = np.flatnonzero(np.r_[True, act[1:] != act[:-1], True])
        values = np.concatenate([ref, dev, us])
        for n, top in enumerate(tops):
            x0, x1 = (70 * n, 70 * n + 70) if len(tops) > 1 else (0, end)
            ax, ribbon = box(top, 1.08), box(top + 1.115, 0.27)
            for i, k in zip(parts[:-1], parts[1:]):
                s, e = max(t[i], x0), min(t[k] if k < len(t) else end, x1)
                if s >= e:
                    continue
                if act[i] not in names:            # between two activities
                    ribbon.add_patch(Rectangle((s, 0), e - s, 1, fc='white', ec='#c9c9c9', hatch='//////', lw=0))
                else:
                    label, c = names[act[i]]
                    if c == rest:
                        ax.axvspan(s, e, color='#eef1fa', lw=0, zorder=0)
                    ax.axvline(s, color='#808080', lw=0.75, ls=(0, (3, 2)), zorder=1)
                    ax.axvline(e, color='#c4c4c4', lw=0.6, zorder=1)
                    ribbon.add_patch(Rectangle((s, 0), e - s, 1, fc=c, lw=0))
                    ribbon.text((s + e) / 2, 0.47, label, ha='center', va='center', fontsize=7.5, linespacing=0.88)
                ribbon.add_patch(Rectangle((s, 0), e - s, 1, fc='none', ec='#6f6f6f', lw=0.6, clip_on=False))
            ax.plot(t, cut(ref), color=INK, lw=1.0, zorder=2)
            ax.plot(t, cut(dev), color=GREEN, lw=0.85, alpha=0.85, zorder=3)
            ax.plot(t, cut(us), color=BLUE, lw=0.85, alpha=0.85, zorder=4)
            for y, q, m, c, size in ((dev, pick(1), '^', GREEN, 4.4), (us, pick(0.5), 'o', BLUE, 4.1)):
                q = q[(t[q] >= x0) & (t[q] <= x1)]
                ax.plot(t[q], y[q], m, ms=size, mfc=c, mec='white', mew=0.4, zorder=6, clip_on=False)
            ax.set_ylim(np.nanmin(values) - 5, np.nanmax(values) + 5)
            ax.yaxis.set_major_locator(plt.MultipleLocator(20))
            ax.grid(axis='y')
            ax.set_ylabel('heart rate (BPM)', fontsize=7.5)
            ax.set_title(title if n == 0 else '(a) continued', pad=5)
            panels = [ax, ribbon]
            if len(tops) == 1:                     # when each of the three has a value
                bars = box(top + 1.455, 0.42)
                panels.append(bars)
                step_min = np.median(np.diff(t))
                for y, (v, c) in enumerate(((ref, '#474a52'), (us, BLUE), (dev, GREEN))):
                    ok = np.isfinite(v)
                    q = np.r_[np.flatnonzero(np.r_[True, np.diff(t) > 1.5 * step_min] | (ok != np.r_[False, ok[:-1]])), len(t)]
                    bars.add_patch(Rectangle((0, y - 0.34), end, 0.68, fc='#f1f1f1', lw=0))
                    bars.broken_barh([(t[i], t[k - 1] - t[i] + step_min) for i, k in zip(q[:-1], q[1:]) if ok[i]], (y - 0.34, 0.68), color=c, lw=0)
                bars.set_ylim(2.5, -0.5)
                bars.set_yticks(range(3), ['ECG', 'DuoBeat', 'Watch'])
                bars.spines['left'].set_visible(False)
            for x in panels:
                x.set_xlim(x0, x1)
                x.spines['bottom'].set_visible(False)
                x.tick_params(labelsize=7.2)
                x.tick_params(axis='x', which='both', length=0, labelbottom=False)
            last = panels[-1]
            ribbon.set_ylim(0, 1)
            ribbon.set_yticks([])
            ribbon.spines['left'].set_visible(False)
            last.xaxis.set_major_locator(plt.MultipleLocator(step))
            last.xaxis.set_minor_locator(plt.MultipleLocator(minor))
            last.tick_params(axis='x', which='major', length=2.6, labelbottom=True)
            last.tick_params(axis='x', which='minor', length=1.4, width=0.5)
            if n == len(tops) - 1:
                last.set_xlabel('time (min)', labelpad=1.5, fontsize=7.5)
            if n == 0:
                line = lambda y, name: f'{name}: {np.nanmean(np.abs(y - ref)):.2f} BPM error, {100 * np.isfinite(y).mean():.0f}% reported'
                ax.legend([Line2D([], [], color=INK, lw=1.2), Line2D([], [], color=BLUE, lw=0.9, marker='o', ms=4.8, mec='white', mew=0.35),
                           Line2D([], [], color=GREEN, lw=0.9, marker='^', ms=5.1, mec='white', mew=0.35)], ['ECG', line(us, 'DuoBeat'), line(dev, device)],
                          loc='lower right', bbox_to_anchor=(1.004, 1.0), ncol=3, fontsize=7.2, handlelength=1.8, handletextpad=0.45, columnspacing=1.2, borderaxespad=0.1)
    save(fig, 'session')


def activities():
    d = pd.read_csv(RESULTS / 'tables' / 'activities.csv')
    names = {'Stress/Cognitive': 'mental tasks', 'working': 'desk work'}
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.2), gridspec_kw=dict(left=0.125, right=0.955, top=0.88, bottom=0.17, wspace=0.55))
    for ax, k, title in zip(axs, ('dalia', 'galaxy'), ('PPG-DaLiA, Empatica E4', 'GalaxyPPG, Galaxy Watch 5')):
        q = d[(d.dataset == k) & ~d.activity.isin(['transient', 'Transition'])].sort_values('mae_reported', ascending=False).reset_index(drop=True)
        y = np.arange(len(q))
        ax.hlines(y, q.mae_reported, q.mae_every_window, color='#bcd8f8', lw=2.4)
        ax.plot(q.mae_every_window, y, 'o', ms=5, mfc='white', mec=BLUE, mew=1.1, label='every window')
        ax.plot(q.mae_reported, y, 'o', ms=5.6, mfc=BLUE, mec='white', mew=0.7, label='confidence at least 0.8')
        for i, v in enumerate(q.reported):
            ax.text(7.5, i, f'{100 * v:.0f}%', ha='right', va='center', fontsize=7.5)
        ax.text(7.5, -0.95, 'reported', ha='right', va='bottom', fontsize=7, color=MUTED)
        ax.set_yticks(y, [names.get(s, s.replace('treadmill_', 'treadmill, ').replace('_', ' ').lower()) for s in q.activity])
        ax.tick_params(axis='y', labelcolor=INK)
        ax.set(ylim=(len(q) - 0.4, -0.7), xlim=(0, 7), xlabel='mean absolute error (BPM)')
        ax.set_title(title, x=0)
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)
    axs[1].legend(loc='lower right', bbox_to_anchor=(0.92, 0.02), handletextpad=0.2, borderaxespad=0.1, fontsize=7.5)
    save(fig, 'activities')


def error_share():
    curves = error_against_share(pd.read_csv(RESULTS / 'windows' / 'folds.csv.gz'))
    s = pd.read_csv(RESULTS / 'tables' / 'main.csv').set_index('dataset')
    fig, ax = plt.subplots(figsize=(4.6, 2.9), layout='constrained')
    for d in MAIN:
        c, m, ls = STYLE[d]
        x, y = curves[d]
        ax.plot(100 * x, y, color=c, lw=1.6, ls=ls)
        ax.plot(100 * s.reported[d], s.mae_reported[d], m, ms=6, mfc=c, mec='white', mew=0.9, zorder=5)
    ax.legend([Line2D([], [], color=STYLE[d][0], ls=STYLE[d][2], lw=1.6, marker=STYLE[d][1], ms=5.5, mec='white') for d in MAIN], [NAMES[d] for d in MAIN], loc='upper left')
    ax.text(0.02, 0.6, 'marks: confidence at least 0.8', transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.set(xlim=(30, 101), ylim=(0, 4.3), xlabel='share of the windows with a reported value (%)', ylabel='mean absolute error (BPM)')
    ax.grid(axis='y')
    save(fig, 'error_share')


def calibration():
    c = calibration_table(pd.read_csv(RESULTS / 'windows' / 'folds.csv.gz'))
    c = c.groupby(['dataset', 'bin'], as_index=False)[['confidence', 'right', 'share']].mean()
    fig, ax = plt.subplots(figsize=(3.6, 3.4), layout='constrained')
    ax.plot([0, 1], [0, 1], color='#a3a3a3', lw=0.8, ls=(0, (3, 2)))
    for d in MAIN:
        col, m, ls = STYLE[d]
        q = c[(c.dataset == d) & (c.share > 0.0015)]
        ax.plot(q.confidence, q.right, color=col, marker=m, ms=4.5, mec='white', mew=0.6, lw=1.2, ls=ls, label=NAMES[d])
    ax.legend(loc='upper left', fontsize=7.5)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='confidence given by the network', ylabel='share really within 5 BPM of the ECG')
    ax.grid()
    save(fig, 'calibration')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', default='session,activities,error_share,calibration')
    for name in ap.parse_args().only.split(','):
        globals()[name]()

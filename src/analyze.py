"""
src/analyze.py
==============
Aggregates results/raw/*.json, results/bottleneck.json and results/train_*.json into
    results/summary.csv, results/summary.md
    results/figures/fig_ladder_throughput.png   (max mode capacity + speedup vs O0)
    results/figures/fig_realtime.png            (paced mode: deadline hit, drops, p95)
    results/figures/fig_bottleneck.png          (per-stage ms/frame)

Usage:  python -m src.analyze
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from .config import ALL_CFGS, RESULTS_DIR

FIG = os.path.join(RESULTS_DIR, 'figures')
ORDER = [c.name for c in ALL_CFGS]
STAGES = ('cpu_prep', 'h2d', 'gpu_preproc', 'forward', 'd2h_post')


def load() -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, 'raw', '*.json'))):
        r = json.load(open(p))
        rows.append({'config': r['config']['name'], 'mode': r['mode'],
                     'fps_target': r['fps_target'], 'budget_ms': r['budget_ms'], **r['mean']})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df['order'] = df['config'].map({n: i for i, n in enumerate(ORDER)})
    df = df.sort_values(['mode', 'order']).drop(columns='order')
    for mode in df['mode'].unique():
        sel = df['mode'] == mode
        base = df[sel & df['config'].str.startswith('O0')]
        if len(base):
            b = base.iloc[0]
            df.loc[sel, 'speedup'] = df.loc[sel, 'throughput_fps'] / b['throughput_fps']
            if 'accuracy_aligned' in df and pd.notna(b.get('accuracy_aligned')):
                df.loc[sel, 'acc_delta_pp'] = 100 * (df.loc[sel, 'accuracy_aligned'] - b['accuracy_aligned'])
    return df


def fig_throughput(df: pd.DataFrame) -> None:
    d = df[df['mode'] == 'max']
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(d['config'], d['throughput_fps'])
    for b, s in zip(bars, d.get('speedup', [None] * len(d))):
        if s is not None:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'x{s:.2f}', ha='center', va='bottom')
    ax.set_ylabel('sustained frames/s (4 lanes per frame)')
    ax.set_title('Capacity of the sorting station per optimisation step')
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_ladder_throughput.png'), dpi=150)
    plt.close(fig)


def fig_realtime(df: pd.DataFrame) -> None:
    d = df[df['mode'] == 'paced']
    if d.empty:
        return
    fps = d['fps_target'].iloc[0]
    budget = d['budget_ms'].iloc[0]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    ax[0].bar(d['config'], 100 * d['deadline_hit'])
    ax[0].set_ylabel('% frames decided within budget')
    ax[1].bar(d['config'], 100 * d['drop_rate'])
    ax[1].set_ylabel('% frames dropped')
    ax[2].bar(d['config'], d['lat_ms_p95'])
    ax[2].axhline(budget, color='r', ls='--', label=f'budget {budget:.0f} ms')
    ax[2].set_ylabel('p95 latency (ms)')
    ax[2].legend()
    for a in ax:
        a.tick_params(axis='x', rotation=25)
    fig.suptitle(f'Real-time behaviour at {fps:.0f} fps camera rate')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_realtime.png'), dpi=150)
    plt.close(fig)


def fig_bottleneck() -> pd.DataFrame | None:
    p = os.path.join(RESULTS_DIR, 'bottleneck.json')
    if not os.path.exists(p):
        return None
    b = pd.DataFrame(json.load(open(p))).T
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = None
    for s in STAGES:
        ax.bar(b.index, b[s], bottom=bottom, label=s)
        bottom = b[s] if bottom is None else bottom + b[s]
    ax.set_ylabel('ms per frame (serialised, synced)')
    ax.set_title('Where one frame spends its time')
    ax.legend()
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_bottleneck.png'), dpi=150)
    plt.close(fig)
    return b


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    df = load()
    md = ['# Results\n']
    if not df.empty:
        df.to_csv(os.path.join(RESULTS_DIR, 'summary.csv'), index=False)
        fig_throughput(df)
        fig_realtime(df)
        cols_max = ['config', 'throughput_fps', 'speedup', 'accuracy_aligned', 'acc_delta_pp',
                    'gpu_util_mean', 'cpu_util_mean', 'gpu_peak_mem_mb']
        cols_paced = ['config', 'fps_target', 'throughput_fps', 'drop_rate', 'deadline_hit',
                      'lat_ms_p50', 'lat_ms_p95', 'lat_ms_p99', 'gpu_util_mean']
        for mode, cols, title in (('max', cols_max, 'Capacity (max-throughput mode)'),
                                  ('paced', cols_paced, 'Real-time behaviour (paced mode)')):
            d = df[df['mode'] == mode]
            if not d.empty:
                c = [x for x in cols if x in d.columns]
                md += [f'\n## {title}\n', d[c].round(3).to_markdown(index=False)]
    b = fig_bottleneck()
    if b is not None:
        md += ['\n## Bottleneck analysis (ms per frame)\n', b.round(3).to_markdown()]
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, 'train_*.json'))):
        t = json.load(open(p))
        md += [f'\n## Classifier: {t["arch"]}\n', f'val acc {t["val_acc"]:.4f}, test acc {t["test_acc"]:.4f}\n',
               pd.Series(t['per_class_acc']).round(3).to_frame('test acc').to_markdown()]
    with open(os.path.join(RESULTS_DIR, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

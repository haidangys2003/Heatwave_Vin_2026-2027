# -*- coding: utf-8 -*-
"""Boxplot so sanh 3 phuong an gp_scale: learnable | = 0 | = 0.15
Dat cung thu muc voi 3 file Metrics_SpringSummer_Combined*.xlsx."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

BASE = os.path.dirname(os.path.abspath(__file__))


def find(rel):
    """Tim file o thu muc script, roi thu muc cha. Khong thay thi dung ngay."""
    cands = [os.path.abspath(os.path.join(BASE, d, rel)) for d in ('.', '..')]
    for p in cands:
        if os.path.isfile(p):
            return p
    sys.exit("[LOI] Khong tim thay file, da thu:\n  " + "\n  ".join(cands))


VARIANTS = {  # nhan: (file, mau) - thu tu nay la thu tu box
    'gp_scale learnable': ('Metrics_SpringSummer_Combined.xlsx', '#2D9CFF'),
    'gp_scale = 0':       ('Metrics_SpringSummer_Combined_GPzero.xlsx', '#FFC233'),
    'gp_scale = 0.15':    ('Metrics_SpringSummer_Combined_GPfix015.xlsx', '#3CB371'),
}
BASELINES = {  # hang tren -> hang duoi
    'Climatology baseline': 'climatology_baseline/Metrics_SpringSummer_Combined.xlsx',
    'EC baseline':          'Baseline_EC/Metrics_SpringSummer_Combined.xlsx',
}
OUTPUT_DIR = os.path.join(BASE, 'comparison_figures_gp_scale')
SHEETS = {'train': 'Train_Val_2005_2022', 'test': 'Test_2023_2024'}
METRICS = ['recall', 'precision', 'f1', 'day_fbi', 'fbi_score_gamma', 'combined_score']
LEADS = ['1-10 days', '11-20 days', '21-30 days']


def read_sheet(path, sheet):
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    if raw.shape[1] != 19 or str(raw.iloc[3, 0]).strip() != 'Ten Tram':
        sys.exit(f"[LOI] {path} / {sheet}: sai dinh dang (can 19 cot, 'Ten Tram' o A4)")
    body = raw.iloc[5:]
    body = body[body[0].notna()]
    names = body[0].astype(str).str.strip()
    body = body[~names.str.lower().str.startswith('trung b')]
    df = body.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    df.columns = [f'{m}_{l}' for l in (1, 2, 3) for m in METRICS]
    df.index = body[0].astype(str).str.strip()
    if not df.index.is_unique:
        sys.exit(f"[LOI] {path} / {sheet}: ten tram bi trung")
    return df


def load(path):
    return {k: read_sheet(path, s) for k, s in SHEETS.items()}


def values(data, column):
    return data[column].dropna().to_numpy(float)


def skill(data, base, column):
    m = pd.concat([data[column], base[column]], axis=1, keys=['m', 'b']).dropna()
    m = m[(1 - m.b).abs() > 1e-12]
    return ((m.m - m.b) / (1 - m.b)).to_numpy(float)


def draw(ax, groups, ylim, ref):
    names = list(VARIANTS)
    pos = np.arange(len(names))
    bp = ax.boxplot(groups, positions=pos, widths=0.65, patch_artist=True,
                    medianprops=dict(color='#333333', linewidth=2),
                    boxprops=dict(linewidth=1.5), whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5),
                    flierprops=dict(marker='o', markersize=3))
    for i, (box, g) in enumerate(zip(bp['boxes'], groups)):
        color = VARIANTS[names[i]][1]
        box.set_facecolor(color)
        if len(g):
            ax.scatter(i, g.mean(), s=42, facecolor='white', edgecolor=color, lw=1.8, zorder=10)
    ax.set_xticks(pos, ['learnable', '0', '0.15'])
    ax.set_xlabel('gp_scale', fontsize=12)
    ax.tick_params(labelsize=12)
    ax.grid(axis='x', visible=False)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    if ref is not None:
        ax.axhline(ref, color='red', linewidth=1.3, alpha=0.8, zorder=0)
    if ylim:
        ax.set_ylim(*ylim)
        out = sum(int(((g < ylim[0]) | (g > ylim[1])).sum()) for g in groups)
        if out:
            print(f"   [CANH BAO] {out} tram nam ngoai truc y {ylim} (khong hien thi)")
    sns.despine(ax=ax)


def finish(fig, title, filename, y):
    fig.suptitle(title, fontsize=16, fontweight='bold', y=y)
    fig.legend(handles=[mpatches.Patch(facecolor=c, edgecolor='black', label=n)
                        for n, (_, c) in VARIANTS.items()],
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, y - 0.04), frameon=False, fontsize=12)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[DA LUU] {path}")


def main():
    paths = {n: find(f) for n, (f, _) in VARIANTS.items()}
    base_paths = {n: find(f) for n, f in BASELINES.items()}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = {n: load(p) for n, p in paths.items()}
    bases = {n: load(p) for n, p in base_paths.items()}
    sns.set_theme(style='whitegrid', context='paper', font_scale=1.15)

    plain = [('01_Range_F1', 'f1', 'Range F1', (0, 1), None),
             ('03_Range_Recall', 'recall', 'Range Recall', (0, 1), None),
             ('04_Range_Precision', 'precision', 'Range Precision', (0, 1), None),
             ('05_Day_FBI', 'day_fbi', 'Day FBI', (0.2, 5), 1.0),
             ('07_Combined_Score', 'combined_score', 'Combined Score (F1 & FBI)', (0, 1), None)]
    for stem, metric, label, ylim, ref in plain:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), sharey=True)
        for r, ds in enumerate(SHEETS):
            for c in range(3):
                ax = axes[r, c]
                draw(ax, [values(data[n][ds], f'{metric}_{c + 1}') for n in VARIANTS], ylim, ref)
                ax.set_title(f'Lead time {LEADS[c]}', fontsize=13, fontweight='bold')
                ax.set_ylabel(f'{ds.upper()}\n{label}' if c == 0 else '', fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.91])
        finish(fig, f'Comparison of {label}', f'{stem}.png', 0.99)

    for stem, metric, label in [('02_SS_F1_Test', 'f1', 'F1_SS'),
                                ('06_SS_FBI_Score_Test', 'fbi_score_gamma', 'FBI_SS'),
                                ('08_SS_Combined_Score_Test', 'combined_score', 'Combined_SS')]:
        fig = plt.figure(figsize=(14, 9.5), layout='constrained')
        for sub, (bname, base) in zip(fig.subfigures(len(bases), 1, hspace=0.06), bases.items()):
            axes = sub.subplots(1, 3, sharey=True)
            for c, ax in enumerate(axes):
                col = f'{metric}_{c + 1}'
                draw(ax, [skill(data[n]['test'], base['test'], col) for n in VARIANTS], (-1, 1), 0)
                ax.set_title(f'Lead time {LEADS[c]}', fontsize=13, fontweight='bold')
                ax.set_ylabel(label if c == 0 else '', fontsize=13)
            sub.suptitle(f'(baseline: {bname})', fontsize=14, fontweight='bold')
        finish(fig, f'{label} - Test Set', f'{stem}.png', 1.09)


if __name__ == '__main__':
    main()

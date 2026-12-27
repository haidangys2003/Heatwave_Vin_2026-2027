# -*- coding: utf-8 -*-
"""t-test ghep cap mot phia theo tram (tap test): A = gp_scale learnable
H0: mu_d = 0 ; H1: mu_d > 0 ; d = A - B. Xuat bang PNG, LaTeX, Excel."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from plot_gp_scale_boxplots import BASE, VARIANTS, SHEETS, find, read_sheet

METRIC, METRIC_NAME = 'f1', 'Range F1'     # hoac 'combined_score', 'recall', 'precision'
ALPHA = 0.05
OUT = os.path.join(BASE, f'ttest_gp_scale_{METRIC}')
COMPARISONS = [('learnable vs. gp_scale = 0', 'gp_scale = 0'),
               ('learnable vs. gp_scale = 0.15', 'gp_scale = 0.15')]
LEADS = ['1–10', '11–20', '21–30']


def main():
    data = {n: read_sheet(find(f), SHEETS['test']) for n, (f, _) in VARIANTS.items()}
    rows = []
    for label, other in COMPARISONS:
        for l in (1, 2, 3):
            col = f'{METRIC}_{l}'
            m = pd.concat([data['gp_scale learnable'][col], data[other][col]],
                          axis=1, keys=['a', 'b']).dropna()
            d = m.a - m.b
            n, sd = len(d), d.std(ddof=1)
            t = d.mean() / (sd / np.sqrt(n)) if n >= 3 and sd > 0 else np.nan
            crit = stats.t.ppf(1 - ALPHA, n - 1)
            rows.append({'Comparison (A vs. B)': label, 'Lead time (days)': LEADS[l - 1], 'n': n,
                         'Mean A': m.a.mean(), 'Mean B': m.b.mean(), 'Mean diff. (A-B)': d.mean(),
                         's_d': sd, 't': t, 't_crit': crit,
                         'p (one-sided)': stats.t.sf(t, n - 1),
                         'p (two-sided)': 2 * stats.t.sf(abs(t), n - 1),
                         'Reject H0': bool(t > crit)})
    res = pd.DataFrame(rows)
    res.to_excel(OUT + '.xlsx', index=False)

    def cells(r):
        if np.isnan(r['t']):
            return f"{r['Mean diff. (A-B)']:+.3f}", '—'
        star = '*' if r['Reject H0'] else ''
        return f"{r['Mean diff. (A-B)']:+.3f}{star}", f"{r['t']:.2f}{star}"

    # ---------- PNG ----------
    heads = ['Comparison (A vs. B)', 'Lead time (days)', 'n', 'Mean diff. (A−B)', 't', 't0.05(df)']
    x = [0.01, 0.40, 0.55, 0.72, 0.84, 0.98]
    align = ['left', 'left', 'right', 'right', 'right', 'right']
    with plt.rc_context({'font.family': 'serif', 'font.size': 11}):
        fig = plt.figure(figsize=(9.5, 3.6))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis('off')
        ax.text(0.01, 0.99, f"Paired one-sided t-tests on station-level {METRIC_NAME} (testing set, 2023–2024).\n"
                "H0: μd = 0; H1: μd > 0, d = A − B per station; A = gp_scale learnable.\n"
                f"α = {ALPHA}; H0 is rejected when t > t0.05(df), df = n − 1 (bold, *).", va='top', fontsize=10)
        line = lambda y, lw: ax.plot([0.01, 0.99], [y, y], color='black', lw=lw)
        line(0.76, 1.4)
        for xi, h, a in zip(x, heads, align):
            ax.text(xi, 0.70, h, ha=a, va='center')
        line(0.64, 0.8)
        y = 0.56
        for i, r in res.iterrows():
            diff, t = cells(r)
            bold = 'bold' if r['Reject H0'] else 'normal'
            vals = [r['Comparison (A vs. B)'] if i % 3 == 0 else '', r['Lead time (days)'],
                    r['n'], diff, t, f"{r['t_crit']:.3f}"]
            for k, (xi, v, a) in enumerate(zip(x, vals, align)):
                ax.text(xi, y, str(v), ha=a, va='center', fontweight=bold if k in (3, 4) else 'normal')
            y -= 0.075
            if i == 2:
                line(y + 0.037, 0.6)
                y -= 0.02
        line(y + 0.035, 1.4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        fig.savefig(OUT + '.png', dpi=300)
        plt.close(fig)

    # ---------- LaTeX (can goi booktabs) ----------
    tex = [r'\begin{table}[ht]\centering',
           rf'\caption{{Paired one-sided $t$-tests on station-level {METRIC_NAME} (testing set, 2023--2024). '
           r'$H_0$: $\mu_d=0$; $H_1$: $\mu_d>0$, $d=A-B$; $A$ = learnable gp\_scale. '
           rf'Bold with * : $H_0$ rejected at $\alpha={ALPHA}$.}}',
           r'\begin{tabular}{llrrrr}\toprule',
           r'Comparison (A vs. B) & Lead time (days) & $n$ & Mean diff. (A$-$B) & $t$ & $t_{0.05}$(df) \\ \midrule']
    for i, r in res.iterrows():
        diff, t = cells(r)
        if r['Reject H0']:
            diff, t = rf'\textbf{{{diff}}}', rf'\textbf{{{t}}}'
        name = r['Comparison (A vs. B)'].replace('_', r'\_') if i % 3 == 0 else ''
        tex.append(f"{name} & {r['Lead time (days)'].replace('–', '--')} & {r['n']} & {diff} & "
                   f"{t.replace('—', '---')} & {r['t_crit']:.3f} " + r'\\')
        if i == 2:
            tex.append(r'\midrule')
    tex += [r'\bottomrule\end{tabular}', r'\end{table}']
    with open(OUT + '.tex', 'w', encoding='utf-8') as f:
        f.write('\n'.join(tex))

    print(res.round(4).to_string(index=False))
    print(f"[DA LUU] {OUT}.png | .tex | .xlsx")


if __name__ == '__main__':
    main()

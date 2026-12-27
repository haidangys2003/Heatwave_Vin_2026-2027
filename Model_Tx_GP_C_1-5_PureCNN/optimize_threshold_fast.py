# -*- coding: utf-8 -*-
"""Code 1: toi uu nguong LOYO + Metrics_Train_Test cho tung thi nghiem."""
import os, time
import numpy as np
import pandas as pd
from hw_common import *

THRESHOLDS = np.arange(2.0, 4.1, 0.1)


def th_path(tag):
    return os.path.join(BASE, f'Best_Threshold_{tag}.xlsx')


def ev_path(tag):
    return os.path.join(BASE, f'Metrics_Train_Test_{tag}.xlsx')


def nz(x, nd):
    return "No Events" if np.isnan(x) else ("Inf" if np.isinf(x) else round(float(x), nd))


def optimize(d):
    tr = np.isin(d['year'], TRAIN_YEARS)
    ym = to_mask(d['Y'])                                        # (ngay, tram)
    pm = np.stack([to_mask(d['P'] >= th) for th in THRESHOLDS]) # (nguong, ngay, tram)
    rows = []
    for s, st in enumerate(d['stations']):
        for se, season in enumerate(['Spring', 'Summer']):
            idx = np.where(tr & (d['season'] == se))[0]
            years, yi = np.unique(d['year'][idx], return_inverse=True)
            if len(years) < 2:
                die([f"Tram {st} mua {season}: can >= 2 nam train"])
            nt = len(THRESHOLDS)
            st_all = stats_for(pm[:, idx, s].ravel(), np.tile(ym[idx, s], nt))
            st_all = st_all.reshape(nt, len(idx), 3, 6)
            by_year = np.stack([st_all[:, yi == k].sum(1) for k in range(len(years))])
            loyo = by_year.sum(0) - by_year                     # (fold, nguong, lead, 6)
            for l in range(3):
                best = []
                for fold in loyo:
                    scores = []
                    for t in range(nt):
                        _, _, f1, fbi = finalize(fold[t, l])
                        sc = combined(0.5 if np.isnan(f1) else f1, fbi)
                        scores.append(0.0 if np.isnan(sc) else sc)
                    best.append(THRESHOLDS[int(np.argmax(scores))])
                rows.append({'Tram': st, 'Mua': season, 'Lead_Time': f'Lead_{l + 1}',
                             'Optimal_Threshold': round(float(np.mean(best)), 3)})
        log(f"   tram {s + 1}/{len(d['stations'])}: {st}")
    return pd.DataFrame(rows)


def evaluate(d, th, years):
    ym = to_mask(d['Y'])
    rows = []
    for s, st in enumerate(d['stations']):
        for se, season in enumerate(['Spring', 'Summer']):
            idx = np.where(np.isin(d['year'], years) & (d['season'] == se))[0]
            if not len(idx):
                continue
            for l in range(3):
                t = th[(st, season, f'Lead_{l + 1}')]
                pm = to_mask(d['P'][idx, s] >= np.float32(t))
                total = stats_for(pm, ym[idx, s])[:, l].sum(0)
                rec, prec, f1, fbi = finalize(total)
                q = fbi_score(fbi)
                rows.append({
                    'Tram': st, 'Mua': season, 'Lead_Time': f'Lead_{l + 1}', 'Threshold': t,
                    'Range_Recall': nz(rec, 4), 'Range_Precision': nz(prec, 4),
                    'Range_F1': nz(f1, 4), 'Day_FBI': nz(fbi, 3), 'FBI_Score': nz(q, 4),
                    f'FBI_Score_gamma{GAMMA_FBI}': nz(q ** GAMMA_FBI, 4),
                    'Combined_Score': nz(combined(f1, fbi), 4),
                    'So_Ngay_That': int(total[4]), 'So_Ngay_Du_Bao': int(total[5]),
                    'Tong_Dot_Thuc_Te': int(total[1]), 'Tong_Dot_Du_Bao': int(total[3])})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    folders = preflight([p for t in TAGS for p in (th_path(t), ev_path(t))])
    data = {t: load_data(t, folders[t]) for t in TAGS}      # nap het truoc, loi thi lo ngay
    for tag, d in data.items():
        log(f"\n=== {tag}: toi uu nguong ===")
        df_th = optimize(d)
        safe_save(th_path(tag), lambda p: df_th.to_excel(p, index=False))
        th = {(r.Tram, r.Mua, r.Lead_Time): r.Optimal_Threshold for r in df_th.itertuples()}

        def write(p):
            with pd.ExcelWriter(p, engine='openpyxl') as w:
                evaluate(d, th, TRAIN_YEARS).to_excel(w, sheet_name='Train', index=False)
                evaluate(d, th, TEST_YEARS).to_excel(w, sheet_name='Test', index=False)
        safe_save(ev_path(tag), write)
    log(f"\nHOAN TAT trong {time.time() - t0:.0f} s")


if __name__ == '__main__':
    main()

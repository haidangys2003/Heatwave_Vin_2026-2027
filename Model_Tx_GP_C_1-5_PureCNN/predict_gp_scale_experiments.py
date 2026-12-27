# -*- coding: utf-8 -*-
"""
Thi nghiem can thiep gp_scale luc SUY LUAN (khong train lai):
  Exp1_Learned : g(l) = gp_scale da hoc (baseline)
  Exp2_GPzero  : g(l) = 0     (bo GP tai buoc fusion)
  Exp3_GPfix015: g(l) = 0.15  (bo su phu thuoc theo lead time)

Dat file nay CUNG THU MUC voi script du bao goc. Phan cau hinh, custom layer,
build model, nap du lieu va load weights duoc lay nguyen tu script goc.
"""
import os

BASE_SCRIPT = './predict.py'   # sua neu ten file khac
MARKER = '# 14. PREDICT'

with open(BASE_SCRIPT, encoding='utf-8') as f:
    src = f.read()
if MARKER not in src:
    raise RuntimeError(f"Khong tim thay '{MARKER}' trong {BASE_SCRIPT}")
exec(compile(src.split(MARKER)[0], BASE_SCRIPT, 'exec'), globals())

EXPORT_BASELINE = False          # True: ghi lai ca ket qua Exp1
TEST_YEARS = (2023, 2024)        # bang tom tat chi tinh tren tap test

EXPERIMENTS = {                  # ten: (gia tri g, hau to thu muc)
    #'Exp1_Learned':  (None, 'Original'),
    'Exp2_GPzero':   (0.0,  'GPzero'),
    'Exp3_GPfix015': (0.15, 'GPfix015'),
}

fusion_layers = [l for l in model_c.layers
                 if isinstance(l, ResidualInjectionWithLearnableScale)]
if len(fusion_layers) != 1:
    raise RuntimeError(f"Can dung 1 lop fusion, tim thay {len(fusion_layers)}")
gp_var = fusion_layers[0].gp_scale
learned = gp_var.numpy().copy()                      # (T_OUT, 1)
print("gp_scale da hoc:", np.round(learned.ravel(), 4))
print(f"Trung binh = {learned.mean():.4f}")

test_mask = np.isin(base_dates_pred.year, TEST_YEARS)
if not test_mask.any():
    print("[WARNING] Khong co mau test, bang tom tat tinh tren tat ca mau.")
    test_mask[:] = True

weights = np.arange(1, N_CLASSES + 1, dtype='float32')
results, summary = {}, []


def export_all(values, folder):
    os.makedirs(folder, exist_ok=True)
    for i, base_date in enumerate(base_dates_pred):
        fc_dates = pd.date_range(base_date + pd.Timedelta(days=1),
                                 periods=T_OUT, freq='D')
        path = os.path.join(folder, f"Pred_Station_{base_date:%Y-%m-%d}.xlsx")
        df = pd.DataFrame(values[i].T,
                          columns=[d.strftime('%Y-%m-%d') for d in fc_dates])
        df.insert(0, 'Tram', station_names)
        df.to_excel(path, index=False, sheet_name='Sheet1')


try:
    for name, (g, tag) in EXPERIMENTS.items():
        gp_var.assign(learned if g is None else np.full_like(learned, g))
        print(f"\n=== {name}: g[0]={gp_var.numpy()[0, 0]:.4f}, "
              f"g[-1]={gp_var.numpy()[-1, 0]:.4f}", flush=True)

        proba = model_c.predict([X_tx_pred, X_gp_pred, X_lag_pred],
                                batch_size=PREDICT_BATCH_SIZE, verbose=1)
        expected = (len(sel_idx), T_OUT, N_STATION, N_CLASSES)
        if proba.shape != expected:
            raise RuntimeError(f"Shape {proba.shape}, expected {expected}")

        ev = np.sum(proba * weights, axis=-1)
        hard = (np.argmax(proba, axis=-1) + 1).astype('int32')
        results[name] = (ev, hard)

        if name != 'Exp1_Learned' or EXPORT_BASELINE:
            export_all(ev, os.path.join(OUTPUT_ROOT, f'Model_Tx_GP_AFNO_{tag}_Y'))
            export_all(hard, os.path.join(OUTPUT_ROOT, f'Model_Tx_GP_AFNO_{tag}_HardClass_Y'))
finally:
    gp_var.assign(learned)                           # luon tra lai trong so goc

# Muc do thay doi so voi baseline, theo tung lead time
ev0, hard0 = results['Exp1_Learned']
for name in ('Exp2_GPzero', 'Exp3_GPfix015'):
    ev, hard = results[name]
    diff = ev[test_mask] - ev0[test_mask]
    changed = hard[test_mask] != hard0[test_mask]
    for l in range(T_OUT):
        summary.append({
            'Experiment': name,
            'Lead': l + 1,
            'g_learned': float(learned[l, 0]),
            'Mean_dEV': float(diff[:, l].mean()),
            'MeanAbs_dEV': float(np.abs(diff[:, l]).mean()),
            'Pct_class_changed': float(100 * changed[:, l].mean()),
        })

out = os.path.join(OUTPUT_ROOT, 'gp_scale_experiments_summary.xlsx')
pd.DataFrame(summary).to_excel(out, index=False)
print(f"\nHOAN TAT. Bang tom tat: {out}")

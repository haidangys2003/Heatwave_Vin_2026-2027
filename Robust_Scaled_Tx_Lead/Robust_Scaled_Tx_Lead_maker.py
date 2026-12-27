import xarray as xr
import numpy as np
import pandas as pd
import os
import gc

# --- 1. CAU HINH ---
var_in_file = 'mx2t6'
var_name = 'Tx'
INPUT_DIR = rf'../EC_data/'
OUTPUT_DIR = f'/imhen-data/share-imhen/phonglv/DangDepTrai/Heatwave_Vin_2026July/Robust_Scaled_{var_name}_Lead/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

new_lat = np.arange(23.5, 19.25, -0.25)
new_lon = np.arange(102, 108.75, 0.25)

with open('../Code/hdate.txt', 'r') as f:
    dates = [line.strip() for line in f if line.strip()]

# Mapping pentad (0..30 -> 0..6), giu nguyen cach gom nhom nhu ban goc
idx_31 = np.arange(31)
p_labels = np.where(idx_31 == 0, 0, (idx_31 - 1) // 5 + 1)
all_pentads = np.arange(7)


# --- 2. HAM LOAD DU LIEU ---
def load_train_data():
    all_files = []
    print(f"--- Dang chuan bi du lieu huan luyen cho {var_name} ---")
    for year in range(2005, 2023):
        for d in dates:
            f_path = os.path.join(INPUT_DIR, f"Tx_cf_daily_{year}-{d}.nc")
            if os.path.exists(f_path):
                ds = xr.open_dataset(f_path).isel(time=slice(0, 31)).sel(
                    latitude=slice(23.5, 19.5), longitude=slice(102, 108.5)
                )
                data_val = ds[var_in_file].values  # Shape: (31, lat, lon)
                all_files.append({'data': data_val})
    return all_files


# --- 3. TINH ROBUST STATS (MEDIAN & IQR) TOAN CUC THEO LEAD-TIME (PENTAD) ---
# KHONG con phan biet theo diem luoi (lat/lon) hay ngay-trong-nam (doy) nua.
# Gop toan bo gia tri (moi nam, moi diem luoi, moi ngay trong cung 1 pentad)
# thanh 1 phan phoi duy nhat de tinh median/IQR cho pentad do.
print("\n--- Buoc 1: Tinh Median & IQR toan cuc theo lead-time (pentad) ---")
train_list = load_train_data()

median_arr = np.zeros(len(all_pentads), dtype=np.float64)
iqr_arr = np.zeros(len(all_pentads), dtype=np.float64)

if train_list:
    for p in all_pentads:
        p_indices = np.where(p_labels == p)[0]
        # Gop tat ca gia tri thuoc pentad p, tren moi file/nam va moi diem luoi
        vals = np.concatenate([x['data'][p_indices, :, :].ravel() for x in train_list])
        vals = vals[~np.isnan(vals)]

        med = np.median(vals)
        q25, q75 = np.percentile(vals, [25, 75])
        iqr = q75 - q25
        if iqr <= 1e-6:
            iqr = 1.0

        median_arr[p] = med
        iqr_arr[p] = iqr
        print(f"   Pentad {p} (lead days {p_indices.tolist()}): "
              f"median={med:.3f}, IQR={iqr:.3f}", flush=True)

    # --- Luu Median & IQR vao 1 file xlsx duy nhat ---
    # Them cot 'lead_days' de biet moi pentad ung voi nhung ngay lead nao trong chuoi 31 ngay.
    df_out = pd.DataFrame({
        'pentad': all_pentads,
        'lead_days': [",".join(map(str, np.where(p_labels == p)[0].tolist())) for p in all_pentads],
        'median': median_arr,
        'iqr': iqr_arr,
    })
    xlsx_path = os.path.join(OUTPUT_DIR, f"{var_name}_robust_stats_lead.xlsx")
    df_out.to_excel(xlsx_path, index=False)
    print(f"--- Da luu Median/IQR (theo lead-time) vao: {xlsx_path} ---")


# --- 4. AP DUNG ROBUST SCALING CHO TOAN BO DU LIEU ---
print("\n--- Buoc 2: Tao file Robust-Scaled ---")
xlsx_path = os.path.join(OUTPUT_DIR, f"{var_name}_robust_stats_lead.xlsx")
df_stats = pd.read_excel(xlsx_path)
median_by_pentad = df_stats.sort_values('pentad')['median'].values
iqr_by_pentad = df_stats.sort_values('pentad')['iqr'].values

# Anh xa tu 7 gia tri theo pentad ve day du 31 ngay lead-time
median_31 = median_by_pentad[p_labels]   # shape (31,)
iqr_31 = iqr_by_pentad[p_labels]         # shape (31,)

for year in range(2005, 2025):
    for d in dates:
        f_path = os.path.join(INPUT_DIR, f"Tx_cf_daily_{year}-{d}.nc")
        if not os.path.exists(f_path):
            continue

        with xr.open_dataset(f_path) as ds_fc:
            orig_time = ds_fc.time.isel(time=slice(0, 31)).copy()
            ds_fc_p = ds_fc.isel(time=slice(0, 31)).sel(
                latitude=slice(23.5, 19.5), longitude=slice(102, 108.5)
            )

            # Broadcast (31,) -> (31,1,1) de tru/chia cho (31, lat, lon)
            mu = median_31[:, np.newaxis, np.newaxis]
            sigma = iqr_31[:, np.newaxis, np.newaxis]

            robust_val = (ds_fc_p[var_in_file].values - mu) / sigma

            ds_robust = xr.DataArray(
                robust_val, coords=[orig_time, new_lat, new_lon],
                dims=['time', 'latitude', 'longitude']
            )
            ds_robust.to_dataset(name=var_name).to_netcdf(
                os.path.join(OUTPUT_DIR, f"Robust_Scaled_{var_name}_{year}-{d}.nc")
            )
    print(f"Hoan thanh nam {year}")

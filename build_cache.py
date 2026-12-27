import os
import re
import numpy as np
import pandas as pd
import netCDF4 as nc

# ==========================================
# CAU HINH THU MUC VA DUONG DAN
# ==========================================
SERVER_TX    = './Robust_Scaled_Tx_Lead'
SERVER_GP850 = './Robust_Anomaly_GP850/'
SERVER_GP500 = './Robust_Anomaly_GP500/'
SERVER_XLAG  = './Robust_Scaled_Tx_Lag'
SERVER_Y     = './y_regression'
LONLAT_FILE  = './Lon-Lat.xlsx'

CACHE_SAVE_PATH = './heatwave_dataset_cache_regression.npz'

# Hang so Robust Scaler cua Y (chung cho moi tram) - phai khop voi script tao y_*.xlsx
MEDIAN_VAL = #can't leak
IQR_VAL    = #can't leak

# Neu phat hien mau Y la nhiet do tho (C):
#   False -> dung chuong trinh va bao loi (khuyen nghi, de sua tan goc file y)
#   True  -> tu dong scale mau do bang (Y - MEDIAN_VAL) / IQR_VAL
AUTO_SCALE_RAW_Y = False

# Nguong nhan biet mau raw: Y da scale thi |median| nho, Y raw (C) thi median  30
RAW_MEDIAN_THRESHOLD = 5.0
# Gioi han hop ly cua Y sau khi scale (assert cuoi cung)
Y_SCALED_ABS_MAX = 15.0


# ==========================================
# 1. NAP THONG TIN TRAM TU Lon-Lat.xlsx
# ==========================================
print("=" * 70)
print("NAP THONG TIN TRAM TU Lon-Lat.xlsx")
print("=" * 70)

df_lonlat = pd.read_excel(LONLAT_FILE)
df_lonlat.columns = [c.strip() for c in df_lonlat.columns]

station_names = df_lonlat['Stations'].astype(str).str.strip().values
station_lat = df_lonlat['Lat'].values.astype('float32')
station_lon = df_lonlat['Lon'].values.astype('float32')

print(f"-> So tram: {len(station_names)}")
print(f"   Shape Lat : {station_lat.shape}")
print(f"   Shape Lon : {station_lon.shape}")


# ==========================================
# 2. HAM QUET CAC FILE THEO NGAY
# ==========================================
DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')


def extract_date_str(filename):
    match = DATE_RE.search(filename)
    return match.group(0) if match else None


def build_date_dict(folder_path, extension, name=''):
    """
    Quet thu muc, moi ngay chi giu 1 file.
    - Bo qua file tam cua Excel (bat dau bang '$') va file an (bat dau bang '.')
    - Neu 1 ngay co nhieu file: uu tien file co ten 'sach' (<prefix>_YYYY-MM-DD.ext,
      khong co hau to them), neu van nhieu thi lay file moi nhat theo mtime.
      Tat ca truong hop trung deu duoc in canh bao.
    """
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Khong tim thay thu muc: {folder_path}")

    groups = {}
    for f in os.listdir(folder_path):
        if not f.endswith(extension):
            continue
        if f.startswith('$') or f.startswith('.'):
            continue
        d_str = extract_date_str(f)
        if d_str is not None:
            groups.setdefault(d_str, []).append(f)

    date_dict = {}
    n_dup = 0
    for d_str, files in groups.items():
        if len(files) == 1:
            date_dict[d_str] = os.path.join(folder_path, files[0])
            continue

        n_dup += 1
        clean = [f for f in files if re.fullmatch(r'[A-Za-z_]*' + re.escape(d_str) + re.escape(extension), f)]
        candidates = clean if clean else files
        chosen = max(candidates, key=lambda f: os.path.getmtime(os.path.join(folder_path, f)))
        date_dict[d_str] = os.path.join(folder_path, chosen)
        if n_dup <= 5:
            print(f"  [TRUNG NGAY][{name}] {d_str}: {sorted(files)} -> chon {chosen}")

    if n_dup:
        print(f"  [CANH BAO][{name}] {n_dup} ngay co nhieu hon 1 file trong {folder_path}. "
              f"Nen don thu muc de tranh lan file cu/file raw.")
    return date_dict


dict_tx    = build_date_dict(SERVER_TX, '.nc', 'Tx')
dict_gp850 = build_date_dict(SERVER_GP850, '.nc', 'GP850')
dict_gp500 = build_date_dict(SERVER_GP500, '.nc', 'GP500')
dict_xlag  = build_date_dict(SERVER_XLAG, '.xlsx', 'X_lag')
dict_y     = build_date_dict(SERVER_Y, '.xlsx', 'Y')

print()
print("=" * 70)
print("SO LUONG FILE QUET DUOC")
print("=" * 70)
print(f"Tx (NetCDF)    : {len(dict_tx)}")
print(f"GP850 (NetCDF) : {len(dict_gp850)}")
print(f"GP500 (NetCDF) : {len(dict_gp500)}")
print(f"X_lag (Excel)  : {len(dict_xlag)}")
print(f"Y (Excel)      : {len(dict_y)}")
print(f"Thu muc Y (tuyet doi): {os.path.abspath(SERVER_Y)}")

common_dates = sorted(
    set(dict_tx.keys())
    & set(dict_gp850.keys())
    & set(dict_gp500.keys())
    & set(dict_xlag.keys())
    & set(dict_y.keys())
)

print()
print("=" * 70)
print("NGAY CHUNG DU TAP HOP")
print("=" * 70)
print(f"So ngay co du Tx + GP850 + GP500 + X_lag(Excel) + Y(Excel): {len(common_dates)}")

if len(common_dates) == 0:
    raise ValueError("Khong co ngay nao trung hop du 5 thanh phan!")


# ==========================================
# 3. HAM DOC DU LIEU NC THO (BYPASS XARRAY ENCODING ERROR)
# ==========================================
def read_nc_raw(filepath):
    with nc.Dataset(filepath, 'r') as ds:
        var_keys = [k for k in ds.variables.keys()
                    if k not in ['time', 'lat', 'lon', 'latitude', 'longitude', 'step', 'station']]
        if not var_keys:
            var_keys = list(ds.variables.keys())
        var_name = var_keys[0]
        data = ds.variables[var_name][:]
        return np.asarray(data)


def read_station_table(path):
    """Doc Excel (tram x 30 ngay) -> (30, 85). Chuan hoa ten tram de reindex khong bi lech."""
    df = pd.read_excel(path, engine='openpyxl')
    df.set_index(df.columns[0], inplace=True)
    df.index = df.index.astype(str).str.strip()
    df = df.reindex(station_names)
    vals = df.iloc[:, :30].values.astype('float32')   # (85, 30)
    return vals.T                                      # (30, 85)


# ==========================================
# 4. TRICH XUAT TENSOR X_tx, X_gp, X_lag VA Y
# ==========================================
X_tx_list, X_gp_list, X_lag_list, Y_list, valid_dates = [], [], [], [], []
y_source_files = []
n_raw_fixed = 0

print()
print("=" * 70)
print("BAT DAU DOC DU LIEU TONG HOP...")
print("=" * 70)

for idx, d_str in enumerate(common_dates, 1):
    try:
        # ---- 1. TX ----
        tx = read_nc_raw(dict_tx[d_str]).astype('float32')
        if tx.ndim == 3:
            tx = tx[..., np.newaxis]
        if tx.shape != (31, 17, 27, 1):
            raise ValueError(f"Tx shape sai: {tx.shape}, expected (31,17,27,1)")

        # ---- 2. X_LAG ----
        x_lag = read_station_table(dict_xlag[d_str])
        if x_lag.shape != (30, 85):
            raise ValueError(f"X_lag shape sai: {x_lag.shape}, expected (30, 85)")

        # ---- 3. Y ----
        label = read_station_table(dict_y[d_str])
        if label.shape != (30, 85):
            raise ValueError(f"Label shape sai: {label.shape}, expected (30, 85)")

        # Kiem tra Y da scale chua (bo NaN khi tinh median)
        y_med = np.nanmedian(label)
        if abs(y_med) > RAW_MEDIAN_THRESHOLD:
            msg = (f"Y ngay {d_str} co ve la nhiet do tho (median={y_med:.2f}) "
                   f"tu file {dict_y[d_str]}")
            if AUTO_SCALE_RAW_Y:
                label = (label - MEDIAN_VAL) / IQR_VAL
                n_raw_fixed += 1
                if n_raw_fixed <= 5:
                    print(f"  [AUTO-SCALE] {msg}")
            else:
                raise ValueError(msg)

        # ---- 4. GP850 & GP500 ----
        gp850 = read_nc_raw(dict_gp850[d_str]).astype('float32')
        gp500 = read_nc_raw(dict_gp500[d_str]).astype('float32')
        if gp850.shape != gp500.shape or gp850.shape[0] != 31:
            raise ValueError(f"GP shape khong hop le: {gp850.shape} vs {gp500.shape}")
        gp = np.stack([gp850, gp500], axis=-1).astype('float32')

        X_tx_list.append(tx)
        X_gp_list.append(gp)
        X_lag_list.append(x_lag)
        Y_list.append(label)
        valid_dates.append(d_str)
        y_source_files.append(os.path.basename(dict_y[d_str]))

        if idx % 100 == 0 or idx == len(common_dates):
            print(f"  + Da xu ly: {idx}/{len(common_dates)} mau ({d_str})")

    except Exception as e:
        print(f"  [BO QUA] {d_str}: {e}")

if len(X_tx_list) == 0:
    raise RuntimeError("Khong co mau nao hop le. Kiem tra cac [BO QUA] o tren "
                       "(neu do Y raw thi sua file y hoac dat AUTO_SCALE_RAW_Y=True).")


# ==========================================
# 5. CHUYEN DOI SANG ARRAY
# ==========================================
X_tx_arr  = np.asarray(X_tx_list, dtype='float32')
X_gp_arr  = np.asarray(X_gp_list, dtype='float32')
X_lag_arr = np.asarray(X_lag_list, dtype='float32')
Y_arr     = np.asarray(Y_list, dtype='float32')
valid_dates_arr = np.asarray(valid_dates)

print()
print("=" * 70)
print("TENSOR CUOI CUNG")
print("=" * 70)
print(f"X_tx   : {X_tx_arr.shape}  | Dtype: {X_tx_arr.dtype}")
print(f"X_gp   : {X_gp_arr.shape}  | Dtype: {X_gp_arr.dtype}")
print(f"X_lag  : {X_lag_arr.shape} | Dtype: {X_lag_arr.dtype}")
print(f"Y      : {Y_arr.shape}     | Dtype: {Y_arr.dtype}")
print(f"dates  : {valid_dates_arr.shape}  | Dtype: {valid_dates_arr.dtype}")
if n_raw_fixed:
    print(f"[AUTO-SCALE] Da scale lai {n_raw_fixed} mau Y raw -> hay sua file y goc.")


# ==========================================
# 6. KIEM TRA TINH VALID
# ==========================================
n = len(X_tx_arr)
if len(X_gp_arr) != n or len(X_lag_arr) != n or len(Y_arr) != n or len(valid_dates_arr) != n:
    raise ValueError("So luong mau giua cac bien khong dong nhat!")
if Y_arr.shape[1:] != (30, 85):
    raise ValueError(f"Y phai co dang (N, 30, 85), hien tai: {Y_arr.shape}")
if X_lag_arr.shape[1:] != (30, 85):
    raise ValueError(f"X_lag phai co dang (N, 30, 85), hien tai: {X_lag_arr.shape}")

n_nan_y = int(np.isnan(Y_arr).sum())
n_nan_xlag = int(np.isnan(X_lag_arr).sum())
print(f"\nNaN trong Y: {n_nan_y} | NaN trong X_lag: {n_nan_xlag}")
if n_nan_y:
    print("  -> Thay NaN cua Y bang -1.0 (nho mask khi tinh loss neu can)")
    Y_arr = np.nan_to_num(Y_arr, nan=-1.0)

# Thong ke Y (bo qua gia tri -1 do NaN-fill neu co)
y_valid = Y_arr[Y_arr != -1.0] if n_nan_y else Y_arr.ravel()
q1, q3 = np.percentile(y_valid, [25, 75])
print()
print("=" * 70)
print("THONG KE Y TRONG CACHE (ky vong: median  0, min/max  -4..3)")
print("=" * 70)
print(f"median : {np.median(y_valid):.4f}")
print(f"IQR    : {q3 - q1:.4f}")
print(f"min/max: {y_valid.min():.4f} / {y_valid.max():.4f}")
print(f"mean   : {y_valid.mean():.4f} | mean abs: {np.abs(y_valid).mean():.4f}")
print(f"Quy doi nguoc ve C: median  {np.median(y_valid) * IQR_VAL + MEDIAN_VAL:.2f}, "
      f"min  {y_valid.min() * IQR_VAL + MEDIAN_VAL:.2f}, max  {y_valid.max() * IQR_VAL + MEDIAN_VAL:.2f}")

# Chan cache sai truoc khi luu
assert np.abs(y_valid).max() < Y_SCALED_ABS_MAX, (
    f"Y chua duoc scale (|max|={np.abs(y_valid).max():.2f}). "
    f"Kiem tra thu muc {os.path.abspath(SERVER_Y)} hoac dat AUTO_SCALE_RAW_Y=True.")

# Bao cao mau nao cua Y co median lech bat thuong (phat hien file lan)
per_sample_med = np.array([np.median(y[y != -1.0]) if (y != -1.0).any() else np.nan for y in Y_arr])
odd = np.where(np.abs(per_sample_med - np.nanmedian(per_sample_med)) > 3.0)[0]
if len(odd):
    print(f"\n[CANH BAO] {len(odd)} mau co median Y lech bat thuong so voi phan con lai, vi du:")
    for i in odd[:5]:
        print(f"   {valid_dates_arr[i]} | median={per_sample_med[i]:.3f} | file={y_source_files[i]}")


# ==========================================
# 7. LUU CACHE NPZ
# ==========================================
print()
print("=" * 70)
print("LUU CACHE MOI")
print("=" * 70)

np.savez_compressed(
    CACHE_SAVE_PATH,
    X_tx=X_tx_arr,
    X_gp=X_gp_arr,
    X_lag=X_lag_arr,
    Y=Y_arr,
    dates=valid_dates_arr,
    station_lat=station_lat,
    station_lon=station_lon,
    station_names=station_names
)

print(f"Da luu thanh cong file cache moi tai: {os.path.abspath(CACHE_SAVE_PATH)}")

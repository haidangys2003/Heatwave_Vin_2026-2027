# -*- coding: utf-8 -*-
"""
predict_Tx_EC_Interp_Station.py
===============================

Khong dung model AI. Doc truc tiep cac file netCDF du bao Tx cua EC
(control forecast, daily), noi suy tuyen tinh (bilinear) ve vi tri cac tram
va xuat Excel co format giong script predict_Tx_GP_TrueSpectral_AFNO_v3.py:

    Sheet1: cot 'Tram' + cac cot ngay du bao (base+1 ... base+T_OUT)
            moi hang = 1 tram

Gia thiet ve du lieu (chinh trong muc CONFIGURATION neu khac):
- Moi file .nc tuong ung 1 ngay khoi bao (base date), ten file chua ngay
  dang YYYYMMDD hoac YYYY-MM-DD (neu khong co, se lay tu bien thoi gian
  'time' / 'forecast_reference_time' cua file).
- Trong file co truc thoi gian (valid_time / time / step) chua cac ngay du bao.
- Neu du lieu theo gio (vd 6-hourly), se lay MAX theo ngay.
- Don vi K se tu dong doi sang do C.
"""

import os
import re
import glob
import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# 1. CONFIGURATION
# ============================================================

EC_DIR = '/imhen-data/share-imhen/quyennh/DangDepTrai/Heatwave_Vin_2026July/EC_data/Tx_cf_daily/'
FILE_PATTERN = '*.nc'

LONLAT_FILE = '../Lon-Lat.xlsx'          # cot: Stations, Lat, Lon

OUTPUT_ROOT = './'
OUTPUT_DIR_Y = os.path.join(OUTPUT_ROOT, 'EC_Interp_Original_Y')
OUTPUT_DIR_DY = os.path.join(OUTPUT_ROOT, 'EC_Interp_Derivative_Y')
EXPORT_DERIVATIVE = True                 # xuat them dY/dt nhu ban AI

T_OUT = 30                               # so ngay du bao (base+1 ... base+T_OUT)

# Ten bien nhiet do trong file nc. None -> tu dong do
VAR_NAME = None
VAR_CANDIDATES = ['mx2t6']

# Che do chon ngay khoi bao:
#   'all'          : tat ca file trong EC_DIR
#   'range'        : tu START_DATE den END_DATE
#   'custom_dates' : cac ngay trong CUSTOM_BASE_DATES
PREDICT_MODE = 'all'
START_DATE = '2024-01-01'
END_DATE = '2024-12-31'
CUSTOM_BASE_DATES = [
    # '2024-07-25',
]

# Neu tram nam ngoai luoi (noi suy ra NaN) -> lay diem luoi gan nhat
FALLBACK_NEAREST = True


# ============================================================
# 2. HELPERS
# ============================================================

LAT_NAMES = ['latitude', 'lat', 'Lat', 'y']
LON_NAMES = ['longitude', 'lon', 'Lon', 'x']


def _find_name(names, candidates):
    for c in candidates:
        if c in names:
            return c
    return None


def parse_date_from_name(path):
    m = re.search(r'(\d{4})[-_]?(\d{2})[-_]?(\d{2})', os.path.basename(path))
    if not m:
        return None
    try:
        return pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def get_base_date(path, ds):
    d = parse_date_from_name(path)
    if d is not None:
        return d
    for key in ['forecast_reference_time', 'time']:
        if key in ds.variables and ds[key].size >= 1:
            return pd.Timestamp(ds[key].values.ravel()[0]).normalize()
    raise ValueError("Khong xac dinh duoc base date tu ten file hoac noi dung.")


def pick_variable(ds):
    if VAR_NAME is not None:
        return ds[VAR_NAME]
    for c in VAR_CANDIDATES:
        if c in ds.data_vars:
            return ds[c]
    # fallback: bien dau tien co du chieu lat/lon
    for v in ds.data_vars:
        dims = ds[v].dims
        if _find_name(dims, LAT_NAMES) and _find_name(dims, LON_NAMES):
            return ds[v]
    raise ValueError(f"Khong tim thay bien nhiet do. Cac bien: {list(ds.data_vars)}")


def to_daily(da, base_date):
    """Tra ve DataArray voi dim 'day' (Timestamp 00:00), lay max theo ngay."""
    time_dim = _find_name(da.dims, ['valid_time', 'time', 'step'])
    if time_dim is None:
        raise ValueError(f"Khong co truc thoi gian trong dims {da.dims}")

    if time_dim == 'step':
        times = pd.Timestamp(base_date) + pd.to_timedelta(da['step'].values)
    else:
        times = pd.to_datetime(da[time_dim].values)

    da = da.assign_coords(day=(time_dim, pd.DatetimeIndex(times).normalize()))
    da = da.groupby('day').max()
    return da


def interp_to_stations(da, st_lat, st_lon):
    lat_name = _find_name(da.dims, LAT_NAMES)
    lon_name = _find_name(da.dims, LON_NAMES)
    if lat_name is None or lon_name is None:
        raise ValueError(f"Khong tim thay dim lat/lon trong {da.dims}")

    # Dua lon cua tram ve cung he voi luoi (0-360 hoac -180-180)
    lon_vals = da[lon_name].values
    st_lon = np.asarray(st_lon, dtype='float64').copy()
    if lon_vals.max() > 180:
        st_lon = np.mod(st_lon, 360.0)
    elif lon_vals.min() < 0:
        st_lon = np.where(st_lon > 180, st_lon - 360.0, st_lon)

    da = da.sortby(lat_name).sortby(lon_name)

    pts_lat = xr.DataArray(np.asarray(st_lat, dtype='float64'), dims='station')
    pts_lon = xr.DataArray(st_lon, dims='station')

    out = da.interp({lat_name: pts_lat, lon_name: pts_lon}, method='linear')

    if FALLBACK_NEAREST:
        nearest = da.sel({lat_name: pts_lat, lon_name: pts_lon}, method='nearest')
        out = out.where(~np.isnan(out), nearest)

    return out


def export_to_excel(values_2d, station_names, forecast_dates, out_path):
    """values_2d: (T, N_station) - giong script AI."""
    date_cols = [d.strftime('%Y-%m-%d') for d in forecast_dates]
    df_out = pd.DataFrame(values_2d.T, columns=date_cols)
    df_out.insert(0, 'Tram', station_names)
    df_out.to_excel(out_path, index=False, sheet_name='Sheet1')


# ============================================================
# 3. LOAD STATIONS
# ============================================================

print("\n" + "=" * 70)
print("NAP TRAM")
print("=" * 70, flush=True)

df_lonlat = pd.read_excel(LONLAT_FILE)
station_names = df_lonlat['Stations'].tolist()
station_lat = df_lonlat['Lat'].values.astype('float64')
station_lon = df_lonlat['Lon'].values.astype('float64')
N_STATION = len(station_names)
print(f"So tram: {N_STATION}", flush=True)


# ============================================================
# 4. LIST FILES + SELECT BASE DATES
# ============================================================

files = sorted(glob.glob(os.path.join(EC_DIR, FILE_PATTERN)))
if len(files) == 0:
    raise FileNotFoundError(f"Khong co file nao khop {FILE_PATTERN} trong {EC_DIR}")

file_dates = [(f, parse_date_from_name(f)) for f in files]

if PREDICT_MODE == 'all':
    selected = file_dates
elif PREDICT_MODE == 'range':
    d0, d1 = pd.Timestamp(START_DATE), pd.Timestamp(END_DATE)
    selected = [(f, d) for f, d in file_dates if d is not None and d0 <= d <= d1]
elif PREDICT_MODE == 'custom_dates':
    targets = set(pd.to_datetime(CUSTOM_BASE_DATES))
    selected = [(f, d) for f, d in file_dates if d in targets]
    found = {d for _, d in selected}
    for t in sorted(targets - found):
        print(f"[WARNING] Khong tim thay file cho {t.date()}")
else:
    raise ValueError("PREDICT_MODE khong hop le.")

if len(selected) == 0:
    raise ValueError("Khong co file nao duoc chon.")

print(f"-> Tim thay {len(files)} file, se xu ly {len(selected)} file", flush=True)


# ============================================================
# 5. PROCESS
# ============================================================

os.makedirs(OUTPUT_DIR_Y, exist_ok=True)
if EXPORT_DERIVATIVE:
    os.makedirs(OUTPUT_DIR_DY, exist_ok=True)

print("\n" + "=" * 70)
print("NOI SUY VA XUAT EXCEL")
print("=" * 70, flush=True)

n_ok = 0
n_err = 0

for i, (fpath, _) in enumerate(selected):
    try:
        with xr.open_dataset(fpath) as ds:
            base_date = get_base_date(fpath, ds)
            da = pick_variable(ds)

            # bo cac chieu singleton (number, surface, expver, ...)
            da = da.squeeze(drop=True)

            da = to_daily(da, base_date)

            forecast_dates = pd.date_range(
                start=base_date + pd.Timedelta(days=1), periods=T_OUT, freq='D'
            )
            da = da.reindex(day=forecast_dates)   # ngay thieu -> NaN

            da_st = interp_to_stations(da, station_lat, station_lon)
            y_orig = da_st.transpose('day', 'station').values.astype('float64')

        # Doi K -> do C
        if np.nanmean(y_orig) > 150:
            y_orig = y_orig - 273.15

        if y_orig.shape != (T_OUT, N_STATION):
            raise RuntimeError(f"Shape {y_orig.shape} != {(T_OUT, N_STATION)}")

        n_nan = int(np.isnan(y_orig).sum())
        if n_nan > 0:
            print(f"[CANH BAO] {base_date.date()}: {n_nan} o NaN "
                  f"(thieu ngay du bao hoac tram ngoai luoi)", flush=True)

        base_date_str = base_date.strftime('%Y-%m-%d')

        out_path_y = os.path.join(OUTPUT_DIR_Y, f'Pred_Station_{base_date_str}.xlsx')
        export_to_excel(y_orig, station_names, forecast_dates, out_path_y)

        if EXPORT_DERIVATIVE:
            y_deriv = np.gradient(y_orig, axis=0)
            out_path_dy = os.path.join(OUTPUT_DIR_DY, f'Pred_dY_Station_{base_date_str}.xlsx')
            export_to_excel(y_deriv, station_names, forecast_dates, out_path_dy)

        n_ok += 1

    except Exception as e:
        n_err += 1
        print(f"[LOI] {os.path.basename(fpath)}: {e}", flush=True)

    if (i + 1) % 20 == 0 or i == len(selected) - 1:
        print(f"-> Da xu ly {i + 1}/{len(selected)} (OK={n_ok}, Loi={n_err})", flush=True)


# ============================================================
# 6. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("HOAN TAT")
print("=" * 70)
print(f"OK   : {n_ok}")
print(f"LOI  : {n_err}")
print(f"\nY (nhiet do noi suy) : {OUTPUT_DIR_Y}/")
if EXPORT_DERIVATIVE:
    print(f"dY/dt                : {OUTPUT_DIR_DY}/")

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

# ============================== CONFIG ==============================

DEFAULT_INPUT_DIR = "../Robust_Scaled_Tx_Lead"          # thu muc chua cac file Robust_Scaled_Tx_*.nc
DEFAULT_OUTPUT_DIR = "./"                   # thu muc se ghi cac file x_lag_*.xlsx
DEFAULT_DF_DATA = "../df_data.xlsx"
DEFAULT_LON_LAT = "../Lon-Lat.xlsx"

X_FILE_PATTERN = "Robust_Scaled_Tx_*.nc"
X_NAME_REGEX = re.compile(r"Robust_Scaled_Tx_(\d{4}-\d{2}-\d{2})(.*)\.nc$")

# Thong so Robust Scaler
MEDIAN_VAL = #can't leak
IQR_VAL = #can't leak

# Pham vi lag time (tu ngay -30 den -1)
LAG_DAY_MIN = -30
LAG_DAY_MAX = -1

# So ngay lien tiep bi thieu toi da duoc phep noi suy tuyen tinh (theo thoi gian)
INTERP_MAX_GAP_DAYS = 5


# ============================== HAM TIEN ICH ==============================

def load_station_data(df_data_path, lon_lat_path):
    """Doc du lieu quan trac tram (df_data.xlsx) va toa do tram (Lon-Lat.xlsx)."""
    df = pd.read_excel(df_data_path)
    ll = pd.read_excel(lon_lat_path)
    ll.columns = [c.strip() for c in ll.columns]

    station_names = ll["Stations"].values.tolist()

    non_station_cols = {"time", "year", "month", "day", "dt"}
    df_station_cols = [c for c in df.columns if c not in non_station_cols]

    missing_coords = [s for s in station_names if s not in df_station_cols]
    if missing_coords:
        print("[CANH BAO] Cac tram sau co trong Lon-Lat.xlsx nhung khong co trong df_data.xlsx: %s"
              % missing_coords, file=sys.stderr)

    # Xu ly cot thoi gian
    if "time" in df.columns:
        df["dt"] = pd.to_datetime(df["time"])
    elif "dt" in df.columns:
        df["dt"] = pd.to_datetime(df["dt"])
    else:
        df["dt"] = pd.to_datetime(df[["year", "month", "day"]])

    df = df.set_index("dt").sort_index()

    # Noi suy tuyen tinh theo thoi gian de fill cac ngay bi thieu (NaN)
    df[df_station_cols] = df[df_station_cols].interpolate(
        method="time", limit=INTERP_MAX_GAP_DAYS, limit_area="inside"
    )

    return df, station_names


def parse_x_filename(path):
    """Tra ve (ngay0: pd.Timestamp, hau_to: str) tu ten file Robust_Scaled_Tx_YYYY-MM-DD<hau_to>.nc"""
    base = os.path.basename(path)
    m = X_NAME_REGEX.match(base)
    if not m:
        return None, None
    day0_str, suffix = m.groups()
    return pd.Timestamp(day0_str), suffix


def build_x_lag_excel(x_path, out_dir, df, station_cols):
    day0, suffix = parse_x_filename(x_path)
    if day0 is None:
        print("[BO QUA] Ten file khong dung dinh dang Robust_Scaled_Tx_YYYY-MM-DD...: %s"
              % x_path, file=sys.stderr)
        return None

    # Tao danh sach 30 ngay lag tu -30 den -1
    lag_offsets = np.arange(LAG_DAY_MIN, LAG_DAY_MAX + 1)
    
    dict_out = {"Tram": station_cols}
    missing_dates = []

    for offset in lag_offsets:
        date = day0 + pd.Timedelta(days=int(offset))
        date_str = str(date.date())
        
        if date in df.index:
            row = df.loc[date, station_cols]
            vals = row.to_numpy(dtype="f8")
            
            # Kiem tra neu con bat ky gia tri NaN nao sau khi noi suy
            if np.isnan(vals).any():
                missing_dates.append(date_str)
            else:
                # Tinh Robust Scaled
                scaled_vals = (vals - MEDIAN_VAL) / IQR_VAL
                dict_out[date_str] = np.round(scaled_vals, 4)  # Lam tron 4 chu so thap phan
        else:
            missing_dates.append(date_str)

    if missing_dates:
        print("[HUY] %s: THIEU quan trac qua khu cho ngay %s -> khong tao file x_lag."
              % (os.path.basename(x_path), missing_dates), file=sys.stderr)
        return None

    # Tao DataFrame ket qua
    df_x_lag = pd.DataFrame(dict_out)

    # Xuat file Excel
    out_name = "x_lag_%s%s.xlsx" % (day0.date(), suffix)
    out_path = os.path.join(out_dir, out_name)
    
    df_x_lag.to_excel(out_path, index=False)

    return {
        "x_file": os.path.basename(x_path),
        "x_lag_file": out_name,
        "day0": str(day0.date()),
        "n_time": len(lag_offsets),
        "n_station": len(station_cols),
    }


# ============================== MAIN ==============================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR,
                         help="Thu muc chua cac file Robust_Scaled_Tx_*.nc")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                         help="Thu muc se ghi cac file x_lag_*.xlsx")
    parser.add_argument("--df-data", default=DEFAULT_DF_DATA,
                         help="Duong dan toi df_data.xlsx")
    parser.add_argument("--lon-lat", default=DEFAULT_LON_LAT,
                         help="Duong dan toi Lon-Lat.xlsx")
    parser.add_argument("--pattern", default=X_FILE_PATTERN,
                         help="Mau ten file predictor can quet (glob pattern)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df, station_cols = load_station_data(args.df_data, args.lon_lat)

    x_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not x_files:
        print("[LOI] Khong tim thay file nao khop '%s' trong %s"
              % (args.pattern, args.input_dir), file=sys.stderr)
        sys.exit(1)

    print("Tim thay %d file predictor." % len(x_files))
    results = []
    for xf in x_files:
        res = build_x_lag_excel(xf, args.output_dir, df, station_cols)
        if res:
            results.append(res)
            print("[OK] %s -> %s (lag_time=%d, station=%d)" % (
                res["x_file"], res["x_lag_file"], res["n_time"], res["n_station"]))

    print("\nHoan tat: %d/%d file x_lag (.xlsx) da duoc tao trong %s (cac file thieu quan trac qua khu da bi bo qua)" %
          (len(results), len(x_files), args.output_dir))


if __name__ == "__main__":
    main()

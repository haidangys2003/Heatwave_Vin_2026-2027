import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

DEFAULT_INPUT_DIR = "../Robust_Scaled_Tx_Lead"          # thu muc chua cac file Robust_Scaled_Tx_*.nc
DEFAULT_OUTPUT_DIR = "./"                               # thu muc se ghi cac file y_*.xlsx
DEFAULT_DF_DATA = "../df_data.xlsx"
DEFAULT_LON_LAT = "../Lon-Lat.xlsx"

X_FILE_PATTERN = "Robust_Scaled_Tx_*.nc"
X_NAME_REGEX = re.compile(r"Robust_Scaled_Tx_(\d{4}-\d{2}-\d{2})(.*)\.nc$")

# Nguong phan loai CO DINH (khong doc tu file ngoai).
# Moi phan tu: (ma_bac, ten_bac, nguong_duoi_bao_gom, nguong_tren_bao_gom)
THRESHOLDS = [
    (1, "Bac 1 (Am / Chuyen tiep)", -np.inf, 32.8),
    (2, "Bac 2 (Bat dau nang nong)", 32.8, 34.9),
    (3, "Bac 3 (Nang nong chuan)", 34.9, 36.9),
    (4, "Bac 4 (Nang nong gay gat)", 36.9, 38.9),
    (5, "Bac 5 (Dac biet gay gat)", 38.9, np.inf)
]

MISSING_LABEL = -1  # ma nhan khi khong co du lieu quan trac (NaN)

# Chi lay cac moc thoi gian (lead day, tinh tu ngay0) trong khoang nay khi tao file y.
LEAD_DAY_MIN = 1
LEAD_DAY_MAX = 30

# So ngay lien tiep bi thieu toi da duoc phep noi suy tuyen tinh (theo thoi gian)
INTERP_MAX_GAP_DAYS = 5


# ============================== HAM TIEN ICH ==============================

def classify_factory(thresholds):
    """Tra ve ham phan loai 1 gia tri nhiet do -> ma Bac (vector hoa duoc)."""
    def classify(tx):
        if pd.isna(tx):
            return MISSING_LABEL
        for bac, _ten, tu, den in thresholds:
            if tu <= tx <= den:
                return bac
        return MISSING_LABEL
    return np.vectorize(classify)


def load_station_data(df_data_path, lon_lat_path):
    """Doc du lieu quan trac tram (df_data.xlsx) va toa do tram (Lon-Lat.xlsx)."""
    df = pd.read_excel(df_data_path)
    ll = pd.read_excel(lon_lat_path).set_index("Stations")

    non_station_cols = {"time", "year", "month", "day"}
    station_cols = [c for c in df.columns if c not in non_station_cols]

    missing_coords = [s for s in station_cols if s not in ll.index]
    if missing_coords:
        print("[CANH BAO] Cac tram sau khong co toa do trong Lon-Lat.xlsx va se bi bo qua: %s"
              % missing_coords, file=sys.stderr)
        station_cols = [s for s in station_cols if s not in missing_coords]

    df = df.set_index("time").sort_index()

    # Noi suy tuyen tinh theo thoi gian de fill cac ngay bi thieu (NaN)
    df[station_cols] = df[station_cols].interpolate(
        method="time", limit=INTERP_MAX_GAP_DAYS, limit_area="inside"
    )

    return df, station_cols


def parse_x_filename(path):
    """Tra ve (ngay0: pd.Timestamp, hau_to: str) tu ten file Robust_Scaled_Tx_YYYY-MM-DD<hau_to>.nc"""
    base = os.path.basename(path)
    m = X_NAME_REGEX.match(base)
    if not m:
        return None, None
    day0_str, suffix = m.groups()
    return pd.Timestamp(day0_str), suffix


def build_y_excel(x_path, out_dir, df, station_cols, classify_vec):
    day0, suffix = parse_x_filename(x_path)
    if day0 is None:
        print("[BO QUA] Ten file khong dung dinh dang Robust_Scaled_Tx_YYYY-MM-DD...: %s"
              % x_path, file=sys.stderr)
        return None

    
    lead_offsets = np.arange(LEAD_DAY_MIN, LEAD_DAY_MAX + 1)
    
    dict_out = {"Tram": station_cols}
    missing_dates = []

    for offset in lead_offsets:
        date = day0 + pd.Timedelta(days=int(offset))
        date_str = str(date.date())
        
        if date in df.index:
            row = df.loc[date, station_cols]
            vals = row.to_numpy(dtype="f8")
            
            if np.isnan(vals).any():
                missing_dates.append(date_str)
            else:
                labels = classify_vec(vals)
                dict_out[date_str] = labels
        else:
            missing_dates.append(date_str)

    if missing_dates:
        print("[HUY] %s: THIEU quan trac cho ngay %s -> khong tao file y."
              % (os.path.basename(x_path), missing_dates), file=sys.stderr)
        return None

    
    df_y = pd.DataFrame(dict_out)

    
    out_name = "y_%s%s.xlsx" % (day0.date(), suffix)
    out_path = os.path.join(out_dir, out_name)
    
    df_y.to_excel(out_path, index=False)

    return {
        "x_file": os.path.basename(x_path),
        "y_file": out_name,
        "day0": str(day0.date()),
        "n_time": len(lead_offsets),
        "n_station": len(station_cols),
    }


# ============================== MAIN ==============================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR,
                         help="Thu muc chua cac file Robust_Scaled_Tx_*.nc")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                         help="Thu muc se ghi cac file y_*.xlsx")
    parser.add_argument("--df-data", default=DEFAULT_DF_DATA,
                         help="Duong dan toi df_data.xlsx")
    parser.add_argument("--lon-lat", default=DEFAULT_LON_LAT,
                         help="Duong dan toi Lon-Lat.xlsx")
    parser.add_argument("--pattern", default=X_FILE_PATTERN,
                         help="Mau ten file predictor can quet (glob pattern)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    classify_vec = classify_factory(THRESHOLDS)

    df, station_cols = load_station_data(args.df_data, args.lon_lat)

    x_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not x_files:
        print("[LOI] Khong tim thay file nao khop '%s' trong %s"
              % (args.pattern, args.input_dir), file=sys.stderr)
        sys.exit(1)

    print("Tim thay %d file predictor." % len(x_files))
    results = []
    for xf in x_files:
        res = build_y_excel(xf, args.output_dir, df, station_cols, classify_vec)
        if res:
            results.append(res)
            print("[OK] %s -> %s (time=%d, station=%d)" % (
                res["x_file"], res["y_file"], res["n_time"], res["n_station"]))

    print("\nHoan tat: %d/%d file y (.xlsx) da duoc tao trong %s (cac file thieu quan trac da bi bo qua)" %
          (len(results), len(x_files), args.output_dir))


if __name__ == "__main__":
    main()

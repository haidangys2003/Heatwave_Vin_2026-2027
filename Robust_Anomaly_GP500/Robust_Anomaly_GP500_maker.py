import gc
import os
import numpy as np
import pandas as pd
import xarray as xr

# --- 1. CAU HINH ---
var_in_file = "gh"
var_name = "GP500"
INPUT_DIR = r"../EC_data/GP/"
OUTPUT_DIR = f"./"
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open("../hdate.txt", "r") as f:
    dates = [line.strip() for line in f if line.strip()]

new_lat = np.arange(40, 5, -1, dtype=np.float32)
new_lon = np.arange(74, 148, 1, dtype=np.float32)

# Robust Scale: IQR = Q3 - Q1 (mac dinh 75/25, co the doi sang 90/10 neu muon "robust" hon)
IQR_LOW_PCT = 25.0
IQR_HIGH_PCT = 75.0


# --- 2. HAM LOAD DU LIEU ---
def load_train_data():
    all_files = []
    print(f"--- Dang chuan bi du lieu huan luyen cho {var_name} ---")
    for year in range(2005, 2023):
        for d in dates:
            f_path = os.path.join(INPUT_DIR, f"GP_cf_{year}-{d}.nc")
            if os.path.exists(f_path):
                with xr.open_dataset(f_path, decode_timedelta=False) as ds_raw:
                    # Kiem tra chieu latitude cua file goc de slice cho dung
                    lat_orig = ds_raw["latitude"].values
                    lat_slice = (
                        slice(40, 6)
                        if lat_orig[0] > lat_orig[-1]
                        else slice(6, 20)
                    )

                    ds = (
                        ds_raw.isel(step=slice(0, 31))
                        .sel(
                            latitude=lat_slice,
                            longitude=slice(74, 147),
                            isobaricInhPa=500,
                        )
                        .interp(
                            latitude=new_lat,
                            longitude=new_lon,
                            method="linear",
                        )
                    )

                    data_val = ds[var_in_file].values.copy()

                start_dt = pd.to_datetime(f"{year}-{d}")
                doy = int(start_dt.dayofyear)

                all_files.append({"data": data_val, "doy": doy})
    return all_files


# --- 3. TINH TOAN CLIMATOLOGY (ROBUST: MEDIAN + IQR) ---
print("\n--- Buoc 1: Tinh Climatology (Robust Scale: Median + IQR) ---")
train_list = load_train_data()

if train_list:
    # KHAC PHUC LOI: Ep kieu ve int32 de ncview khong bi loi unknown data type (10)
    all_doys = np.unique([x["doy"] for x in train_list]).astype(np.int32)
    all_pentads = np.arange(7, dtype=np.int32)

    idx_31 = np.arange(31)
    p_labels = np.where(idx_31 == 0, 0, (idx_31 - 1) // 5 + 1)

    shape_4d = (len(all_doys), len(all_pentads), len(new_lat), len(new_lon))
    median_np = np.zeros(shape_4d, dtype=np.float32)
    iqr_np = np.zeros(shape_4d, dtype=np.float32)

    for i, doy in enumerate(all_doys):
        doy_data = np.stack(
            [x["data"] for x in train_list if x["doy"] == doy]
        )

        for p in all_pentads:
            p_indices = np.where(p_labels == p)[0]
            sub_data = doy_data[:, p_indices, :, :]

            median_np[i, p, :, :] = np.nanmedian(sub_data, axis=(0, 1))
            q_low, q_high = np.nanpercentile(
                sub_data, [IQR_LOW_PCT, IQR_HIGH_PCT], axis=(0, 1)
            )
            iqr_np[i, p, :, :] = q_high - q_low

    # Dong goi Dataset voi kieu du lieu int32 cho coord
    coords = {
        "start_doy": all_doys,
        "lead_pentad": all_pentads,
        "latitude": new_lat,
        "longitude": new_lon,
    }
    dims = ("start_doy", "lead_pentad", "latitude", "longitude")

    clim_median = xr.Dataset({var_in_file: (dims, median_np)}, coords=coords)
    clim_iqr = xr.Dataset({var_in_file: (dims, iqr_np)}, coords=coords)
    clim_iqr = xr.where(clim_iqr <= 1e-6, 1.0, clim_iqr)

    # KHAC PHUC LOI: Luu voi dinh dang NETCDF4_CLASSIC hoac NETCDF3_64BIT
    clim_median.to_netcdf(
        f"{OUTPUT_DIR}{var_name}_clim_median_DOY_PLead.nc", format="NETCDF4"
    )
    clim_iqr.to_netcdf(
        f"{OUTPUT_DIR}{var_name}_clim_iqr_DOY_PLead.nc", format="NETCDF4"
    )
    print("--- Da luu Climatology 4D chuan (Median/IQR) ---")

    del train_list, median_np, iqr_np
    gc.collect()

# --- 4. TINH ROBUST-SCALED ANOMALY ---
print("\n--- Buoc 2: Tao file Robust-Scaled Anomaly ---")
climatology_median = xr.open_dataset(
    f"{OUTPUT_DIR}{var_name}_clim_median_DOY_PLead.nc"
)
climatology_iqr = xr.open_dataset(
    f"{OUTPUT_DIR}{var_name}_clim_iqr_DOY_PLead.nc"
)

idx_31 = np.arange(31)
p_labels = np.where(idx_31 == 0, 0, (idx_31 - 1) // 5 + 1)

for year in range(2005, 2025):
    for d in dates:
        f_path = os.path.join(INPUT_DIR, f"GP_cf_{year}-{d}.nc")
        if not os.path.exists(f_path):
            continue

        with xr.open_dataset(f_path, decode_timedelta=False) as ds_fc:
            orig_time = ds_fc.step.isel(step=slice(0, 31)).copy()

            lat_orig = ds_fc["latitude"].values
            lat_slice = (
                slice(40, 6) if lat_orig[0] > lat_orig[-1] else slice(6, 40)
            )

            ds_fc_p = (
                ds_fc.isel(step=slice(0, 31))
                .sel(
                    latitude=lat_slice,
                    longitude=slice(74, 147),
                    isobaricInhPa=500,
                )
                .interp(latitude=new_lat, longitude=new_lon, method="linear")
            )

            doy = int(pd.to_datetime(f"{year}-{d}").dayofyear)

            med = climatology_median[var_in_file].sel(start_doy=doy).values[
                p_labels, :, :
            ]
            iqr = climatology_iqr[var_in_file].sel(start_doy=doy).values[
                p_labels, :, :
            ]

            anom_val = (ds_fc_p[var_in_file].values - med) / iqr

            ds_anom = xr.DataArray(
                anom_val.astype(np.float32),
                coords=[orig_time, new_lat, new_lon],
                dims=["step", "latitude", "longitude"],
            )
            out_file = os.path.join(
                OUTPUT_DIR, f"Robust_Anomaly_{var_name}_{year}-{d}.nc"
            )
            ds_anom.to_dataset(name=var_name).to_netcdf(out_file)

    print(f"Hoan thanh nam {year}")

print("\nAll done!")

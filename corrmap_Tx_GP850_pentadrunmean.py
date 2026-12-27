import numpy as np
import xarray as xr
from scipy import stats

GRID_FILE = "anomaly_GP0Z.850_pentadrunmean_2005_2024.nc"
INDEX_FILE = "../anomaly_fldmedian_Tx_pentadrunmean_2005_2024.nc"
VAR_TX = "var167"
VAR_GP = "z"

LAGS = [0]      # đơn vị NGÀY: GP tại ngày t, Tx tại ngày t+LAG
ALPHA = 0.01    # mức ý nghĩa hai phía
PCTL = 95       # chỉ giữ các ô có |r| >= phân vị này
# ==============================================================

def pair_indices(years, lag):
    """Chỉ số các cặp (t, t+lag), không vượt qua ranh giới giữa các năm."""
    i_t, i_lead = [], []
    for y in np.unique(years):
        idx = np.where(years == y)[0]
        i_t.extend(idx[: len(idx) - lag])
        i_lead.extend(idx[lag:])
    return np.array(i_t), np.array(i_lead)


def lagged_corr(x, y, years, lag):
    """Tương quan Pearson giữa x(t) và y(t+lag); trả về (r, số cặp mẫu)."""
    i_t, i_lead = pair_indices(years, lag)
    a = x.isel(time=i_t)
    b = y.isel(time=i_lead).assign_coords(time=a.time)
    return xr.corr(a, b, dim="time"), len(i_t)


def main():
    gp = xr.open_dataset(GRID_FILE)[VAR_GP].load()
    tx = xr.open_dataset(INDEX_FILE)[VAR_TX].load()
    tx = tx.squeeze([d for d in tx.dims if d != "time" and tx.sizes[d] == 1], drop=True)
    if tx.dims != ("time",):
        raise ValueError(f"Tx phải là chuỗi 1 chiều theo time, hiện có: {tx.dims}")

    dates_gp = gp.time.dt.strftime("%Y-%m-%d").values
    dates_tx = tx.time.dt.strftime("%Y-%m-%d").values
    if not np.array_equal(dates_gp, dates_tx):
        raise ValueError("Trục thời gian của GP và Tx không khớp.")
    tx = tx.assign_coords(time=gp.time)

    years = gp.time.dt.year.values
    print("Số ngày mỗi năm:", dict(zip(*np.unique(years, return_counts=True))))

    # Tự tương quan lag-1 ngày
    rho_tx = float(lagged_corr(tx, tx, years, 1)[0])
    rho_gp = lagged_corr(gp, gp, years, 1)[0]
    print(f"rho_Tx = {rho_tx:.4f}")

    for lag in LAGS:
        r, n = lagged_corr(gp, tx, years, lag)

        # Neff, t_crit và r_crit cho từng ô lưới
        neff = n * (1 - rho_tx * rho_gp) / (1 + rho_tx * rho_gp)
        df = (neff - 2).where(neff > 2)
        t_crit = xr.apply_ufunc(lambda v: stats.t.ppf(1 - ALPHA / 2, v), df)
        r_crit = t_crit / np.sqrt(df + t_crit**2)

        r_pctl = np.nanpercentile(np.abs(r.values), PCTL, method="inverted_cdf")
        mask = ((np.abs(r) >= r_crit) & (np.abs(r) >= r_pctl)).astype("int8")

        out = xr.Dataset({VAR_TX: r, "mask_sig99": mask, "neff": neff, "r_crit": r_crit})
        out[VAR_TX].attrs["long_name"] = "correlation coefficient Tx - GP850"
        out = out.expand_dims(time=[gp.time.values[0]])

        out_file = f"Tx.p+{lag}d_GP850.p_corrmap.nc"
        out.to_netcdf(out_file)
        print(f"Lag T+{lag} ngày: N = {n}, P{PCTL}(|r|) = {r_pctl:.4f} -> {out_file}")


if __name__ == "__main__":
    main()

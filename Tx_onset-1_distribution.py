"""
Histogram tan suat Tx 1 ngay truoc onset moi dot nang nong (theo tung tram).
Quy tac xac dinh dot nang nong: giong het code toi uu nguong LOYO
(Tx >= 35 -> nhi phan; dot >= 2 ngay; va khe ho 1 ngay giua 2 ngay nong).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================ CAU HINH ============================
INPUT_XLSX = "df_data.xlsx"        # cot: time, year, month, day, <85 tram>
YEARS      = range(2005, 2023)     # train+val; dung range(2005, 2025) cho toan bo, [2023, 2024] cho test
TAG        = "_2005-2022"
OUT_XLSX   = f"Histogram_Tx_1ngay_truoc_onset{TAG}.xlsx"
OUT_PNG    = f"Histogram_Tx_1ngay_truoc_onset{TAG}.png"
TX_THRESHOLD = 35.0                # Tx >= 35 -> ngay nang nong
MIN_DURATION = 2
MAX_GAP      = 1
BIN_STEP     = 0.1                 # bac nhiet do (do C)
MARK_X       = 32.9                # diem can danh dau tren hinh (None de tat)
PLOT_XMIN    = 28.0                # chi de ve hinh; bang van day du
# ==================================================================


def extract_heatwave_events(binary_seq, min_duration=MIN_DURATION, max_gap=MAX_GAP):
    """Giu nguyen logic goc. Tra ve tuple (start_idx, end_idx) cua cac dot."""
    n = len(binary_seq)
    if n == 0 or not np.any(binary_seq == 1):
        return ()
    filled = binary_seq.copy()
    zero_indices = np.where(filled == 0)[0]
    if len(zero_indices) > 0:
        split_pts = np.where(np.diff(zero_indices) > 1)[0] + 1
        for run in np.split(zero_indices, split_pts):
            s0, e0 = run[0], run[-1]
            if s0 > 0 and e0 < n - 1 and filled[s0 - 1] == 1 and filled[e0 + 1] == 1 \
                    and (e0 - s0 + 1) <= max_gap:
                filled[s0:e0 + 1] = 1
    events, in_event, start_t = [], False, 0
    for t in range(n):
        if filled[t] == 1 and not in_event:
            in_event, start_t = True, t
        elif filled[t] == 0 and in_event:
            in_event = False
            if (t - start_t) >= min_duration:
                events.append((start_t, t - 1))
    if in_event and (n - start_t) >= min_duration:
        events.append((start_t, n - 1))
    return tuple(events)


def collect_onsets(df):
    """Voi moi doan lien tuc (khong co ngay thieu) va moi tram, tim cac dot
    va lay Tx cua ngay ngay truoc onset."""
    stations = [c for c in df.columns if c not in ("time", "year", "month", "day")]
    # ngat doan tai moi cho thieu ngay (vd khoang trong thang 10-1, ngay thieu)
    seg_id = (df["time"].diff() != pd.Timedelta("1D")).cumsum()
    rows = []
    for _, g in df.groupby(seg_id):
        times = g["time"].values
        for st in stations:
            x = g[st].values
            b = (x >= TX_THRESHOLD).astype(np.int8)
            for s, e in extract_heatwave_events(b):
                if s == 0:          # khong co ngay truoc trong doan -> bo qua
                    continue
                rows.append({
                    "Tram": st,
                    "Onset": pd.Timestamp(times[s]),
                    "Ngay_truoc": pd.Timestamp(times[s - 1]),
                    "Tx_1d_truoc": x[s - 1],
                    "Tx_onset": x[s],
                    "Do_dai": e - s + 1,
                })
    return pd.DataFrame(rows)


def build_histogram(ev):
    scale = round(1 / BIN_STEP)
    k = np.round(ev["Tx_1d_truoc"].values * scale).astype(int)
    top = int(np.ceil(TX_THRESHOLD * scale)) - 1      # bac cao nhat = 34.9
    idx = np.arange(k.min(), top + 1)
    cnt = np.array([(k == i).sum() for i in idx])
    tot = cnt.sum()
    return pd.DataFrame({
        "Tx_1d_truoc_onset (C)": idx / scale,
        "So_dot": cnt,
        "Tan_suat (%)": np.round(cnt / tot * 100, 3),
        "Tan_suat_tich_luy (%)": np.round(np.cumsum(cnt) / tot * 100, 3),
    })


def plot_histogram(h, n_events, path):
    xcol = "Tx_1d_truoc_onset (C)"
    fig, ax = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [3, 1.4]})
    sub = h[h[xcol] >= PLOT_XMIN]
    ax[0].bar(sub[xcol], sub["So_dot"], width=BIN_STEP * 0.9, color="#d9622b")
    ax[0].set_xlabel("Tx ngày liền trước onset (°C)")
    ax[0].set_ylabel("Số đợt nắng nóng")
    ax[0].set_title(f"Phân bố tần suất Tx 1 ngày trước onset (n = {n_events} đợt, {min(YEARS)}–{max(YEARS)})\n"
                    f"Ngưỡng Tx ≥ {TX_THRESHOLD:g}°C, ≥{MIN_DURATION} ngày, vá khe hở {MAX_GAP} ngày")
    ax[0].set_xticks(np.arange(PLOT_XMIN, TX_THRESHOLD + 0.1, 0.5))
    ax[0].tick_params(axis="x", rotation=45)
    ax[0].grid(axis="y", alpha=0.3)
    ax[1].plot(h[xcol], h["Tan_suat_tich_luy (%)"], color="#2b6fd9")
    if MARK_X is not None:
        r = h[np.isclose(h[xcol], MARK_X)].iloc[0]
        cum, cnt, fr = r["Tan_suat_tich_luy (%)"], int(r["So_dot"]), r["Tan_suat (%)"]
        ax[0].bar([MARK_X], [cnt], width=BIN_STEP * 0.9, color="#1b9e3a", zorder=3)
        ax[0].axvline(MARK_X, color="#1b9e3a", ls="--", lw=1.2, zorder=2)
        ax[0].annotate(f"Tx = {MARK_X:g}°C\nSố đợt: {cnt} ({fr:.2f}%)\nTần suất tích lũy (≤ {MARK_X:g}°C): {cum:.2f}%",
                       xy=(MARK_X, cnt), xytext=(MARK_X - 3.2, cnt + 0.18 * h["So_dot"].max()),
                       fontsize=10, fontweight="bold", color="#1b9e3a",
                       arrowprops=dict(arrowstyle="->", color="#1b9e3a"),
                       bbox=dict(boxstyle="round", fc="white", ec="#1b9e3a"))
        ax[1].axvline(MARK_X, color="#1b9e3a", ls="--", lw=1.2)
        ax[1].plot([MARK_X], [cum], "o", color="#1b9e3a", ms=8, zorder=3)
        ax[1].annotate(f"{MARK_X:g}°C → {cum:.2f}%", xy=(MARK_X, cum),
                       xytext=(MARK_X - 4.5, min(cum + 25, 95)), fontsize=10,
                       fontweight="bold", color="#1b9e3a",
                       arrowprops=dict(arrowstyle="->", color="#1b9e3a"))
    ax[1].set_xlabel("Tx (°C) – toàn dải")
    ax[1].set_ylabel("Tích lũy (%)")
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close(fig)


def main():
    df = pd.read_excel(INPUT_XLSX)
    df["time"] = pd.to_datetime(df["time"])
    df = df[df["time"].dt.year.isin(list(YEARS))]
    df = df.sort_values("time").reset_index(drop=True)

    ev = collect_onsets(df)
    print(f"Tong so dot (co ngay truoc onset): {len(ev)}")

    h = build_histogram(ev)
    by_station = ev.groupby("Tram").size().rename("So_dot").reset_index()

    with pd.ExcelWriter(OUT_XLSX) as w:
        h.to_excel(w, sheet_name="Histogram_0.1C", index=False)
        ev.sort_values(["Tram", "Onset"]).to_excel(w, sheet_name="Danh_sach_dot", index=False)
        by_station.to_excel(w, sheet_name="So_dot_theo_tram", index=False)

    plot_histogram(h, len(ev), OUT_PNG)
    print(f"Da luu: {OUT_XLSX}, {OUT_PNG}")


if __name__ == "__main__":
    main()
import os
import glob
import re
import multiprocessing
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneGroupOut

# ==============================================================================
# CAU HINH DUONG DAN & THAM SO
# ==============================================================================
PRED_FOLDER = './EC_Interp_Original_Y'    # Thu muc chua Pred_Station_YYYY-MM-DD.xlsx
Y_FOLDER    = '../y_binary'                       # Thu muc chua y_YYYY-MM-DD.xlsx (nhan 0/1)

TRAIN_VAL_YEARS = list(range(2005, 2023))  # LOYO
TEST_YEARS      = [2023, 2024]             # Test doc lap

THRESHOLD_CANDIDATES = np.arange(27.0, 37.5, 0.5)
ALPHA = 0.5   # He so san cho overlap trong F1 event-based (giu nguyen nhu ban dau)

# Do "sac" cua phat FBI: fbi_score_sac = fbi_score ** GAMMA_FBI
#   GAMMA_FBI = 1.0 -> cong thuc ban dau (F1 va FBI vai tro ngang nhau, phat nhe)
#   GAMMA_FBI > 1.0 -> van doi xung (khong thien vi du-bao hay thieu-bao), nhung
#                      phat NANG HON khi FBI lech xa 1, keo nguong ve phia
#                      "dung luong" manh hon. Tang dan 1.5 -> 2.0 -> 3.0 va quan
#                      sat Optimal_Threshold/Day_FBI o Metrics_Train_Test.xlsx
#                      de chon muc vua y (danh doi voi Range_F1 se giam nhe).
GAMMA_FBI = 2.0


STATION_FILTER = None

OUTPUT_EXCEL_THRESHOLDS = "Best_Threshold.xlsx"
OUTPUT_EXCEL_EVAL       = "Metrics_Train_Test.xlsx"

N_JOBS = max(1, multiprocessing.cpu_count() - 2)

LEAD_WINDOWS = ((0, 9), (10, 19), (20, 29))

# ==============================================================================
# 1. TRICH XUAT DOT NANG NONG & OVERLAP (GIU NGUYEN NHU BAN GOC)
# ==============================================================================
def extract_heatwave_events(binary_seq, min_duration=2, max_gap=1):
    n = len(binary_seq)
    if n == 0 or not np.any(binary_seq == 1):
        return ()

    filled = binary_seq.copy()
    zero_indices = np.where(filled == 0)[0]

    if len(zero_indices) > 0:
        diffs = np.diff(zero_indices)
        split_pts = np.where(diffs > 1)[0] + 1
        zero_runs = np.split(zero_indices, split_pts)

        for run in zero_runs:
            start_0, end_0 = run[0], run[-1]
            gap_len = end_0 - start_0 + 1
            if start_0 > 0 and end_0 < n - 1:
                if filled[start_0 - 1] == 1 and filled[end_0 + 1] == 1 and gap_len <= max_gap:
                    filled[start_0:end_0 + 1] = 1

    events = []
    in_event = False
    start_t = 0
    for t in range(n):
        if filled[t] == 1 and not in_event:
            in_event = True
            start_t = t
        elif filled[t] == 0 and in_event:
            in_event = False
            if (t - start_t) >= min_duration:
                events.append((start_t, t - 1))
    if in_event and (n - start_t) >= min_duration:
        events.append((start_t, n - 1))

    return tuple(events)


def compute_adaptive_weights(start_idx, end_idx):
    length = end_idx - start_idx + 1
    if start_idx == 0:
        return np.ones(length, dtype=float)
    return np.arange(length, 0, -1, dtype=float)


def calculate_weighted_overlap(event_target, list_matching_events):
    ts, te = event_target
    weights = compute_adaptive_weights(ts, te)
    total_weight = np.sum(weights)

    matched_indices = []
    for ps, pe in list_matching_events:
        inter_s = max(ts, ps)
        inter_e = min(te, pe)
        if inter_s <= inter_e:
            for day in range(inter_s, inter_e + 1):
                matched_indices.append(day - ts)

    if len(matched_indices) == 0:
        return 0.0

    matched_indices = np.unique(matched_indices)
    return np.sum(weights[matched_indices]) / total_weight


# ==============================================================================
# 2. METRIC: RANGE-F1 (EVENT) + DAY-FBI (NGAY), VAI TRO NGANG NHAU
# ==============================================================================
def compute_event_level_metrics(records, threshold, lead_idx, alpha=ALPHA):
    """
    Tra ve:
        rec, prec, f1   : Range-based Recall/Precision/F1 theo EVENT (nhu code goc)
        n_te, n_pe      : so dot thuc te / du bao co onset trong lead nay
        fbi             : Frequency Bias theo NGAY, CHI TINH TRONG CUA SO LEAD
                          (khong tinh phan su kien tran ra ngoai cua so)
    """
    w_start, w_end = LEAD_WINDOWS[lead_idx - 1]

    rec_scores = []
    prec_scores = []
    n_te = 0
    n_pe = 0
    total_true_days = 0
    total_pred_days = 0

    for r in records:
        pred_bin = (r['p_seq'] >= threshold).astype(np.int8)
        pred_events = extract_heatwave_events(pred_bin)
        true_events = r['true_events']

        # ---- Day-FBI: dem ngay duong CLIP theo dung cua so lead ----
        total_true_days += int(r['y_seq'][w_start:w_end + 1].sum())
        total_pred_days += int(pred_bin[w_start:w_end + 1].sum())

        # ---- Range-F1: loc theo onset nam trong lead (giu nguyen logic goc) ----
        te_lead = [e for e in true_events if w_start <= e[0] <= w_end]
        pe_lead = [e for e in pred_events if w_start <= e[0] <= w_end]

        n_te += len(te_lead)
        n_pe += len(pe_lead)

        for te in te_lead:
            ov = calculate_weighted_overlap(te, pred_events)
            rec_scores.append(alpha + (1.0 - alpha) * ov if ov > 0 else 0.0)

        for pe in pe_lead:
            ov = calculate_weighted_overlap(pe, true_events)
            prec_scores.append(alpha + (1.0 - alpha) * ov if ov > 0 else 0.0)

    # ---- Range F1 ----
    if n_te == 0 and n_pe == 0:
        rec, prec, f1 = np.nan, np.nan, np.nan
    elif n_te == 0 and n_pe > 0:
        rec, prec, f1 = 0.0, 0.0, 0.0
    elif n_te > 0 and n_pe == 0:
        rec, prec, f1 = 0.0, 0.0, 0.0
    else:
        rec = np.mean(rec_scores) if rec_scores else 0.0
        prec = np.mean(prec_scores) if prec_scores else 0.0
        f1 = (2 * prec * rec) / (prec + rec + 1e-7) if (prec + rec) > 0 else 0.0

    # ---- Day FBI ----
    if total_true_days == 0 and total_pred_days == 0:
        fbi = np.nan
    elif total_true_days == 0:
        fbi = np.inf     # du bao co ngay duong nhung thuc te khong co ngay nao -> bias vo han
    else:
        fbi = total_pred_days / total_true_days

    return rec, prec, f1, n_te, n_pe, fbi, total_true_days, total_pred_days


def fbi_to_score(fbi):
    """
    Chuyen FBI thanh mot diem so trong (0, 1], dong vai tro tuong duong voi F1:
        fbi_score = min(FBI, 1/FBI)
    -> FBI = 1 (du bao dung luong)          => fbi_score = 1.0 (toi da)
    -> FBI = 2 hoac 0.5 (lech gap doi)       => fbi_score = 0.5
    -> FBI = 3 hoac 0.33 (lech gap 3)        => fbi_score = 0.33
    Doi xung theo ca 2 huong qua-du-bao va thieu-du-bao.
    """
    if np.isnan(fbi):
        return np.nan
    if np.isinf(fbi) or fbi <= 0:
        return 0.0
    return min(fbi, 1.0 / fbi)


def combined_f1_fbi_score(f1, fbi, gamma_fbi=GAMMA_FBI):
    """
    Ket hop Range-F1 (chat luong khop hinh dang/vi tri dot) va Day-FBI (chat luong
    ve luong/do phu) bang TRUNG BINH DIEU HOA - giong het cach F1 ket hop Precision
    va Recall - de dam bao CA HAI CO VAI TRO NGANG NHAU trong CONG THUC.

    fbi_score duoc nang len luy thua gamma_fbi truoc khi dua vao trung binh dieu
    hoa: gamma_fbi=1.0 la phat nhe (nhu ban dau); gamma_fbi>1.0 van DOI XUNG giua
    du-bao va thieu-bao, nhung phat NANG HON khi FBI lech xa 1, giup keo nguong
    toi uu ve gan FBI=1 manh hon trong cac truong hop F1 cao "che lap" FBI xau
    (thuong gap o mua he do nen nhiet cao).

    Neu mot trong hai la NaN (khong co du lieu de danh gia), tra ve cai con lai.
    Neu ca hai NaN, tra ve NaN (khong co du lieu).
    """
    fbi_score = fbi_to_score(fbi)
    if not np.isnan(fbi_score):
        fbi_score = fbi_score ** gamma_fbi

    if np.isnan(f1) and np.isnan(fbi_score):
        return np.nan
    if np.isnan(f1):
        return fbi_score
    if np.isnan(fbi_score):
        return f1

    if (f1 + fbi_score) <= 0:
        return 0.0
    return (2 * f1 * fbi_score) / (f1 + fbi_score + 1e-7)


# ==============================================================================
# 3. NAP DU LIEU
# ==============================================================================
def read_single_date_pair(pf, y_dir, target_years):
    match = re.search(r'(\d{4})-(\d{2})-\d{2}', os.path.basename(pf))
    if not match:
        return []
    year = int(match.group(1))
    month = int(match.group(2))
    date_str = match.group(0)

    if year not in target_years:
        return []
    if month in [3, 4, 5]:
        season = 'Spring'
    elif month in [6, 7, 8]:
        season = 'Summer'
    else:
        return []

    yf = os.path.join(y_dir, f"y_{date_str}.xlsx")
    if not os.path.exists(yf):
        return []

    try:
        df_p = pd.read_excel(pf)
        df_y = pd.read_excel(yf)
    except Exception:
        return []

    stations = df_p['Tram'].values
    p_vals = df_p.iloc[:, 1:31].values.astype(np.float32)
    y_vals = df_y.iloc[:, 1:31].values.astype(np.int8)

    records = []
    for s_idx, st in enumerate(stations):
        if STATION_FILTER is not None and st not in STATION_FILTER:
            continue
        y_seq = y_vals[s_idx]
        t_events = extract_heatwave_events(y_seq)
        records.append({
            'station': st,
            'season': season,
            'year': year,
            'date': date_str,
            'p_seq': p_vals[s_idx],
            'y_seq': y_seq,
            'true_events': t_events
        })
    return records


def load_full_dataset(pred_dir, y_dir, target_years):
    p_files = sorted(glob.glob(os.path.join(pred_dir, "Pred_Station_*.xlsx")))
    if len(p_files) == 0:
        return pd.DataFrame()
    nested = Parallel(n_jobs=N_JOBS, batch_size=32)(
        delayed(read_single_date_pair)(pf, y_dir, target_years) for pf in p_files
    )
    flat = [item for sublist in nested for item in sublist]
    return pd.DataFrame(flat)


# ==============================================================================
# 4. WORKER TOI UU LOYO - CHON NGUONG THEO COMBINED SCORE (F1 va FBI ngang nhau)
# ==============================================================================
def optimize_single_station_season(station, season, group_records, years_group):
    logo = LeaveOneGroupOut()
    station_results = []

    unique_years = np.unique(years_group)
    if len(unique_years) < 2:
        return []

    for lead_idx in [1, 2, 3]:
        lead_name = f'Lead_{lead_idx}'
        fold_thresholds = []

        for train_idx, _ in logo.split(group_records, groups=years_group):
            train_subset = [group_records[i] for i in train_idx]

            best_th = 2.5
            best_score = -np.inf

            for th in THRESHOLD_CANDIDATES:
                rec, prec, f1, n_te, n_pe, fbi, _, _ = compute_event_level_metrics(
                    train_subset, th, lead_idx
                )

                if np.isnan(f1):
                    # Khong co du lieu (khong co dot thuc/du bao nao trong lead nay)
                    f1_eff = 0.0 if n_pe > 0 else 0.5
                else:
                    f1_eff = f1

                score = combined_f1_fbi_score(f1_eff, fbi)
                if np.isnan(score):
                    score = 0.0

                if score > best_score:
                    best_score = score
                    best_th = th

            fold_thresholds.append(best_th)

        final_th = round(float(np.mean(fold_thresholds)), 3)
        station_results.append({
            'Tram': station,
            'Mua': season,
            'Lead_Time': lead_name,
            'Optimal_Threshold': final_th
        })

    return station_results


# ==============================================================================
# 5. DANH GIA TREN TAP DU LIEU - BAO CAO CA RANGE-F1, DAY-FBI, COMBINED SCORE
# ==============================================================================
def evaluate_dataset_global(df_data, threshold_dict):
    results = []
    for (station, season), group in df_data.groupby(['station', 'season']):
        records = group.to_dict('records')

        for lead_idx in [1, 2, 3]:
            lead_name = f'Lead_{lead_idx}'
            th = threshold_dict.get((station, season, lead_name), 2.5)

            rec, prec, f1, n_te, n_pe, fbi, n_true_days, n_pred_days = compute_event_level_metrics(
                records, th, lead_idx
            )
            fbi_score = fbi_to_score(fbi)                      # gamma=1.0, de tham khao
            fbi_score_sac = fbi_score ** GAMMA_FBI if not np.isnan(fbi_score) else np.nan
            combined = combined_f1_fbi_score(f1 if not np.isnan(f1) else np.nan, fbi)

            results.append({
                'Tram': station,
                'Mua': season,
                'Lead_Time': lead_name,
                'Threshold': th,
                'Range_Recall': round(rec, 4) if not np.isnan(rec) else "No Events",
                'Range_Precision': round(prec, 4) if not np.isnan(prec) else "No Events",
                'Range_F1': round(f1, 4) if not np.isnan(f1) else "No Events",
                'Day_FBI': round(fbi, 3) if not (np.isnan(fbi) or np.isinf(fbi)) else ("Inf" if np.isinf(fbi) else "No Events"),
                'FBI_Score': round(fbi_score, 4) if not np.isnan(fbi_score) else "No Events",
                f'FBI_Score_gamma{GAMMA_FBI}': round(fbi_score_sac, 4) if not np.isnan(fbi_score_sac) else "No Events",
                'Combined_Score': round(combined, 4) if not np.isnan(combined) else "No Events",
                'So_Ngay_That': n_true_days,
                'So_Ngay_Du_Bao': n_pred_days,
                'Tong_Dot_Thuc_Te': n_te,
                'Tong_Dot_Du_Bao': n_pe
            })
    return pd.DataFrame(results)


# ==============================================================================
# 6. CHUONG TRINH CHINH
# ==============================================================================
def main():
    print(f"-> Su dung song song {N_JOBS} CPU Cores...")
    if STATION_FILTER:
        print(f"-> CHI CHAY THU CHO CAC TRAM: {STATION_FILTER}")

    print(f"-> 1. Nap tap Train/Val ({min(TRAIN_VAL_YEARS)} - {max(TRAIN_VAL_YEARS)})...")
    df_train = load_full_dataset(PRED_FOLDER, Y_FOLDER, TRAIN_VAL_YEARS)
    print(f"   Tong so mau Train: {len(df_train)}")

    print(f"-> 2. Nap tap Test ({min(TEST_YEARS)} - {max(TEST_YEARS)})...")
    df_test = load_full_dataset(PRED_FOLDER, Y_FOLDER, TEST_YEARS)
    print(f"   Tong so mau Test: {len(df_test)}")

    if len(df_train) == 0:
        print("[LOI] Khong tim thay mau Train nao. Kiem tra lai thu muc!")
        return

    grouped_tasks = [
        (st, se, grp.to_dict('records'), grp['year'].values)
        for (st, se), grp in df_train.groupby(['station', 'season'])
    ]

    print(f"\n--- 3. Chay LOYO Toi uu nguong (Combined Range-F1 & Day-FBI, {len(grouped_tasks)} nhom) ---")
    parallel_results = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(optimize_single_station_season)(st, se, recs, yrs) for st, se, recs, yrs in grouped_tasks
    )

    flat_thresholds = [item for sublist in parallel_results for item in sublist]
    df_thresholds = pd.DataFrame(flat_thresholds)
    df_thresholds.to_excel(OUTPUT_EXCEL_THRESHOLDS, index=False)
    print(f"[OK] Da luu nguong toi uu: {OUTPUT_EXCEL_THRESHOLDS}")

    threshold_dict = {
        (r['Tram'], r['Mua'], r['Lead_Time']): r['Optimal_Threshold']
        for _, r in df_thresholds.iterrows()
    }

    print("\n--- 4. Danh gia Train & Test (Range-F1, Day-FBI, Combined) ---")
    df_train_eval = evaluate_dataset_global(df_train, threshold_dict)
    df_test_eval = evaluate_dataset_global(df_test, threshold_dict)

    with pd.ExcelWriter(OUTPUT_EXCEL_EVAL, engine='openpyxl') as writer:
        df_train_eval.to_excel(writer, sheet_name='Train', index=False)
        df_test_eval.to_excel(writer, sheet_name='Test', index=False)

    print(f"[OK] Da xuat file danh gia: {OUTPUT_EXCEL_EVAL}")
    print("\n=== HOAN TAT TOAN BO TIEN TRINH ===")

    return df_thresholds, df_train_eval, df_test_eval


if __name__ == "__main__":
    main()
    
import os
import glob
import re
import multiprocessing
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns

# ==============================================================================
# CAU HINH DUONG DAN & THAM SO (BAN NHI PHAN)
# ==============================================================================
# Thu muc chua Pred_Prob_Station_YYYY-MM-DD.xlsx (P(nang nong) tu predict_Tx_GP_binary.py)
PRED_FOLDER             = './EC_Interp_Original_Y'
PRED_FILE_PATTERN       = "Pred_Station_*.xlsx"
Y_FOLDER                = '../y_binary'                 # Thu muc chua y_YYYY-MM-DD.xlsx (nhan 0/1)
THRESHOLD_EXCEL_FILE    = 'Best_Threshold.xlsx'  # File nguong tao boi optimize_threshold_binary.py

TRAIN_VAL_YEARS         = list(range(2005, 2023))      # 2005 - 2022
TEST_YEARS              = [2023, 2024]                 # 2023 - 2024

ALPHA                   = 0.5                          # He so thuong ton tai dot
DEFAULT_THRESHOLD       = 35                          # Nguong du phong neu thieu trong file nguong

# Do "sac" cua phat FBI (giong pipeline chon nguong): gamma=1.0 la phat nhe (F1
# va FBI vai tro ngang nhau qua trung binh dieu hoa); gamma>1.0 van doi xung
# nhung phat NANG HON khi FBI lech xa 1. Dat trung voi gia tri da dung luc chon
# nguong de bao cao nhat quan.
GAMMA_FBI               = 2.0

OUTPUT_EXCEL_EVAL       = "./Metrics_SpringSummer_Combined.xlsx"
OUTPUT_PLOT_DIR         = "./Plots_Metrics_SpringSummer/"

N_JOBS = max(1, multiprocessing.cpu_count() - 2)

LEAD_WINDOWS = ((0, 9), (10, 19), (20, 29))

# ==============================================================================
# 1. TRICH XUAT DOT NANG NONG & TINH OVERLAP CO TRONG SO VI TRI
# ==============================================================================
def extract_heatwave_events(binary_seq, min_duration=2, max_gap=1):
    n = len(binary_seq)
    if n == 0 or not np.any(binary_seq == 1):
        return ()

    filled = binary_seq.copy()
    zero_indices = np.where(filled == 0)[0]

    if len(zero_indices) > 0:
        diffs = np.diff(zero_indices)
        split_pts = np.where(diffs > 1)[0] + 1
        zero_runs = np.split(zero_indices, split_pts)

        for run in zero_runs:
            start_0, end_0 = run[0], run[-1]
            gap_len = end_0 - start_0 + 1
            if start_0 > 0 and end_0 < n - 1:
                if filled[start_0 - 1] == 1 and filled[end_0 + 1] == 1 and gap_len <= max_gap:
                    filled[start_0:end_0 + 1] = 1

    events = []
    in_event = False
    start_t = 0
    for t in range(n):
        if filled[t] == 1 and not in_event:
            in_event = True
            start_t = t
        elif filled[t] == 0 and in_event:
            in_event = False
            if (t - start_t) >= min_duration:
                events.append((start_t, t - 1))
    if in_event and (n - start_t) >= min_duration:
        events.append((start_t, n - 1))

    return tuple(events)


def compute_adaptive_weights(start_idx, end_idx):
    length = end_idx - start_idx + 1
    if start_idx == 0:
        return np.ones(length, dtype=float)
    return np.arange(length, 0, -1, dtype=float)


def calculate_weighted_overlap(event_target, list_matching_events):
    ts, te = event_target
    weights = compute_adaptive_weights(ts, te)
    total_weight = np.sum(weights)

    matched_indices = []
    for ps, pe in list_matching_events:
        inter_s = max(ts, ps)
        inter_e = min(te, pe)
        if inter_s <= inter_e:
            for day in range(inter_s, inter_e + 1):
                matched_indices.append(day - ts)

    if len(matched_indices) == 0:
        return 0.0

    matched_indices = np.unique(matched_indices)
    return np.sum(weights[matched_indices]) / total_weight


# ==============================================================================
# 1b. FBI (Frequency Bias theo NGAY) VA COMBINED SCORE (F1 + FBI vai tro ngang nhau)
# ==============================================================================
def fbi_to_score(fbi):
    """
    fbi_score = min(FBI, 1/FBI) trong (0, 1]:
        FBI = 1 (dung luong)        -> 1.0
        FBI = 2 hoac 0.5 (lech x2)  -> 0.5
    Doi xung ca 2 huong du-bao / thieu-bao.
    """
    if np.isnan(fbi):
        return np.nan
    if np.isinf(fbi) or fbi <= 0:
        return 0.0
    return min(fbi, 1.0 / fbi)


def combined_f1_fbi_score(f1, fbi, gamma_fbi=GAMMA_FBI):
    """
    Trung binh dieu hoa giua Range-F1 va FBI_score (da nang luy thua gamma_fbi)
    -> F1 va FBI co VAI TRO NGANG NHAU trong cong thuc, gamma_fbi dieu chinh do
    "sac" cua phat khi FBI lech xa 1.
    """
    fbi_score = fbi_to_score(fbi)
    if not np.isnan(fbi_score):
        fbi_score = fbi_score ** gamma_fbi

    if np.isnan(f1) and np.isnan(fbi_score):
        return np.nan
    if np.isnan(f1):
        return fbi_score
    if np.isnan(fbi_score):
        return f1
    if (f1 + fbi_score) <= 0:
        return 0.0
    return (2 * f1 * fbi_score) / (f1 + fbi_score + 1e-7)


# ==============================================================================
# 2. TINH METRICS EVENT-LEVEL + FBI CHO 1 TRAM TREN TOAN BO CHUOI XUAN - HE
# ==============================================================================
def compute_station_combined_metrics(station_records, threshold_dict, alpha=ALPHA, gamma_fbi=GAMMA_FBI):
    """
    station_records: Toan bo danh sach mau cua 1 tram (ca mua Xuan va He gom chung)
    threshold_dict : Dictionary tra cuu nguong {(station, season, lead_name): threshold}
                     (nguong ap dung len P(nang nong) trong [0, 1])

    Tra ve, cho moi lead:
        Recall, Precision, F1   : Range-based (event), nhu ban goc
        Day_FBI                 : Frequency Bias theo NGAY, CLIP theo cua so lead
        FBI_Score_gamma         : fbi_to_score(Day_FBI) ** gamma_fbi
        Combined_Score          : trung binh dieu hoa(F1, FBI_Score_gamma)
    """
    metrics = {}
    station = station_records[0]['station']

    for lead_idx in [1, 2, 3]:
        lead_name = f'Lead_{lead_idx}'
        w_start, w_end = LEAD_WINDOWS[lead_idx - 1]

        rec_scores = []
        prec_scores = []
        n_te = 0
        n_pe = 0
        total_true_days = 0
        total_pred_days = 0

        for r in station_records:
            season = r['season']
            th = threshold_dict.get((station, season, lead_name), DEFAULT_THRESHOLD)

            pred_bin = (r['p_seq'] >= th).astype(np.int8)
            pred_events = extract_heatwave_events(pred_bin)
            true_events = r['true_events']

            # ---- Day-FBI: dem ngay duong CLIP theo dung cua so lead ----
            total_true_days += int(r['y_seq'][w_start:w_end + 1].sum())
            total_pred_days += int(pred_bin[w_start:w_end + 1].sum())

            te_lead = [e for e in true_events if w_start <= e[0] <= w_end]
            pe_lead = [e for e in pred_events if w_start <= e[0] <= w_end]

            n_te += len(te_lead)
            n_pe += len(pe_lead)

            for te in te_lead:
                ov = calculate_weighted_overlap(te, pred_events)
                rec_scores.append(alpha + (1.0 - alpha) * ov if ov > 0 else 0.0)

            for pe in pe_lead:
                ov = calculate_weighted_overlap(pe, true_events)
                prec_scores.append(alpha + (1.0 - alpha) * ov if ov > 0 else 0.0)

        # ---- Range F1 ----
        if n_te == 0 and n_pe == 0:
            rec, prec, f1 = np.nan, np.nan, np.nan
        elif n_te == 0 and n_pe > 0:
            rec, prec, f1 = 0.0, 0.0, 0.0
        elif n_te > 0 and n_pe == 0:
            rec, prec, f1 = 0.0, 0.0, 0.0
        else:
            rec = np.mean(rec_scores) if len(rec_scores) > 0 else 0.0
            prec = np.mean(prec_scores) if len(prec_scores) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec + 1e-7) if (prec + rec) > 0 else 0.0

        # ---- Day FBI ----
        if total_true_days == 0 and total_pred_days == 0:
            fbi = np.nan
        elif total_true_days == 0:
            fbi = np.inf
        else:
            fbi = total_pred_days / total_true_days

        fbi_score_gamma = fbi_to_score(fbi)
        if not np.isnan(fbi_score_gamma):
            fbi_score_gamma = fbi_score_gamma ** gamma_fbi

        combined = combined_f1_fbi_score(f1, fbi, gamma_fbi=gamma_fbi)

        metrics[f'{lead_name}_Recall'] = rec
        metrics[f'{lead_name}_Precision'] = prec
        metrics[f'{lead_name}_F1'] = f1
        metrics[f'{lead_name}_Day_FBI'] = fbi
        metrics[f'{lead_name}_FBI_Score_gamma'] = fbi_score_gamma
        metrics[f'{lead_name}_Combined_Score'] = combined

    return metrics


def inspect_bottom_stations(df_eval, metric_col, percentile=0.15):
    valid = df_eval[['Tram', metric_col]].dropna()
    threshold = valid[metric_col].quantile(percentile)
    bottom = valid[valid[metric_col] <= threshold].sort_values(by=metric_col)
    print(bottom.to_string(index=False))


# ==============================================================================
# 3. DOC VA NAP DU LIEU
# ==============================================================================
def read_single_date_pair(pf, y_dir, target_years):
    match = re.search(r'(\d{4})-(\d{2})-\d{2}', os.path.basename(pf))
    if not match:
        return []
    year = int(match.group(1))
    month = int(match.group(2))
    date_str = match.group(0)

    if year not in target_years:
        return []
    if month in [3, 4, 5]:
        season = 'Spring'
    elif month in [6, 7, 8]:
        season = 'Summer'
    else:
        return []

    yf = os.path.join(y_dir, f"y_{date_str}.xlsx")
    if not os.path.exists(yf):
        return []

    try:
        df_p = pd.read_excel(pf)
        df_y = pd.read_excel(yf)
    except Exception:
        return []

    stations = df_p['Tram'].values
    p_vals = df_p.iloc[:, 1:31].values.astype(np.float32)   # P(nang nong) in [0, 1]
    y_vals = df_y.iloc[:, 1:31].values.astype(np.int8)      # nhan 0/1

    records = []
    for s_idx, st in enumerate(stations):
        y_seq = y_vals[s_idx]
        t_events = extract_heatwave_events(y_seq)
        records.append({
            'station': st,
            'season': season,
            'year': year,
            'date': date_str,
            'p_seq': p_vals[s_idx],
            'y_seq': y_seq,
            'true_events': t_events
        })
    return records


def load_full_dataset(pred_dir, y_dir, target_years):
    p_files = sorted(glob.glob(os.path.join(pred_dir, PRED_FILE_PATTERN)))
    if len(p_files) == 0:
        return pd.DataFrame()
    nested = Parallel(n_jobs=N_JOBS, batch_size=32)(
        delayed(read_single_date_pair)(pf, y_dir, target_years) for pf in p_files
    )
    flat = [item for sublist in nested for item in sublist]
    return pd.DataFrame(flat)


# ==============================================================================
# 4. TONG HOP VA DANH GIA GOP XUAN - HE CHO TUNG TRAM
# ==============================================================================
def evaluate_combined_spring_summer(df_data, threshold_dict):
    eval_rows = []
    stations = sorted(df_data['station'].unique())

    for st in stations:
        st_data = df_data[df_data['station'] == st].to_dict('records')
        st_metrics = compute_station_combined_metrics(st_data, threshold_dict)

        row = {'Tram': st}
        for lead_idx in [1, 2, 3]:
            lead_name = f'Lead_{lead_idx}'
            row[f'{lead_name}_Recall']          = st_metrics[f'{lead_name}_Recall']
            row[f'{lead_name}_Precision']       = st_metrics[f'{lead_name}_Precision']
            row[f'{lead_name}_F1']              = st_metrics[f'{lead_name}_F1']
            row[f'{lead_name}_Day_FBI']         = st_metrics[f'{lead_name}_Day_FBI']
            row[f'{lead_name}_FBI_Score_gamma'] = st_metrics[f'{lead_name}_FBI_Score_gamma']
            row[f'{lead_name}_Combined_Score']  = st_metrics[f'{lead_name}_Combined_Score']

        eval_rows.append(row)

    return pd.DataFrame(eval_rows)


# ==============================================================================
# 5. XUAT FILE EXCEL VOI 6 COT x 3 LEAD (THEM DAY_FBI, FBI_SCORE, COMBINED_SCORE)
# ==============================================================================
# Thu tu & nhan hien thi cho 6 chi so trong moi lead
METRIC_SUFFIXES = ['Recall', 'Precision', 'F1', 'Day_FBI', 'FBI_Score_gamma', 'Combined_Score']
METRIC_LABELS   = ['Range Recall', 'Range Precision', 'Range F1',
                    'Day FBI', f'FBI Score (y={GAMMA_FBI})', 'Combined Score']
N_METRICS_PER_LEAD = len(METRIC_SUFFIXES)  # = 6


def _fmt_cell_value(val):
    """Chuyen mot gia tri metric (co the NaN/Inf) thanh gia tri hien thi trong Excel."""
    if val is None:
        return "-"
    if isinstance(val, (int, float, np.floating)):
        if np.isnan(val):
            return "No Events"
        if np.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        return round(float(val), 4)
    return val


def _safe_mean(series):
    """Trung binh, bo qua NaN va +-Inf (vd Day_FBI khi khong co ngay that nao)."""
    vals = pd.to_numeric(series, errors='coerce').values.astype(float)
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if len(vals) > 0 else np.nan


def export_lead_grouped_excel(df_dict, output_file):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    navy_header  = "1F4E78"
    ice_header   = "D9E1F2"
    border_color = "D9D9D9"

    font_title   = Font(name="Calibri", size=14, bold=True, color="1F4E78")
    font_sub     = Font(name="Calibri", size=10, italic=True, color="595959")
    font_sec     = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_sub_sec = Font(name="Calibri", size=10, bold=True, color="1F4E78")
    font_data    = Font(name="Calibri", size=10)
    font_bold    = Font(name="Calibri", size=10, bold=True)

    fill_sec     = PatternFill(start_color=navy_header, end_color=navy_header, fill_type="solid")
    fill_sub_sec = PatternFill(start_color=ice_header, end_color=ice_header, fill_type="solid")
    fill_zebra   = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")

    thin_border = Border(
        left=Side(style='thin', color=border_color),
        right=Side(style='thin', color=border_color),
        top=Side(style='thin', color=border_color),
        bottom=Side(style='thin', color=border_color)
    )

    # 3 lead x N_METRICS_PER_LEAD cot moi lead, bat dau tu cot 2 (cot 1 la Ten Tram)
    lead_titles = []
    c0 = 2
    for lead_idx in [1, 2, 3]:
        lead_titles.append((f"Lead {lead_idx} ({(lead_idx-1)*10+1} - {lead_idx*10} ngay)",
                             c0, c0 + N_METRICS_PER_LEAD - 1))
        c0 += N_METRICS_PER_LEAD
    total_cols = 1 + 3 * N_METRICS_PER_LEAD   # 1 (Tram) + 18 = 19

    for sheet_name, df in df_dict.items():
        ws = wb.create_sheet(title=sheet_name)
        ws.views.sheetView[0].showGridLines = True

        ws.cell(row=1, column=1,
                value=f"BANG DANH GIA EVENT-BASED F1 + FBI (XUAN - HE GOM CHUNG) - MODEL NHI PHAN - TAP {sheet_name.upper()}").font = font_title
        ws.cell(row=2, column=1,
                value=f"Thoi ky: Thang 3 - Thang 8 | alpha = {ALPHA} | gamma_FBI = {GAMMA_FBI} | "
                      f"Nguong tren P(nang nong) | FBI theo ngay, clip theo cua so lead").font = font_sub

        # Header Tram
        ws.merge_cells(start_row=4, start_column=1, end_row=5, end_column=1)
        c_tram = ws.cell(row=4, column=1, value="Ten Tram")
        c_tram.font = font_sec
        c_tram.fill = fill_sec
        c_tram.alignment = Alignment(horizontal="center", vertical="center")

        # Header cac cum Lead Time
        for lt_title, start_c, end_c in lead_titles:
            ws.merge_cells(start_row=4, start_column=start_c, end_row=4, end_column=end_c)
            cell = ws.cell(row=4, column=start_c, value=lt_title)
            cell.font = font_sec
            cell.fill = fill_sec
            cell.alignment = Alignment(horizontal="center", vertical="center")

            for idx_sh, sh_name in enumerate(METRIC_LABELS):
                sub_cell = ws.cell(row=5, column=start_c + idx_sh, value=sh_name)
                sub_cell.font = font_sub_sec
                sub_cell.fill = fill_sub_sec
                sub_cell.alignment = Alignment(horizontal="center", vertical="center")

        for r in [4, 5]:
            for c in range(1, total_cols + 1):
                ws.cell(row=r, column=c).border = thin_border

        # Du lieu tung tram
        row_start = 6
        for idx, rdata in df.iterrows():
            curr_row = row_start + idx
            ws.cell(row=curr_row, column=1, value=rdata['Tram']).alignment = Alignment(horizontal="left", vertical="center")

            col_i = 2
            for lead_idx in [1, 2, 3]:
                l_name = f'Lead_{lead_idx}'
                for suffix in METRIC_SUFFIXES:
                    raw_val = rdata[f'{l_name}_{suffix}']
                    disp = _fmt_cell_value(raw_val)
                    cell = ws.cell(row=curr_row, column=col_i, value=disp)
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                    if isinstance(disp, (int, float)):
                        cell.number_format = "0.0000"
                    col_i += 1

            is_even = (idx % 2 == 1)
            for c in range(1, total_cols + 1):
                cell = ws.cell(row=curr_row, column=c)
                cell.font = font_data
                cell.border = thin_border
                if is_even:
                    cell.fill = fill_zebra

        # Dong trung binh (bo qua NaN/Inf khi tinh trung binh)
        avg_row = row_start + len(df)
        c_avg = ws.cell(row=avg_row, column=1, value="Trung binh toan bo tram")
        c_avg.font = font_bold
        c_avg.fill = fill_sub_sec
        c_avg.alignment = Alignment(horizontal="left", vertical="center")

        col_i = 2
        for lead_idx in [1, 2, 3]:
            l_name = f'Lead_{lead_idx}'
            for suffix in METRIC_SUFFIXES:
                mean_val = _safe_mean(df[f'{l_name}_{suffix}'])
                disp = _fmt_cell_value(mean_val)
                cell = ws.cell(row=avg_row, column=col_i, value=disp)
                cell.font = font_bold
                cell.fill = fill_sub_sec
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if isinstance(disp, (int, float)):
                    cell.number_format = "0.0000"
                col_i += 1

        for c in range(1, total_cols + 1):
            ws.cell(row=avg_row, column=c).border = thin_border

        # Can chinh kich thuoc cot
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                if cell.row > 3 and cell.value:
                    max_len = max(max_len, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = max(max_len + 3, 14)
        ws.column_dimensions['A'].width = 24

    wb.save(output_file)
    print(f"[OK] Da xuat file Excel thanh cong: {output_file}")


# ==============================================================================
# 6. VE BIEU DO BOXPLOT
# ==============================================================================
def plot_metrics_boxplots(df_dict, output_dir=OUTPUT_PLOT_DIR):
    """Boxplot cho Recall / Precision / F1 (nhu ban goc)."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)

    metrics_info = [
        ('Recall', 'Range Recall', '#2B5B84'),
        ('Precision', 'Range Precision', '#2A9D8F'),
        ('F1', 'Range F1-Score', '#E76F51')
    ]

    for period_name, df in df_dict.items():
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
        fig.suptitle(f'Phan bo Chi so Event-level (Xuan - He gom chung, model nhi phan) theo Lead Times - Tap {period_name}',
                     fontsize=14, fontweight='bold', y=1.03)

        for ax_idx, (m_key, m_title, color) in enumerate(metrics_info):
            ax = axes[ax_idx]
            data_plot = pd.DataFrame({
                'Lead 1\n(1-10d)': df[f'Lead_1_{m_key}'],
                'Lead 2\n(11-20d)': df[f'Lead_2_{m_key}'],
                'Lead 3\n(21-30d)': df[f'Lead_3_{m_key}']
            })
            sns.boxplot(
                data=data_plot, ax=ax, color=color, width=0.45,
                showmeans=True,
                meanprops={"marker": "o", "markerfacecolor": "red", "markeredgecolor": "black", "markersize": "6"}
            )
            ax.set_title(m_title, fontsize=12, fontweight='bold')
            ax.set_ylabel('Gia tri Diem so (0.0 - 1.0)' if ax_idx == 0 else '', fontsize=11)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(axis='y', linestyle='--', alpha=0.7)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f'Boxplot_Event_Metrics_{period_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OK] Da luu bieu do Boxplot: {save_path}")


def plot_fbi_combined_boxplots(df_dict, output_dir=OUTPUT_PLOT_DIR, gamma_fbi=GAMMA_FBI):
    """
    Boxplot cho Day_FBI, FBI_Score (gamma) va Combined_Score - tuong tu
    plot_metrics_boxplots nhung rieng cho 3 chi so moi:
        - Day_FBI: khong gioi han [0,1], co duong tham chieu FBI=1 (dung luong)
        - FBI_Score_gamma, Combined_Score: gioi han (0,1], dung chung thang do
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)

    metrics_info = [
        ('Day_FBI', 'Day FBI (muc tieu = 1.0)', '#6A4C93', False),
        ('FBI_Score_gamma', f'FBI Score (gamma={gamma_fbi})', '#1982C4', True),
        ('Combined_Score', 'Combined Score (F1 & FBI)', '#8AC926', True),
    ]

    for period_name, df in df_dict.items():
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle(f'Phan bo Day-FBI & Combined Score (Xuan - He gom chung, model nhi phan) theo Lead Times - Tap {period_name}',
                     fontsize=14, fontweight='bold', y=1.03)

        for ax_idx, (m_key, m_title, color, bounded_01) in enumerate(metrics_info):
            ax = axes[ax_idx]

            data_plot = pd.DataFrame({
                'Lead 1\n(1-10d)': pd.to_numeric(df[f'Lead_1_{m_key}'], errors='coerce').replace([np.inf, -np.inf], np.nan),
                'Lead 2\n(11-20d)': pd.to_numeric(df[f'Lead_2_{m_key}'], errors='coerce').replace([np.inf, -np.inf], np.nan),
                'Lead 3\n(21-30d)': pd.to_numeric(df[f'Lead_3_{m_key}'], errors='coerce').replace([np.inf, -np.inf], np.nan),
            })

            sns.boxplot(
                data=data_plot, ax=ax, color=color, width=0.45,
                showmeans=True,
                meanprops={"marker": "o", "markerfacecolor": "red", "markeredgecolor": "black", "markersize": "6"}
            )

            ax.set_title(m_title, fontsize=12, fontweight='bold')
            ax.grid(axis='y', linestyle='--', alpha=0.7)

            if bounded_01:
                ax.set_ylim(-0.05, 1.05)
            else:
                # Day_FBI: ve duong tham chieu FBI = 1 (du bao dung luong)
                ax.axhline(1.0, color='red', linestyle='--', linewidth=1.2, alpha=0.8)
                ref_line = mlines.Line2D([], [], color='red', linestyle='--', label='FBI = 1 (dung luong)')
                ax.legend(handles=[ref_line], loc='upper right', fontsize=9, frameon=True)

            if ax_idx == 0:
                ax.set_ylabel('Gia tri', fontsize=11)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f'Boxplot_FBI_Combined_{period_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OK] Da luu bieu do Boxplot FBI/Combined: {save_path}")


# ==============================================================================
# 7. CHUONG TRINH CHINH
# ==============================================================================
def main():
    print("=" * 70)
    print("-> TIEN TRINH DANH GIA EVENT-BASED RANGE METRICS + FBI (XUAN - HE GOP CHUNG, NHI PHAN)")
    print("=" * 70)

    if not os.path.exists(THRESHOLD_EXCEL_FILE):
        print(f"[LOI] Khong tim thay file nguong: {THRESHOLD_EXCEL_FILE} "
              f"(chay optimize_threshold_binary.py truoc)")
        return

    print(f"-> 1. Dang tai nguong toi uu tu: {THRESHOLD_EXCEL_FILE}...")
    df_thresholds = pd.read_excel(THRESHOLD_EXCEL_FILE)
    threshold_dict = {
        (r['Tram'], r['Mua'], r['Lead_Time']): r['Optimal_Threshold']
        for _, r in df_thresholds.iterrows()
    }

    print(f"-> 2. Nap du lieu Train/Val ({min(TRAIN_VAL_YEARS)} - {max(TRAIN_VAL_YEARS)})...")
    df_train = load_full_dataset(PRED_FOLDER, Y_FOLDER, TRAIN_VAL_YEARS)
    print(f"   Tong so mau Train/Val: {len(df_train)}")

    print(f"-> 3. Nap du lieu Test ({min(TEST_YEARS)} - {max(TEST_YEARS)})...")
    df_test = load_full_dataset(PRED_FOLDER, Y_FOLDER, TEST_YEARS)
    print(f"   Tong so mau Test: {len(df_test)}")

    if len(df_train) == 0 or len(df_test) == 0:
        print(f"[LOI] Thieu du lieu (Train={len(df_train)}, Test={len(df_test)}). "
              f"Kiem tra {PRED_FOLDER} (mau {PRED_FILE_PATTERN}) va {Y_FOLDER}.")
        return

    print("-> 4. Dang tinh toan Range-F1, Day-FBI, Combined Score gop Xuan - He tren tung tram...")
    df_eval_train = evaluate_combined_spring_summer(df_train, threshold_dict)
    df_eval_test  = evaluate_combined_spring_summer(df_test, threshold_dict)

    inspect_bottom_stations(df_eval_test, 'Lead_3_F1', percentile=0.05)

    df_export = {
        'Train_Val_2005_2022': df_eval_train,
        'Test_2023_2024': df_eval_test
    }
    print("-> 5. Dang xuat file Excel chuan format (co Day_FBI, FBI_Score, Combined_Score)...")
    export_lead_grouped_excel(df_export, OUTPUT_EXCEL_EVAL)

    print("-> 6. Dang tao cac bieu do Boxplot (Recall/Precision/F1)...")
    plot_metrics_boxplots(df_export, OUTPUT_PLOT_DIR)

    print("-> 7. Dang tao cac bieu do Boxplot (Day_FBI/FBI_Score/Combined_Score)...")
    plot_fbi_combined_boxplots(df_export, OUTPUT_PLOT_DIR)

    print("\n=== HOAN TAT TOAN BO TIEN TRINH ===")


if __name__ == "__main__":
    main()
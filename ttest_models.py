"""
Kiem dinh t GHEP CAP MOT PHIA cho cac file Metrics_SpringSummer_Combined.xlsx
tu 4 thu muc mo hinh. Moi tram la mot cap (a_i, b_i); d_i = a_i - b_i.

    H0: mu_d = 0     (trung binh chenh lech Range F1 theo tram bang 0,
                      tuc mean(a) = mean(b))
    H1: mu_d > 0     (mean(a) > mean(b))          -> kiem dinh 1 phia

    d_bar = mean(d_i) ;  s_d = do lech chuan cua d_i ;  n = so tram co so lieu o CA HAI
    t  = d_bar / ( s_d / sqrt(n) )                bac tu do df = n - 1
    Bac bo H0 neu  t > t(alpha, n-1)              (alpha = 0.05, tin cay 95%)

4 phep so sanh (moi phep chay cho 3 nhom lead va tung sheet):
    1. Class      - Regression | ClimaX
    2. Class      - Regression | CNN+AFNO
    3. CNN+AFNO   - ClimaX     | Class
    4. CNN+AFNO   - ClimaX     | Regression

Cach dung:  python ttest_models.py <thu_muc_cha_chua_4_folder>
Ket qua: in ra man hinh va luu ttest_results.xlsx
"""
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ====================== CAU HINH ======================
BASE_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
FILE_NAME = "Metrics_SpringSummer_Combined.xlsx"

# (dau ra, mo hinh) -> ten thu muc.  GIA DINH: PureCNN = CNN+AFNO
FOLDERS = {
    ("Class", "CNN+AFNO"): "Model_Tx_GP_C_1-5_PureCNN",
    ("Class", "ClimaX"): "Model_Tx_GP_C_1-5_ClimaX_finetuning",
    ("Regression", "CNN+AFNO"): "Model_Tx_GP_Regression_PureCNN",
    ("Regression", "ClimaX"): "Model_Tx_GP_Regression_ClimaX_finetuning",
}
SHEETS = ["Test_2023_2024", "Train_Val_2005_2022"]
METRICS = ["Range F1"]          # co the them "Combined Score", "Range Recall", ...
ALPHA = 0.05
HOLM = False                    # True: ket luan theo p da hieu chinh Holm (tuy chon)
OUT_XLSX = "ttest_results.xlsx"

COMPARISONS = [
    ("Class - Regression | ClimaX", ("Class", "ClimaX"), ("Regression", "ClimaX")),
    ("Class - Regression | CNN+AFNO", ("Class", "CNN+AFNO"), ("Regression", "CNN+AFNO")),
    ("CNN+AFNO - ClimaX | Class", ("Class", "CNN+AFNO"), ("Class", "ClimaX")),
    ("CNN+AFNO - ClimaX | Regression", ("Regression", "CNN+AFNO"), ("Regression", "ClimaX")),
]
LEAD_LABEL = {1: "1-10 ngay", 2: "11-20 ngay", 3: "21-30 ngay"}
# ======================================================


def _norm(s):
    return unicodedata.normalize("NFC", str(s)).strip()


def read_metrics(path, sheet, metrics):
    """Doc 1 sheet -> dict {(lead, metric): Series(index=ten tram)}.
    Bo dong 'Trung binh toan bo'; 'No Events', 'Inf' -> NaN."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    if _norm(raw.iloc[3, 0]) != "Ten Tram":
        raise ValueError(f"{path} / {sheet}: khong thay tieu de 'Ten Tram' o A4")
    lead_cols = [c for c in range(1, raw.shape[1]) if pd.notna(raw.iloc[3, c])]
    body = raw.iloc[5:].copy()
    body = body[body[0].notna()]
    body = body[~body[0].map(_norm).str.lower().str.startswith("trung b")]
    names = body[0].map(_norm)
    if not names.is_unique:
        raise ValueError(f"{path} / {sheet}: ten tram bi trung")
    out = {}
    for k, c0 in enumerate(lead_cols, start=1):
        for j in range(6):
            col = c0 + j
            m = _norm(raw.iloc[4, col])
            if m in metrics:
                vals = pd.to_numeric(body[col], errors="coerce")
                vals = vals.replace([np.inf, -np.inf], np.nan)
                out[(k, m)] = pd.Series(vals.values, index=names.values)
    return out


def paired_t_one_sided(a, b, alpha=ALPHA):
    """t-test ghep cap, 1 phia. H0: mu_d = 0 ; H1: mu_d > 0 (d = a - b theo tram).
    So sanh t voi t(alpha, n-1). Chi dung cac tram co so lieu o CA HAI."""
    both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    n = len(both)
    d = both["a"] - both["b"]
    res = {"n": n, "mean_a": both["a"].mean() if n else np.nan,
           "mean_b": both["b"].mean() if n else np.nan,
           "d_bar": d.mean() if n else np.nan, "s_d": np.nan,
           "df": n - 1, "t": np.nan, "t_crit": np.nan, "p": np.nan}
    if n >= 3:
        s_d = d.std(ddof=1)
        res["s_d"] = float(s_d)
        if s_d > 0:
            t = res["d_bar"] / (s_d / np.sqrt(n))
            res["t"] = float(t)
            res["t_crit"] = float(stats.t.ppf(1 - alpha, n - 1))
            res["p"] = float(stats.t.sf(t, n - 1))
    return res


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def main():
    blocks = []
    concl = "Ket luan (alpha=%.2f, 1 phia)" % ALPHA
    for sheet in SHEETS:
        data = {}
        for key, folder in FOLDERS.items():
            path = BASE_DIR / folder / FILE_NAME
            if not path.exists():
                raise FileNotFoundError(path)
            data[key] = read_metrics(path, sheet, METRICS)
        rows = []
        for label, ka, kb in COMPARISONS:
            for metric in METRICS:
                for lead in (1, 2, 3):
                    r = paired_t_one_sided(data[ka][(lead, metric)], data[kb][(lead, metric)])
                    rows.append({"Sheet": sheet, "So sanh (a - b)": label,
                                 "Chi so": metric, "Lead": LEAD_LABEL[lead], **r})
        blk = pd.DataFrame(rows)
        if HOLM:
            blk["p_Holm"] = holm_adjust(blk["p"].values)
            reject = blk["p_Holm"] < ALPHA
        else:
            reject = blk["t"] > blk["t_crit"]          # t > t(alpha, n-1)
        blk[concl] = np.where(reject, "Bac bo H0: a > b", "Khong bac bo H0")
        blk.loc[blk["t"].isna(), concl] = "Khong tinh duoc"
        blocks.append(blk)

    res = pd.concat(blocks, ignore_index=True)
    res = res.rename(columns={"mean_a": "TB a", "mean_b": "TB b", "d_bar": "d_bar (TB a-b)",
                              "t_crit": "t(alpha, n-1)", "p": "p (1 phia)"})
    pd.set_option("display.width", 260, "display.max_columns", 30)
    print(res.round(4).to_string(index=False))

    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        res.to_excel(xw, index=False, sheet_name="ttest")
        ws = xw.sheets["ttest"]
        for row in ws.iter_rows():
            for c in row:
                c.font = Font(name="Arial", size=10, bold=(c.row == 1))
        for i, col in enumerate(res.columns, start=1):
            width = max(len(str(col)), *(len(str(v)) for v in res[col].head(50))) + 2
            ws.column_dimensions[get_column_letter(i)].width = min(width, 36)
    print(f"\nDa luu: {OUT_XLSX}")


if __name__ == "__main__":
    main()

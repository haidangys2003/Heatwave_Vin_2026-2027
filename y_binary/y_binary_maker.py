import os
import glob
import pandas as pd
import numpy as np
INPUT_DIR = '../y_5classes'
OUTPUT_DIR = './'
FILE_PATTERN = 'y_*.xlsx'

os.makedirs(OUTPUT_DIR, exist_ok=True)

def map_to_binary(val):

    if pd.isna(val) or val == -1:
        return val
    return 1 if val in [3, 4, 5] else 0

def process_file(file_path, output_dir):
    
    df = pd.read_excel(file_path)
    
    station_col = df.columns[0]
    date_cols = df.columns[1:]

    df_binary = df.copy()

    for col in date_cols:

        valid_mask = df[col].notna() & (df[col] != -1)
        
        # 1, 2 -> 0; 3, 4, 5 -> 1
        df_binary.loc[valid_mask, col] = np.where(df.loc[valid_mask, col].isin([3, 4, 5]), 1, 0)

        if not df_binary[col].isna().any() and not (df_binary[col] == -1).any():
            df_binary[col] = df_binary[col].astype(int)


    filename = os.path.basename(file_path)
    out_path = os.path.join(output_dir, filename)
    df_binary.to_excel(out_path, index=False)

files = sorted(glob.glob(os.path.join(INPUT_DIR, FILE_PATTERN)))
print(f"Co file '{INPUT_DIR}'...")

for i, fpath in enumerate(files, 1):
    process_file(fpath, OUTPUT_DIR)
    if i % 100 == 0 or i == len(files):
        print(f"-> Xong: {i}/{len(files)} files...")

print(f"Ok: {OUTPUT_DIR}")

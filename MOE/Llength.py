import pandas as pd

# Load your data
df = pd.read_parquet(r"D:\PROJECT_PIMPI\MOE\DATA\train.parquet")
import pandas as pd

# 1. Find the REAL max SMILES length
real_max_smiles = int(df["normalized_smiles"].str.len().max())
safe_max_smiles = int(df["normalized_smiles"].str.len().quantile(0.99))

# 2. Find the REAL max peaks (using the ms2_mzs column)
real_max_peaks = int(df["ms2_mzs"].apply(len).max())
safe_max_peaks = int(df["ms2_mzs"].apply(len).quantile(0.99))

print(f"Real Max SMILES Length: {real_max_smiles}")
print(f"Safe Max SMILES Length (99th percentile): {safe_max_smiles}")
print("-" * 40)
print(f"Real Max Peaks: {real_max_peaks}")
print(f"Safe Max Peaks (99th percentile): {safe_max_peaks}")
#print(df.columns.tolist())
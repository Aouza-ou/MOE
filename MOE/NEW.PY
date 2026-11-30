import numpy as np
import pyarrow.parquet as pq

# Path to your massive dataset
parquet_path = r"D:\PROJECT_PIMPI\MOE\DATA\train.parquet"

print("Opening Parquet file and scanning schema...")
parquet_file = pq.ParquetFile(parquet_path)

print(f"Scanning dataset row groups natively to save RAM...")
print(f"Total row groups to process: {parquet_file.num_row_groups}")

# Lists to hold lengths and peak counts
smiles_lengths = []
peak_counts = []

# Loop over the native row groups of the file to save memory
for i in range(parquet_file.num_row_groups):
    # Read just the two specific columns we need from one specific row group
    table = parquet_file.read_row_group(i, columns=["normalized_smiles", "num_peaks"])
    
    # --- SMILES LENGTH ---
    smiles_series = table.column("normalized_smiles").to_pandas()
    chunk_smiles_lengths = smiles_series.str.len().dropna().tolist()
    smiles_lengths.extend(chunk_smiles_lengths)
    
    # --- PEAK COUNT ---
    # Since 'num_peaks' is already an integer column, we just read it directly!
    # No need to apply len() to a list. This is incredibly fast.
    peaks_series = table.column("num_peaks").to_pandas()
    chunk_peak_counts = peaks_series.dropna().tolist()
    peak_counts.extend(chunk_peak_counts)

# ==========================================
# 1. COMPUTE SMILES PERCENTILES
# ==========================================
p95_smiles = int(np.percentile(smiles_lengths, 95))
p99_smiles = int(np.percentile(smiles_lengths, 99))
max_smiles = max(smiles_lengths)

# Round up to the nearest multiple of 32 for optimal GPU memory alignment
recommended_smiles = p95_smiles if p95_smiles % 32 == 0 else ((p95_smiles // 32) + 1) * 32

print("\n=== SMILES Length Analysis ===")
print(f"95% of your molecules are shorter than: {p95_smiles} characters")
print(f"99% of your molecules are shorter than: {p99_smiles} characters")
print(f"The absolute longest molecule is:       {max_smiles} characters")
print(f"💡 Recommended MAX_SMILES_LEN:          {recommended_smiles} (rounded to nearest 32)")

# ==========================================
# 2. COMPUTE PEAK COUNT PERCENTILES
# ==========================================
p95_peaks = int(np.percentile(peak_counts, 95))
p99_peaks = int(np.percentile(peak_counts, 99))
max_peaks_val = max(peak_counts)

# Round up to the nearest multiple of 32 for optimal GPU memory alignment
recommended_peaks = p95_peaks if p95_peaks % 32 == 0 else ((p95_peaks // 32) + 1) * 32

print("\n=== Peak Count Analysis ===")
print(f"95% of your spectra have fewer than:    {p95_peaks} peaks")
print(f"99% of your spectra have fewer than:    {p99_peaks} peaks")
print(f"The absolute maximum peaks in one row:  {max_peaks_val} peaks")
print(f"💡 Recommended MAX_PEAKS:               {recommended_peaks} (rounded to nearest 32)")
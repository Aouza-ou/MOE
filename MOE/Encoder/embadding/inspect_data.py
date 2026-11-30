import pandas as pd
import numpy as np
import pyarrow.parquet as pq

file_path = r"D:\PROJECT_PIMPI\MOE\DATA\train.parquet"

# 1. Use pyarrow to read the schema instantly (takes 0 seconds)
print("=== COLUMN NAMES & DATA TYPES ===")
parquet_file = pq.ParquetFile(file_path)
print(parquet_file.schema)

# 2. Open the file and read ONLY the columns you actually need
# Replace 'normalized_smiles' if your SMILES column is named differently
smiles_column_name = "normalized_smiles"
print(f"\nAnalyzing length distribution from '{smiles_column_name}' column...")

# We use pyarrow directly to read just one column to keep memory usage low
table = parquet_file.read(columns=[smiles_column_name])
df_lengths = table.to_pandas()

# Calculate length of text strings
df_lengths['char_length'] = df_lengths[smiles_column_name].str.len()

# 3. Calculate key statistics for your model configuration
max_len = df_lengths['char_length'].max()
min_len = df_lengths['char_length'].min()
mean_len = df_lengths['char_length'].mean()
median_len = df_lengths['char_length'].median()

# Find the 99th percentile
p99_len = int(np.percentile(df_lengths['char_length'], 99))

print("\n=== SMILES LENGTH STATISTICS ===")
print(f"Shortest SMILES: {min_len} characters")
print(f"Average SMILES Length: {mean_len:.1f} characters")
print(f"Median SMILES Length: {median_len} characters")
print(f"99% of molecules are shorter than: {p99_len} characters 🌟 (Use this for padding!)")
print(f"Absolute Longest SMILES: {max_len} characters ⚠️")

outliers = len(df_lengths[df_lengths['char_length'] > p99_len])
print(f"Number of extreme outlier rows above {p99_len} chars: {outliers:,}")


# ==============================================================================
# 4. Calculate MAX_PEAKS (Number of peaks per spectrum)
# ==============================================================================
# IMPORTANT: Change "peaks" below to the actual column name from your schema printout!
# (It might be named "ms_peaks", "spectrum", "mz_intensities", etc.)
peaks_column_name = "m/z" 
print(f"\nAnalyzing peak count distribution from '{peaks_column_name}' column...")

# Read only the peaks column to save memory
table_peaks = parquet_file.read(columns=[peaks_column_name])
df_peaks = table_peaks.to_pandas()

# Count the number of peaks in each spectrum 
# (Assuming your data is stored as a list/array of peaks per row)
df_peaks['peak_count'] = df_peaks[peaks_column_name].apply(len)

# Calculate key statistics
max_peaks = df_peaks['peak_count'].max()
min_peaks = df_peaks['peak_count'].min()
mean_peaks = df_peaks['peak_count'].mean()
median_peaks = df_peaks['peak_count'].median()
p99_peaks = int(np.percentile(df_peaks['peak_count'], 99))

print("\n=== PEAK COUNT STATISTICS ===")
print(f"Shortest Spectrum: {min_peaks} peaks")
print(f"Average Peak Count: {mean_peaks:.1f} peaks")
print(f"Median Peak Count: {median_peaks} peaks")
print(f"99% of spectra have fewer than: {p99_peaks} peaks 🌟 (Use this for max_peaks!)")
print(f"Absolute Max Peaks: {max_peaks} peaks ⚠️")
import numpy as np
import pyarrow.parquet as pq

# Path to your massive dataset
parquet_path = r"D:\PROJECT_PIMPI\MOE\DATA\train.parquet"

print("Scanning dataset row groups natively...")
lengths = []

# Open the parquet file without loading it into RAM
parquet_file = pq.ParquetFile(parquet_path)

# Loop over the native row groups of the file to save memory
for i in range(parquet_file.num_row_groups):
    # Read just a single column from one specific row group
    table = parquet_file.read_row_group(i, columns=["normalized_smiles"])
    
    # Convert just this small block to strings and compute lengths
    smiles_series = table.column("normalized_smiles").to_pandas()
    chunk_lengths = smiles_series.str.len().dropna().tolist()
    lengths.extend(chunk_lengths)

# Compute target percentiles
p95 = int(np.percentile(lengths, 95))
p99 = int(np.percentile(lengths, 99))
max_len = max(lengths)

print("\n=== SMILES Length Analysis ===")
print(f"95% of your molecules are shorter than: {p95} characters")
print(f"99% of your molecules are shorter than: {p99} characters")
print(f"The absolute longest molecule is:       {max_len} characters")

# Round up to the nearest multiple of 32 for optimal GPU memory alignment
recommended = p95 if p95 % 32 == 0 else ((p95 // 32) + 1) * 32
print(f"\n💡 Recommended MAX_SMILES_LEN for full training: {recommended}")

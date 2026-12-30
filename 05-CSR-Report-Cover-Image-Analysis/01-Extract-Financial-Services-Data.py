import pyreadr
import pandas as pd

# Path to your RDS file
rds_path = r"D:\CSR_Coverpages_Extracted\Actualpdflist.rds"

# Load the RDS file
result = pyreadr.read_r(rds_path)  # returns a dict
df = next(iter(result.values()))   # convert to pandas DataFrame

# Check columns
print("Columns in the dataset:", df.columns)

# Filter criteria
filtered = df[
    (df['Sector'].isin(['Financial Services']))   # Sector filter
]

print(f"Total reports after filtering: {len(filtered)}")

# Optional: preview first 5 rows
print(filtered.head())

# Save filtered data to CSV
output_csv_path = r"D:\CSR_Coverpages_Extracted\Financial services.csv"
filtered.to_csv(output_csv_path, index=False)

print(f"Filtered data saved to: {output_csv_path}")

import os
import pandas as pd

# -----------------------------
# Paths
# -----------------------------
csv_path = r"D:\CSR_Coverpages_Extracted\Financial services.csv"
jpeg_folder = r"D:\CSR_Coverpages_Extracted\Cover pages jpeg"
output_csv = r"D:\CSR_Coverpages_Extracted\Financial_services_master.csv"

# -----------------------------
# Load CSV
# -----------------------------
df = pd.read_csv(csv_path)

# -----------------------------
# Get available JPEG filenames
# -----------------------------
available_images = {
    os.path.splitext(f)[0]
    for f in os.listdir(jpeg_folder)
    if f.lower().endswith(".jpg")
}

# -----------------------------
# Keep only rows with JPEG images
# -----------------------------
df = df[df["file"].isin(available_images)].copy()

# -----------------------------
# Add new columns for analysis
# -----------------------------
df["dominant_color"] = None
df["text_density"] = None
df["whitespace"] = None
df["visual_complexity"] = None
df["cluster"] = None

# -----------------------------
# Add image path column
# -----------------------------
df["image_path"] = jpeg_folder + "\\" + df["file"] + ".jpg"

# -----------------------------
# Save cleaned master dataset
# -----------------------------
df.to_csv(output_csv, index=False)

# -----------------------------
# Print summary
# -----------------------------
print("Total usable images:", len(df))
print("Master dataset saved to:", output_csv)

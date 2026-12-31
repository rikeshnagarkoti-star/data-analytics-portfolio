import pandas as pd
import os
import shutil

# Folder that contains the downloaded CSR report PDFs (change to your own path)
onedrive_folder = r"path\to\pdf_converted"
csv_file = r"D:\CSR_Coverpages_Extracted\Financial services.csv"
destination_folder = r"D:\CSR_Coverpages_Extracted\Financial Data"

os.makedirs(destination_folder, exist_ok=True)

df = pd.read_csv(csv_file)
file_names = df['file'].astype(str) + '.pdf'

all_files = set(os.listdir(onedrive_folder))
copied_count = 0
skipped_files = []

for file_name in file_names:
    if file_name in all_files:
        src_path = os.path.join(onedrive_folder, file_name)
        dest_path = os.path.join(destination_folder, file_name)
        try:
            with open(src_path, 'rb'):  # force OneDrive to access the file
                pass
            shutil.copy2(src_path, dest_path)
            copied_count += 1
        except OSError:
            skipped_files.append(file_name)
    else:
        skipped_files.append(file_name)

print(f"Copied {copied_count} files to {destination_folder}")
if skipped_files:
    print("Skipped files (not downloaded locally):")
    print(skipped_files)
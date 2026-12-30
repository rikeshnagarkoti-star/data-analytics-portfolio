import os
import pandas as pd

csv_path = r"D:\CSR_Coverpages_Extracted\financial_services_white2.csv"
image_folder = r"D:\CSR_Coverpages_Extracted\Cover pages jpeg"

df = pd.read_csv(csv_path)

for i, row in df.iterrows():

    number = f"{i+1:03d}"

    old_image_path = row["image_path"]
    old_image_name = os.path.basename(old_image_path)

    new_image_name = f"{number}{old_image_name}"
    new_image_path = os.path.join(image_folder, new_image_name)

    # rename actual image
    if os.path.exists(old_image_path):
        os.rename(old_image_path, new_image_path)

    # update csv image path
    df.at[i, "image_path"] = new_image_path

    # update file column
    if "file" in df.columns:
        old_file = row["file"]
        df.at[i, "file"] = f"{number}{old_file}"

# save new csv
new_csv = r"D:\CSR_Coverpages_Extracted\financial_services_white3.csv"
df.to_csv(new_csv, index=False)

print("Finished. New CSV saved.")

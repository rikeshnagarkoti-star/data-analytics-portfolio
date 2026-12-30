import fitz  # PyMuPDF
import os

# --- PATHS ---
source_folder = r"D:\CSR_Coverpages_Extracted\Financial Data"
destination_folder = r"D:\CSR_Coverpages_Extracted\Cover pages"

# Create destination folder if it doesn't exist
os.makedirs(destination_folder, exist_ok=True)

# --- PROCESS EACH PDF ---
pdf_files = [f for f in os.listdir(
    source_folder) if f.lower().endswith('.pdf')]
extracted_count = 0
skipped_files = []

for pdf_file in pdf_files:
    src_path = os.path.join(source_folder, pdf_file)

    # Name of the JPEG file (same as PDF but .jpg)
    base_name = os.path.splitext(pdf_file)[0]
    dest_path = os.path.join(destination_folder, f"{base_name}.jpg")

    try:
        doc = fitz.open(src_path)
        page = doc[0]  # first page
        pix = page.get_pixmap()  # render page to image
        pix.save(dest_path)  # save as JPEG
        doc.close()
        extracted_count += 1
    except Exception as e:
        skipped_files.append((pdf_file, str(e)))

print(
    f"Extracted first page from {extracted_count} PDFs to {destination_folder}")
if skipped_files:
    print(f"Skipped {len(skipped_files)} files due to errors:")
    for f, err in skipped_files:
        print(f"{f}: {err}")

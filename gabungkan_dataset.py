import pandas as pd
import glob
import os

folder = "dataset"
semua_data = []

for file in glob.glob(os.path.join(folder, "*.xlsx")):
    df = pd.read_excel(file)

    nama_file = os.path.basename(file)

    if "turnbackhoax" in nama_file.lower():
        kolom_teks = "Narasi"
    else:
        kolom_teks = "text_new"

    data = pd.DataFrame({
        "teks": df[kolom_teks],
        "hoax": df["hoax"],
        "sumber": nama_file
    })

    semua_data.append(data)

gabungan = pd.concat(semua_data, ignore_index=True)

# Membersihkan teks kosong
gabungan["teks"] = gabungan["teks"].fillna("").astype(str).str.strip()
gabungan = gabungan[gabungan["teks"] != ""]

# Menyimpan dataset gabungan
gabungan.to_csv(
    "dataset_gabungan.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=== HASIL PENGGABUNGAN DATASET ===")
print("Total data:", len(gabungan))

print("\nDistribusi label:")
print(gabungan["hoax"].value_counts())

print("\nDistribusi sumber dan label:")
print(pd.crosstab(gabungan["sumber"], gabungan["hoax"]))

print("\nJumlah teks duplikat:")
print(gabungan["teks"].duplicated().sum())

print("\nContoh data:")
print(gabungan[["teks", "hoax"]].head(3).to_string(index=False))

print("\nDataset berhasil disimpan sebagai dataset_gabungan.csv")

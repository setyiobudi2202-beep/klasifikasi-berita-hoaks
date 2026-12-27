import pandas as pd
import glob
import os

folder = "dataset"

for file in glob.glob(os.path.join(folder, "*.xlsx")):
    df = pd.read_excel(file)

    print("\n===================================")
    print("NAMA FILE:", os.path.basename(file))
    print("JUMLAH DATA:", len(df))

    for kolom in ["text_new", "Clean Narasi", "Narasi", "FullText"]:
        if kolom in df.columns:
            kosong = df[kolom].isna().sum()
            terisi = df[kolom].notna().sum()

            print(f"\nKolom: {kolom}")
            print("Data kosong:", kosong)
            print("Data terisi:", terisi)

    if "text_new" in df.columns:
        teks = df["text_new"].dropna().astype(str).str.strip()
        teks = teks[teks != ""]

        print("\nDuplikat text_new (tanpa data kosong):",
              teks.duplicated().sum())

    if "Clean Narasi" in df.columns:
        print("\nContoh Clean Narasi:")
        print(df["Clean Narasi"].dropna().head(2).to_string(index=False))

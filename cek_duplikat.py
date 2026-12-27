import pandas as pd

data = pd.read_csv("dataset_gabungan.csv")

# Mengambil semua baris yang teksnya duplikat
duplikat = data[
    data["teks"].duplicated(keep=False)
].sort_values("teks")

print("=== PEMERIKSAAN DATA DUPLIKAT ===")
print("Jumlah baris duplikat:", len(duplikat))

if len(duplikat) > 0:
    print("\n=== DETAIL DUPLIKAT ===")

    for nomor, (teks, grup) in enumerate(
        duplikat.groupby("teks"), start=1
    ):
        print(f"\nDuplikat ke-{nomor}")
        print("Label:", grup["hoax"].tolist())
        print("Sumber:", grup["sumber"].tolist())
        print("Contoh teks:", teks[:200])

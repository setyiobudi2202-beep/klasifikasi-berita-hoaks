import pandas as pd

# Membaca dataset gabungan
data = pd.read_csv("dataset_gabungan.csv")

jumlah_awal = len(data)

# Menghapus spasi di awal dan akhir teks
data["teks"] = data["teks"].fillna("").astype(str).str.strip()

# Menghapus teks yang hanya berisi simbol atau tanda baca
data = data[data["teks"].str.contains(
    r"[A-Za-z0-9]", regex=True
)]

# Memeriksa teks sama tetapi memiliki label berbeda
konflik = data.groupby("teks")["hoax"].nunique()
teks_konflik = konflik[konflik > 1].index

data_konflik = data[data["teks"].isin(teks_konflik)]

# Simpan data yang labelnya bertentangan untuk diperiksa
data_konflik.to_csv(
    "data_label_konflik.csv",
    index=False,
    encoding="utf-8-sig"
)

# Keluarkan teks yang memiliki label berbeda
data = data[~data["teks"].isin(teks_konflik)]

# Hapus duplikat teks, sisakan satu data
data = data.drop_duplicates(subset="teks", keep="first")

# Simpan dataset bersih
data.to_csv(
    "dataset_bersih.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=== HASIL PEMBERSIHAN DATASET ===")
print("Data awal:", jumlah_awal)
print("Data setelah dibersihkan:", len(data))
print("Data dihapus:", jumlah_awal - len(data))
print("Teks dengan konflik label:", len(teks_konflik))

print("\nDistribusi label:")
print(data["hoax"].value_counts())

print("\nDataset berhasil disimpan: dataset_bersih.csv")

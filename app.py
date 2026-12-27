from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import glob
import os
import joblib

from sklearn.metrics.pairwise import cosine_distances

app = Flask(__name__)

# ==========================================
# 1. MEMUAT MODEL DAN TF-IDF
# ==========================================

model = joblib.load("model_knn.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

DATASET_DIR = "dataset"

# Pilihan nilai K
PILIHAN_K = [3, 5, 7]


# ==========================================
# 2. MEMBACA DATASET
# ==========================================

def load_dataset():

    files = glob.glob(
        os.path.join(DATASET_DIR, "*.xlsx")
    )

    if not files:
        raise Exception(
            "Tidak ada file Excel di folder dataset."
        )

    dataframes = []

    for file in files:
        df = pd.read_excel(file)
        dataframes.append(df)

    return pd.concat(
        dataframes,
        ignore_index=True
    )


# ==========================================
# 3. MENGUBAH LABEL DATA LATIH
# ==========================================

def get_label_data_latih():

    # KNeighborsClassifier menyimpan label
    # internal sebagai indeks kelas.

    label_internal = np.asarray(
        model._y
    ).astype(int)

    label_asli = model.classes_[label_internal]

    return label_asli


# ==========================================
# 4. HALAMAN UTAMA
# ==========================================

@app.route("/", methods=["GET", "POST"])
def index():

    berita = ""
    hasil = None
    hasil_label = None

    tfidf_terms = []
    tetangga = []
    semua_jarak = []
    voting = []

    jumlah_data_latih = 0

    # Nilai K awal
    k = 5

    # Pesan kesalahan
    error_input = None

    # ======================================
    # 5. MENERIMA INPUT PENGGUNA
    # ======================================

    if request.method == "POST":

        berita = request.form.get(
            "berita", ""
        ).strip()

        k_input = request.form.get(
            "k", "5"
        )

        try:
            k = int(k_input)

        except (ValueError, TypeError):
            k = 5

        # Memastikan K hanya 3, 5, atau 7
        if k not in PILIHAN_K:
            k = 5

        if not berita:

            error_input = (
                "Silakan masukkan teks berita terlebih dahulu."
            )

        else:

            # ==================================
            # 6. TRANSFORMASI TF-IDF
            # ==================================

            berita_tfidf = tfidf.transform(
                [berita]
            )

            feature_names = (
                tfidf.get_feature_names_out()
            )

            fitur = berita_tfidf.tocoo()

            for indeks, bobot in zip(
                fitur.col,
                fitur.data
            ):

                tfidf_terms.append({

                    "kata": feature_names[indeks],

                    "bobot": float(bobot)

                })

            # Mengurutkan bobot terbesar
            tfidf_terms.sort(
                key=lambda x: x["bobot"],
                reverse=True
            )

            # Menampilkan maksimal 30 kata
            tfidf_terms = tfidf_terms[:30]

            # ==================================
            # 7. MENGHITUNG COSINE DISTANCE
            # SELURUH DATA LATIH
            # ==================================

            jarak = cosine_distances(
                berita_tfidf,
                model._fit_X
            )[0]

            jumlah_data_latih = len(jarak)

            label_data_latih = (
                get_label_data_latih()
            )

            # Mengurutkan seluruh jarak
            # dari yang terkecil
            urutan = np.argsort(
                jarak,
                kind="stable"
            )

            for indeks in urutan:

                semua_jarak.append({

                    "id": f"DL-{indeks + 1:05d}",

                    "jarak": float(
                        jarak[indeks]
                    ),

                    "label": str(
                        label_data_latih[indeks]
                    )

                })

            # ==================================
            # 8. MEMILIH K TETANGGA TERDEKAT
            # ==================================

            if k > jumlah_data_latih:

                error_input = (
                    "Jumlah data latih tidak mencukupi "
                    "untuk nilai K yang dipilih."
                )

            else:

                jarak_terdekat, indeks_terdekat = (
                    model.kneighbors(
                        berita_tfidf,
                        n_neighbors=k,
                        return_distance=True
                    )
                )

                jarak_terdekat = (
                    jarak_terdekat[0]
                )

                indeks_terdekat = (
                    indeks_terdekat[0]
                )

                label_tetangga = (
                    label_data_latih[
                        indeks_terdekat
                    ]
                )

                # Menampilkan tetangga terdekat
                for nomor in range(k):

                    tetangga.append({

                        "urutan": nomor + 1,

                        "id": (
                            f"DL-{indeks_terdekat[nomor] + 1:05d}"
                        ),

                        "jarak": float(
                            jarak_terdekat[nomor]
                        ),

                        "label": str(
                            label_tetangga[nomor]
                        )

                    })

                # ==================================
                # 9. MENGHITUNG BOBOT VOTING
                # ==================================

                # Mengikuti mekanisme weights="distance"
                # dari model KNN.

                if np.any(jarak_terdekat == 0):

                    bobot_voting = (
                        jarak_terdekat == 0
                    ).astype(float)

                else:

                    bobot_voting = (
                        1.0 / jarak_terdekat
                    )

                total_voting = []

                for kelas in model.classes_:

                    mask = (
                        label_tetangga == kelas
                    )

                    total_bobot = float(
                        bobot_voting[mask].sum()
                    )

                    jumlah_tetangga = int(
                        np.sum(mask)
                    )

                    voting.append({

                        "kelas": str(kelas),

                        "jumlah": jumlah_tetangga,

                        "bobot": total_bobot

                    })

                    total_voting.append(
                        total_bobot
                    )

                # ==================================
                # 10. MENENTUKAN HASIL KLASIFIKASI
                # ==================================

                indeks_pemenang = int(
                    np.argmax(total_voting)
                )

                prediksi = (
                    model.classes_[indeks_pemenang]
                )

                hasil_label = int(prediksi)

                if hasil_label == 0:

                    hasil = "Bukan Hoaks"

                elif hasil_label == 1:

                    hasil = "Hoaks"

                else:

                    hasil = str(prediksi)


    # ==========================================
    # 11. MEMBACA INFORMASI DATASET
    # ==========================================

    try:

        df = load_dataset()

        total_data = len(df)

        nama_kolom = (
            df.columns.tolist()
        )

        pesan = "Dataset berhasil dibaca."

    except Exception as e:

        total_data = 0

        nama_kolom = []

        pesan = str(e)


    # ==========================================
    # 12. MENAMPILKAN HALAMAN HTML
    # ==========================================

    return render_template(

        "index.html",

        berita=berita,

        hasil=hasil,

        hasil_label=hasil_label,

        k=k,

        pilihan_k=PILIHAN_K,

        total_data=total_data,

        nama_kolom=nama_kolom,

        pesan=pesan,

        error_input=error_input,

        tfidf_terms=tfidf_terms,

        tetangga=tetangga,

        semua_jarak=semua_jarak,

        voting=voting,

        jumlah_data_latih=jumlah_data_latih

    )


# ==========================================
# 13. MENJALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )

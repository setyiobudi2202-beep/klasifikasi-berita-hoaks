
import os
import json
import numpy as np
import pandas as pd
import joblib

from scipy.sparse import csr_matrix

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. MEMBACA DATASET
# ==========================================

data = pd.read_csv("dataset_bersih.csv")

X = data["teks"].astype(str)
y = data["hoax"].astype(int)

print("Jumlah seluruh data:", len(data))

# ==========================================
# 2. MEMBAGI DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Data latih:", len(X_train))
print("Data uji:", len(X_test))

# ==========================================
# 3. TF-IDF
# ==========================================

tfidf = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Pastikan matriks CSR dan indeks terurut
X_train_tfidf = csr_matrix(X_train_tfidf)
X_train_tfidf.sort_indices()

# ==========================================
# 4. MEMBUAT MODEL KNN
# ==========================================

model = KNeighborsClassifier(
    n_neighbors=5,
    metric="cosine",
    weights="distance",
    algorithm="brute"
)

model.fit(X_train_tfidf, y_train)

# ==========================================
# 5. EVALUASI MODEL
# ==========================================

y_pred = model.predict(X_test_tfidf)

print("\n========== HASIL EVALUASI ==========")

print("Akurasi:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Bukan Hoaks", "Hoaks"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# 6. MENYIMPAN MODEL PYTHON
# ==========================================

joblib.dump(model, "model_knn.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel Python berhasil disimpan.")

# ==========================================
# 7. EKSPOR MODEL UNTUK JAVASCRIPT
# ==========================================

os.makedirs("model", exist_ok=True)

# Simpan matriks TF-IDF dalam format CSR
X_train_tfidf.data.astype(np.float32).tofile(
    "model/training-values.f32"
)

X_train_tfidf.indices.astype(np.uint16).tofile(
    "model/training-indices.u16"
)

X_train_tfidf.indptr.astype(np.uint32).tofile(
    "model/training-indptr.u32"
)

# Simpan IDF
tfidf.idf_.astype(np.float32).tofile(
    "model/idf.f32"
)

# Simpan label sesuai urutan data latih
y_train.to_numpy(dtype=np.uint8).tofile(
    "model/labels.u8"
)

# Simpan vocabulary dengan indeks fitur asli
with open("model/vocabulary.json", "w", encoding="utf-8") as file:
    vocabulary_json = {
        kata: int(indeks)
        for kata, indeks in tfidf.vocabulary_.items()
    }

    json.dump(
        vocabulary_json,
        file,
        ensure_ascii=False
    )

# ==========================================
# 8. INFORMASI EKSPOR
# ==========================================

print("\n========== EKSPOR MODEL JAVASCRIPT ==========")

print("Jumlah data latih:", X_train_tfidf.shape[0])
print("Jumlah fitur:", X_train_tfidf.shape[1])
print("Jumlah nilai TF-IDF:", X_train_tfidf.nnz)

print("\nEnam file berhasil dibuat:")

print("1. training-values.f32")
print("2. training-indices.u16")
print("3. training-indptr.u32")
print("4. idf.f32")
print("5. labels.u8")
print("6. vocabulary.json")

print("\nModel berhasil diekspor ke folder model!")

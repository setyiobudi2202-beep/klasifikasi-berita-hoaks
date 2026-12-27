import pandas as pd


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

# 1. Membaca dataset bersih
data = pd.read_csv("dataset_bersih.csv")

# 2. Memisahkan teks dan label
X = data["teks"].astype(str)
y = data["hoax"].astype(int)

# 3. Membagi dataset: 80% data latih, 20% data uji
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Mengubah teks menjadi angka menggunakan TF-IDF
tfidf = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 5. Membuat model KNN
model = KNeighborsClassifier(
    n_neighbors=5,
    metric="cosine",
    weights="distance",
    algorithm="brute"
)

# 6. Melatih model
model.fit(X_train_tfidf, y_train)

# 7. Melakukan prediksi
y_pred = model.predict(X_test_tfidf)

# 8. Menampilkan hasil evaluasi
print("=== HASIL PELATIHAN KNN ===")
print("Jumlah data:", len(data))
print("Data latih:", len(X_train))
print("Data uji:", len(X_test))

print("\nAkurasi:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Bukan Hoaks", "Hoaks"],
    zero_division=0
))

print("\nConfusion Matrix:")
import joblib

# Menyimpan model dan TF-IDF
joblib.dump(model, "model_knn.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel KNN berhasil disimpan!")
print("File: model_knn.pkl")
print("File: tfidf_vectorizer.pkl")
print(confusion_matrix(y_test, y_pred))

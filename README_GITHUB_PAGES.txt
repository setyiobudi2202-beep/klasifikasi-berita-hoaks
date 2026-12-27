# KNN Classifier — GitHub Pages

Versi statis dari aplikasi Flask KNN. Aplikasi berjalan di browser dengan HTML, CSS, dan JavaScript; tidak memerlukan Flask, Python, Docker, atau server backend.

## Isi
- `index.html`, `style.css`, `app.js`: antarmuka dan perhitungan di browser.
- `model/`: kosakata TF-IDF, IDF, matriks TF-IDF seluruh data latih dalam format biner, dan label data latih.

## Cara menerbitkan dengan GitHub Pages
1. Salin seluruh isi folder ini (termasuk folder `model`) ke direktori utama repository GitHub.
2. Commit dan push seluruh file.
3. Buka repository GitHub → **Settings** → **Pages**.
4. Pada **Build and deployment**, pilih **Deploy from a branch**.
5. Pilih branch `main`, folder `/(root)`, lalu klik **Save**.
6. Tunggu proses publikasi. GitHub akan menampilkan URL Pages pada bagian Pages.

Jangan hanya mengunggah `index.html`; seluruh file di folder `model` wajib ikut diunggah.

## Catatan teknis
- Model menggunakan kosakata dan IDF dari `TfidfVectorizer` yang sudah dilatih, serta matriks TF-IDF 21.948 data latih dari model KNN.
- Parameter teks: lowercase, unigram dan bigram, token minimal 2 karakter, normalisasi L2.
- K yang tersedia: 3, 5, dan 7.
- File model biner disimpan sebagai Float32/Uint16/Uint32 untuk mengurangi ukuran unduhan.
- Buka website melalui URL GitHub Pages, bukan dengan klik dua kali `index.html` (`file://`), karena browser perlu mengambil file model menggunakan `fetch`.

## Batasan dataset
Dataset memiliki hubungan kuat antara sumber dan label: CNN, Kompas, Tempo berlabel 0, sedangkan TurnBackHoax berlabel 1. Hasil prediksi dan akurasi harus ditafsirkan dengan hati-hati; model bisa mempelajari pola sumber berita.

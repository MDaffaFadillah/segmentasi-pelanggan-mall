# 🛍️ Segmentasi Pelanggan Mall (KDD & Streamlit)

Aplikasi web interaktif untuk mengelompokkan (*clustering*) pelanggan mall ke dalam segmen berbasis pendapatan tahunan dan skor belanja menggunakan metodologi **KDD (Knowledge Discovery in Databases)**. Model terbaik dipilih dari perbandingan empat algoritma clustering (`K-Means`, `Agglomerative Clustering (Ward)`, `Gaussian Mixture Model`, dan `DBSCAN` sebagai pembanding), lalu di-deploy menggunakan **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)

## 🔗 Tautan Penting

- **Aplikasi Streamlit (Live):** https://mdaffafadillah-segmentasi-pelanggan-mall-app-xabtsc.streamlit.app/
- **Notebook Kaggle (Public):** https://www.kaggle.com/code/dvostt/segmentasi-pelanggan-mall-dengan-clustering
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

## ✨ Fitur Aplikasi

Aplikasi `app.py` memiliki panel input di *sidebar* dan empat tab utama:

1. **🎯 Prediksi Segmen:** Memprediksi klaster pelanggan baru dari input `Annual Income (k$)` dan `Spending Score (1–100)`, menampilkan jarak Euclidean ke centroid, karakteristik segmen, hipotesis strategi pemasaran, serta peta sebaran interaktif dengan penanda bintang untuk pelanggan baru.
2. **👥 Profil Segmen:** Ringkasan tabel statistik tiap klaster, tiga grafik batang terpisah (jumlah pelanggan, pendapatan rata-rata, skor belanja rata-rata), dan detail karakteristik beserta strategi pemasaran per segmen.
3. **📊 Perbandingan Model:** Menampilkan alasan pemilihan model terbaik, metrik evaluasi internal (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`), stabilitas *bootstrap* (`ARI`), dan tabel perbandingan seluruh metode.
4. **🗂️ Data Pelanggan:** Menampilkan seluruh 200 data pelanggan berlabel segmen dengan filter multi-segmen dan tombol unduh CSV (`data_tersegmentasi_terfilter.csv`).

**Pengaman teknis di `app.py`:**
- Validasi kecocokan *minor version* Python dan versi `scikit-learn` melalui `metadata_model.json` **sebelum** memuat file `.joblib`.
- Validasi konsistensi nama fitur, jumlah pelanggan, label segmen, dan hasil prediksi model terhadap `data_tersegmentasi.csv` saat aplikasi dimulai.
- Peringatan otomatis bila profil input jauh dari data latih (*out-of-distribution* melewati persentil ke-99 jarak antartetangga terdekat pada ruang fitur terskala, yakni `0.5194` pada data ini), berada di luar rentang data latih, atau input *sidebar* berubah sebelum tombol **Prediksi Segmen** ditekan ulang.

## 📁 Ringkasan Dataset

- **Nama file:** `Mall_Customers.csv` (`200` pelanggan, `5` kolom: `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`).
- **Kualitas data:** `0` missing value dan `0` baris duplikat.
- **Komposisi gender:** `112` perempuan (`56.0%`) dan `88` laki-laki (`44.0%`).
- **Ringkasan numerik:**

| Fitur | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| Age | 38.85 | 13.97 | 18 | 36.0 | 70 |
| Annual Income (k$) | 60.56 | 26.26 | 15 | 61.5 | 137 |
| Spending Score (1-100) | 50.20 | 25.82 | 1 | 50.0 | 99 |

- **Outlier:** Terdeteksi `2` outlier pada `Annual_Income` dengan metode IQR (batas atas `132.75 k$`, yaitu `CustomerID 199` dan `200` dengan pendapatan `137 k$`). Keduanya tetap dipertahankan (`KEEP_OUTLIERS = True`) setelah uji sensitivitas menunjukkan struktur klaster yang stabil.

## 🔬 Metodologi (Alur KDD)

1. **Data Selection:** Pemeriksaan versi environment, pencarian path CSV otomatis, dan validasi skema dataset.
2. **EDA:** Analisis distribusi, *boxplot* per gender, korelasi, dan *scatter plot* antar fitur numerik.
3. **Preprocessing:** Menghapus `CustomerID`, standardisasi nama kolom, pembersihan `Gender`, cek duplikat/missing value, deteksi outlier IQR, serta uji sensitivitas outlier.
4. **Transformation:** Pengujian 3 skenario fitur (`A`: Income + Spending; `B`: Age + Income + Spending; `C`: Gender + Age + Income + Spending), *encoding* gender (`Female = 0`, `Male = 1`), dan normalisasi dengan `StandardScaler`.
5. **Data Mining:** Pemodelan `K-Means`, `Agglomerative Clustering (Ward)`, `Gaussian Mixture Model`, dan `DBSCAN` (pembanding) dengan `RANDOM_STATE = 42` dan batas bisnis minimal `k >= 3`.
6. **Evaluation & Interpretation:** Evaluasi *in-sample* menggunakan Silhouette, Davies-Bouldin (DBI), Calinski-Harabasz (CHI), serta uji stabilitas *bootstrap* `100` iterasi (`ARI`, dengan *refit* `StandardScaler` di setiap iterasi).
7. **Deployment Artifacts:** Ekspor model, scaler, metadata (`.joblib` dan `.json`), profil segmen, tabel perbandingan, dan data tersegmentasi.
8. **Environment Specification:** Pembuatan `requirements.txt` otomatis dari versi library Kaggle ditambah `streamlit`.

## 📊 Hasil Pemodelan & Perbandingan Model

Skenario terpilih adalah **Skenario A** (`Annual_Income` dan `Spending_Score`) karena memberikan pemisahan klaster terbaik dibanding skenario fitur lainnya.

| Metode | Konfigurasi | Klaster | Silhouette | DBI | CHI | Noise | ARI Bootstrap (Mean ± Std) | Peringkat Rata-rata | Terpilih |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **K-Means** | `k=5` | 5 | **0.5547** | **0.5722** | **248.6493** | 0.0% (0) | **0.9710 ± 0.0282** | **1.0** | **Ya** |
| Agglomerative (Ward) | `k=5` | 5 | 0.5538 | 0.5779 | 244.4103 | 0.0% (0) | 0.9202 ± 0.0658 | 2.0 | - |
| Gaussian Mixture | `k=7, cov=tied` | 7 | 0.5359 | 0.6239 | 239.7280 | 0.0% (0) | 0.8935 ± 0.0972 | 3.0 | - |
| DBSCAN *(pembanding)* | `eps=0.45, min_samples=10` | 5 | 0.5736 *(n=171)* | 0.4830 | 245.1439 | 14.5% (29) | 0.7791 ± 0.1209 | - | - |

> **Catatan:** `DBSCAN` hanya digunakan sebagai pembanding karena menghasilkan titik *noise* (`29` pelanggan / `14.5%`) dan tidak memiliki fungsi `.predict()`. Metrik internal DBSCAN hanya dihitung pada `171` baris non-noise, sehingga tidak disandingkan langsung dalam pemeringkatan akhir. **K-Means (`k=5`)** dipilih karena meraih peringkat 1 pada keempat kriteria sekaligus mendukung `KMeans.predict()` secara langsung.

## 👥 Profil 5 Segmen Pelanggan (K-Means `k=5`)

| Klaster | Nama Segmen | Jumlah | Persentase | Usia Rata-rata | Pendapatan Rata-rata (k$) | Skor Belanja Rata-rata | Perempuan (%) | Hipotesis Strategi Pemasaran |
|:---:|---|---:|---:|---:|---:|---:|---:|---|
| **0** | Pendapatan Menengah, Skor Belanja Menengah | 81 | 40.5% | 42.7 | 55.3 | 49.5 | 59.3% | Uji paket produk dan ukur perubahan konversi serta margin. |
| **1** | Pendapatan Tinggi, Skor Belanja Tinggi | 39 | 19.5% | 32.7 | 86.5 | 82.1 | 53.8% | Uji program loyalitas dan ukur dampaknya pada transaksi berulang serta margin. |
| **2** | Pendapatan Rendah, Skor Belanja Tinggi | 22 | 11.0% | 25.3 | 25.7 | 79.4 | 59.1% | Uji program loyalitas dan ukur dampaknya pada transaksi berulang serta margin. |
| **3** | Pendapatan Tinggi, Skor Belanja Rendah | 35 | 17.5% | 41.1 | 88.2 | 17.1 | 45.7% | Uji penawaran kunjungan ulang dan ukur respons serta frekuensi transaksi. |
| **4** | Pendapatan Rendah, Skor Belanja Rendah | 23 | 11.5% | 45.2 | 26.3 | 20.9 | 60.9% | Uji penawaran kunjungan ulang dan ukur respons serta frekuensi transaksi. |

## 🗂️ Struktur Repository

Seluruh file deployment berada di *root* repository dengan total ukuran **`37.336` byte (~0,037 MB)** di luar `README.md`:

```text
.
├── app.py                     # Aplikasi utama Streamlit (path relatif)
├── model_terbaik.joblib       # Model K-Means (k=5), terkompresi (compress=3)
├── scaler.joblib              # StandardScaler hasil fit pada data training
├── metadata_model.joblib      # Metadata lengkap model, metrik, dan pemetaan segmen
├── metadata_model.json        # Manifes versi training & daftar fitur (dicek sebelum load joblib)
├── profil_segmen.csv          # Ringkasan profil dan hipotesis strategi 5 segmen
├── perbandingan_model.csv     # Tabel hasil perbandingan 4 metode clustering
├── data_tersegmentasi.csv     # Data 200 pelanggan lengkap dengan label klaster & segmen
├── requirements.txt           # Daftar dependensi sesuai environment Kaggle
└── README.md                  # Dokumentasi repository
```

## 💻 Cara Menjalankan di Lokal

> **Penting:** Artefak `.joblib` dilatih pada **Python `3.13.16`** dan **`scikit-learn==1.6.1`**. Gunakan **Python 3.13** dan instal paket dari `requirements.txt` agar model termuat tanpa error/peringatan ketidakcocokan versi.

### Opsi A — Python biasa (Command Prompt / Windows)
```bash
git clone [Ganti dengan link repository GitHub]
cd [Ganti dengan nama folder repository]
py -3.13 -m venv "%USERPROFILE%\tugas2"
"%USERPROFILE%\tugas2\Scripts\activate.bat"
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Opsi B — Conda (Anaconda / Miniconda Prompt)
```bash
git clone [Ganti dengan link repository GitHub]
cd [Ganti dengan nama folder repository]
conda create -n tugas2 python=3.13 -y
conda activate tugas2
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Setelah berhasil dijalankan, browser akan terbuka otomatis di `http://localhost:8501`.

## ☁️ Deployment (Streamlit Community Cloud)

1. Buka [share.streamlit.io](https://share.streamlit.io/) dan login dengan akun GitHub.
2. Pilih **Create app → Deploy a public app from GitHub**.
3. Isi konfigurasi:
   - **Repository:** `[username/nama-repository]`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Pada **Advanced settings**, pilih **Python 3.13**.
5. Klik **Deploy** dan tunggu hingga aplikasi aktif.

## ⚙️ Versi Environment Training

| Komponen | Versi |
|---|---|
| Python | `3.13.16` |
| scikit-learn | `1.6.1` |
| numpy | `2.1.3` |
| pandas | `2.3.3` |
| scipy | `1.16.3` |
| joblib | `1.6.0` |
| matplotlib | `3.10.0` |
| seaborn | `0.13.2` |
| streamlit | `>=1.35.0,<2.0` |

## ⚠️ Batasan & Catatan

- Seluruh metrik evaluasi internal (`Silhouette`, `DBI`, `CHI`) bersifat *in-sample* pada data latih berukuran `200` pelanggan.
- Strategi pemasaran pada setiap segmen bersifat **hipotesis awal** dan perlu divalidasi dengan data transaksi riil, frekuensi kunjungan, serta margin keuntungan sebelum diimplementasikan penuh.

## 👤 Identitas Pembuat

- **Nama:** MUHAMMAD DAFFA FADILLAH
- **NIM:** 2410010114
- **Mata Kuliah / Tugas:** BIG DATA — Tugas 2 (Clustering & Deployment)

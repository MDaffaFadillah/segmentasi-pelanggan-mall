# -*- coding: utf-8 -*-
"""Aplikasi Streamlit: Segmentasi Pelanggan Mall.

Artefak yang dibutuhkan (satu folder dengan file ini, dibuat oleh notebook):
  model_terbaik.joblib, scaler.joblib, metadata_model.joblib, metadata_model.json,
  profil_segmen.csv, perbandingan_model.csv, data_tersegmentasi.csv
"""
import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn import __version__ as sklearn_version
from sklearn.neighbors import NearestNeighbors

# ----------------------------------------------------------------------------
# Konfigurasi dasar (semua path RELATIF terhadap lokasi app.py)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

FILES = {
    "model": "model_terbaik.joblib",
    "scaler": "scaler.joblib",
    "meta": "metadata_model.joblib",
    "manifest": "metadata_model.json",
    "profil": "profil_segmen.csv",
    "banding": "perbandingan_model.csv",
    "data": "data_tersegmentasi.csv",
}

FEATURE_INFO = {
    "Age": {"label": "Usia (tahun)", "min": 15, "max": 90},
    "Annual_Income": {"label": "Pendapatan Tahunan (ribu $)", "min": 0, "max": 200},
    "Spending_Score": {"label": "Skor Belanja (1-100)", "min": 1, "max": 100},
    "Gender_Code": {"label": "Jenis Kelamin", "min": 0, "max": 1},
}

st.set_page_config(page_title="Segmentasi Pelanggan Mall", page_icon="🛍️", layout="wide")


# ----------------------------------------------------------------------------
# Pemuatan artefak
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_assets(file_signature):
    # file_signature adalah bagian dari cache key ketika bundle diganti.
    model = joblib.load(BASE_DIR / FILES["model"])
    scaler = joblib.load(BASE_DIR / FILES["scaler"])
    meta = joblib.load(BASE_DIR / FILES["meta"])
    profil = pd.read_csv(BASE_DIR / FILES["profil"])
    banding = pd.read_csv(BASE_DIR / FILES["banding"])
    data = pd.read_csv(BASE_DIR / FILES["data"])
    return model, scaler, meta, profil, banding, data


def validate_assets(model, scaler, meta, profil, banding, data, manifest):
    features = meta["features"]
    if (not isinstance(features, list) or len(set(features)) != len(features)
            or not set(features) <= FEATURE_INFO.keys()
            or len(set(features) - {"Gender_Code"}) < 2
            or features != manifest["features"]
            or features != list(scaler.feature_names_in_)
            or scaler.n_features_in_ != len(features)
            or model.n_features_in_ != len(features)):
        raise ValueError("Daftar atau urutan fitur model dan scaler tidak cocok.")
    required = [
        (profil, {"Cluster", "Segmen", "Jumlah", "Persentase", "Usia_Rata2", "Pendapatan_Rata2",
                  "SkorBelanja_Rata2", "Persen_Perempuan", "Karakteristik", "Strategi_Pemasaran"}),
        (banding, {"Metode", "Konfigurasi", "Silhouette", "Noise_Persen", "Jumlah_Noise", "N_Metrik_Internal"}),
        (data, {"Cluster", "Segmen", *features}),
    ]
    for table, columns in required:
        if table.empty or not columns.issubset(table.columns):
            raise ValueError(f"Tabel kosong atau kolom wajib hilang: {sorted(columns - set(table.columns))}.")
    if not np.isfinite(data[features].to_numpy(dtype=float)).all() or len(data) < 2:
        raise ValueError("Data latih memerlukan minimal dua baris dengan fitur numerik berhingga.")
    segments = {int(k): v for k, v in meta["label_to_segment"].items()}
    if (meta["training_versions"] != manifest["training_versions"]
            or len(segments) != meta["n_clusters"]
            or len(data) != meta["n_customers"]
            or profil["Cluster"].duplicated().any()
            or set(profil["Cluster"]) != set(segments)
            or set(data["Cluster"]) != set(segments)
            or not (profil["Cluster"].map(segments) == profil["Segmen"]).all()
            or not (data["Cluster"].map(segments) == data["Segmen"]).all()
            or not profil.set_index("Cluster")["Jumlah"].eq(data["Cluster"].value_counts()).all()):
        raise ValueError("Versi metadata, ID klaster, nama segmen, atau jumlah pelanggan tidak konsisten.")
    x_train = scaler.transform(data[features])
    if not np.array_equal(model.predict(x_train), data["Cluster"].to_numpy()):
        raise ValueError("Label CSV tidak sesuai dengan prediksi model pada data yang diekspor.")
    neighbors = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(x_train)
    # Saat query eksplisit memakai baris latih, tetangga pertama mencakup titik itu sendiri.
    train_distances = neighbors.kneighbors(x_train)[0][:, 1]
    return segments, neighbors, float(np.quantile(train_distances, 0.99))


missing_files = [name for name in FILES.values() if not (BASE_DIR / name).is_file()]
if missing_files:
    st.error("File artefak belum lengkap: " + ", ".join(missing_files))
    st.info("Jalankan notebook hingga selesai dan letakkan semua artefak satu folder dengan app.py.")
    st.stop()

try:
    manifest = json.loads((BASE_DIR / FILES["manifest"]).read_text(encoding="utf-8"))
    versions = manifest["training_versions"]
    train_python = ".".join(versions["python"].split(".")[:2])
    runtime_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if train_python != runtime_python or versions["scikit-learn"] != sklearn_version:
        st.error(f"Versi tidak sesuai. Artefak: Python {train_python}, scikit-learn {versions['scikit-learn']}. "
                 f"Aplikasi: Python {runtime_python}, scikit-learn {sklearn_version}.")
        st.info("Pilih minor Python yang sama dan instal requirements.txt hasil run Kaggle.")
        st.stop()
    signature = tuple((name, (BASE_DIR / name).stat().st_mtime_ns) for name in FILES.values())
    model, scaler, meta, profil_df, banding_df, data_df = load_assets(signature)
    SEGMENT_NAME, ood_neighbors, ood_threshold = validate_assets(
        model, scaler, meta, profil_df, banding_df, data_df, manifest
    )
except Exception as exc:
    logging.exception("Gagal memuat atau memvalidasi artefak segmentasi")
    st.error(f"Artefak tidak dapat dipakai ({type(exc).__name__}). "
             "Periksa versi, skema, dan kelengkapan file.")
    st.info("Ganti semua artefak dengan keluaran dari satu run notebook. Lihat log untuk detail.")
    st.stop()

FEATURES = list(meta["features"])
GENDER_MAP = meta.get("gender_map", {"Female": 0, "Male": 1})
CLUSTER_IDS = sorted(SEGMENT_NAME)
NUMERIC_FEATURES = [f for f in FEATURES if f != "Gender_Code"]
CMAP = plt.get_cmap("tab10")


# ----------------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------------
def predict_segment(values):
    """Skala input dengan scaler yang sama seperti training, lalu prediksi klaster."""
    row = pd.DataFrame([values])[FEATURES]
    x = scaler.transform(row)
    cluster = int(model.predict(x)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)[0]
        classes = list(getattr(model, "classes_", range(len(proba))))
        if cluster in classes:
            confidence = float(proba[classes.index(cluster)])
    distance = float(ood_neighbors.kneighbors(x, n_neighbors=1)[0][0, 0])
    return cluster, confidence, distance


def plot_clusters(x_col, y_col, new_point=None):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for cl in CLUSTER_IDS:
        sub = data_df[data_df["Cluster"] == cl]
        ax.scatter(sub[x_col], sub[y_col], s=42, alpha=0.8, color=CMAP(cl % 10),
                   edgecolor="white", linewidth=0.4, label=SEGMENT_NAME[cl])
    if new_point is not None:
        ax.scatter([new_point[x_col]], [new_point[y_col]], marker="*", s=520, color="black",
                   edgecolor="gold", linewidth=1.6, zorder=6, label="Pelanggan baru")
    ax.set_xlabel(FEATURE_INFO.get(x_col, {}).get("label", x_col))
    ax.set_ylabel(FEATURE_INFO.get(y_col, {}).get("label", y_col))
    ax.set_title("Peta Segmen Pelanggan")
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def metric_text(value, fmt="{:.3f}"):
    try:
        number = float(value)
        return fmt.format(number) if np.isfinite(number) else "-"
    except (TypeError, ValueError):
        return "-"


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🛍️ Segmentasi Pelanggan Mall")
fitur_label = ", ".join(FEATURE_INFO.get(f, {}).get("label", f) for f in FEATURES)
st.caption(f"Model: **{meta['model_name']}** ({meta['model_config']})  |  "
           f"Jumlah segmen: **{meta['n_clusters']}**  |  Fitur: {fitur_label}")

# ----------------------------------------------------------------------------
# Sidebar: input pelanggan baru
# ----------------------------------------------------------------------------
st.sidebar.header("Input Profil Pelanggan Baru")
inputs = {}
for feat in FEATURES:
    info = FEATURE_INFO.get(feat, {"label": feat, "min": 0, "max": 100})
    if feat == "Gender_Code":
        pilihan = st.sidebar.selectbox(info["label"], ["Perempuan", "Laki-laki"])
        inputs[feat] = GENDER_MAP.get("Male", 1) if pilihan == "Laki-laki" else GENDER_MAP.get("Female", 0)
    else:
        d_min, d_max = int(data_df[feat].min()), int(data_df[feat].max())
        default = int(np.clip(round(float(data_df[feat].median())), info["min"], info["max"]))
        inputs[feat] = st.sidebar.slider(info["label"], min_value=int(info["min"]), max_value=int(info["max"]),
                                         value=default, step=1,
                                         help=f"Rentang pada data latih: {d_min} - {d_max}")

klik_prediksi = st.sidebar.button("Prediksi Segmen")

with st.sidebar.expander("Info teknis"):
    st.write(f"Mekanisme prediksi: {meta.get('prediction_mechanism', '-')}")
    st.write(f"Skenario fitur: {meta.get('scenario_label', '-')}")
    st.write(f"scikit-learn: {sklearn_version}")

if klik_prediksi:
    try:
        cluster, confidence, distance = predict_segment(inputs)
        st.session_state["hasil"] = {
            "cluster": cluster, "confidence": confidence, "distance": distance,
            "inputs": dict(inputs), "signature": signature,
        }
    except (ValueError, TypeError, AttributeError):
        logging.exception("Prediksi segmen gagal")
        st.session_state.pop("hasil", None)
        st.sidebar.error("Prediksi gagal. Periksa data input dan konsistensi artefak.")

hasil = st.session_state.get("hasil")
if hasil is not None and hasil.get("signature") != signature:
    st.session_state.pop("hasil", None)
    hasil = None

# ----------------------------------------------------------------------------
# Tab utama
# ----------------------------------------------------------------------------
tab_prediksi, tab_profil, tab_model, tab_data = st.tabs(
    ["🎯 Prediksi Segmen", "👥 Profil Segmen", "📊 Perbandingan Model", "🗂️ Data Pelanggan"])

# ---------------- Tab 1: Prediksi ----------------
with tab_prediksi:
    if hasil is None:
        st.info("Atur profil pelanggan di sidebar, lalu klik **Prediksi Segmen**.")
    else:
        cl = hasil["cluster"]
        nama = SEGMENT_NAME.get(cl, f"Klaster {cl}")
        baris = profil_df[profil_df["Cluster"] == cl]

        if hasil["inputs"] != inputs:
            st.warning("Input telah berubah. Klik Prediksi Segmen untuk memperbarui hasil.")
        if hasil["distance"] > ood_threshold:
            st.warning("Profil ini jauh dari pelanggan terdekat di data latih. "
                       "Jarak dalam ruang fitur terskala melewati persentil ke-99 jarak antartetangga "
                       "terdekat data latih. Interpretasikan hasil dengan hati-hati.")
        if cl in SEGMENT_NAME:
            st.success(f"Pelanggan baru termasuk segmen: **{nama}**")
        else:
            st.warning(f"Prediktor memilih klaster {cl}, yang tidak memiliki profil pada data ekspor.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Klaster", f"{cl}")
        c2.metric("Ukuran segmen", f"{int(baris['Jumlah'].iloc[0])} pelanggan" if not baris.empty else "-")
        if meta["model_key"] == "kmeans":
            predicted_row = pd.DataFrame([hasil["inputs"]])[FEATURES]
            scaled_row = scaler.transform(predicted_row)
            centroid_distance = np.linalg.norm(scaled_row[0] - model.cluster_centers_[cl])
            c3.metric(
                "Jarak ke centroid",
                f"{centroid_distance:.3f}",
                help="Jarak Euclidean ke pusat klaster terpilih setelah fitur diskalakan. "
                "Semakin kecil nilainya, semakin dekat ke pusat klaster.",
            )
        else:
            score_config = {
                "gmm": ("Probabilitas keanggotaan GMM", "Posterior komponen menurut GMM."),
                "agglo": ("Proporsi suara tetangga KNN", "Bagian suara tetangga untuk klaster terpilih."),
            }
            label, help_text = score_config[meta["model_key"]]
            confidence = hasil["confidence"]
            score = f"{confidence:.0%}" if confidence is not None else "n/a (berbasis jarak centroid)"
            c3.metric(label, score, help=help_text)

        for feat in NUMERIC_FEATURES:
            if feat in hasil["inputs"] and feat in data_df.columns:
                v = hasil["inputs"][feat]
                if v < data_df[feat].min() or v > data_df[feat].max():
                    st.warning(f"Nilai {FEATURE_INFO.get(feat, {}).get('label', feat)} berada di luar rentang "
                               "data latih; hasil prediksi mungkin kurang andal.")

        if not baris.empty:
            st.markdown("**Karakteristik segmen**")
            st.write(baris["Karakteristik"].iloc[0])
            st.markdown("**Hipotesis strategi pemasaran**")
            st.info(baris["Strategi_Pemasaran"].iloc[0])

    st.markdown("---")
    st.subheader("Posisi pelanggan pada peta segmen")
    if len(NUMERIC_FEATURES) > 2:
        ca, cb = st.columns(2)
        idx_x = NUMERIC_FEATURES.index("Annual_Income") if "Annual_Income" in NUMERIC_FEATURES else 0
        x_col = ca.selectbox("Sumbu X", NUMERIC_FEATURES, index=idx_x,
                             format_func=lambda f: FEATURE_INFO[f]["label"])
        y_options = [feature for feature in NUMERIC_FEATURES if feature != x_col]
        idx_y = y_options.index("Spending_Score") if "Spending_Score" in y_options else 0
        y_col = cb.selectbox("Sumbu Y", y_options, index=idx_y,
                             format_func=lambda f: FEATURE_INFO[f]["label"])
        st.caption("Grafik adalah proyeksi dua fitur. Model juga memakai fitur lain untuk segmentasi.")
    else:
        x_col, y_col = NUMERIC_FEATURES[0], NUMERIC_FEATURES[-1]

    titik_baru = None
    if hasil is not None and x_col in hasil["inputs"] and y_col in hasil["inputs"]:
        titik_baru = hasil["inputs"]
    fig = plot_clusters(x_col, y_col, titik_baru)
    st.pyplot(fig)
    plt.close(fig)

# ---------------- Tab 2: Profil segmen ----------------
with tab_profil:
    st.subheader("Ringkasan profil tiap segmen")
    tabel_profil = profil_df[["Cluster", "Segmen", "Jumlah", "Persentase", "Usia_Rata2", "Pendapatan_Rata2",
                              "SkorBelanja_Rata2", "Persen_Perempuan"]].rename(columns={
        "Cluster": "Klaster", "Persentase": "Persentase (%)", "Usia_Rata2": "Usia Rata-rata",
        "Pendapatan_Rata2": "Pendapatan Rata-rata (k$)", "SkorBelanja_Rata2": "Skor Belanja Rata-rata",
        "Persen_Perempuan": "Perempuan (%)"})
    st.dataframe(tabel_profil.set_index("Klaster"))

    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("**Jumlah pelanggan per segmen**")
        st.bar_chart(profil_df.set_index("Segmen")["Jumlah"])
    with g2:
        st.markdown("**Pendapatan rata-rata (ribu $)**")
        st.bar_chart(profil_df.set_index("Segmen")["Pendapatan_Rata2"])
    with g3:
        st.markdown("**Skor belanja rata-rata (1–100)**")
        st.bar_chart(profil_df.set_index("Segmen")["SkorBelanja_Rata2"])

    st.subheader("Karakteristik dan hipotesis pemasaran")
    st.caption("Validasi hipotesis dengan data transaksi, frekuensi kunjungan, dan margin.")
    for _, r in profil_df.sort_values("Cluster").iterrows():
        with st.expander(f"Klaster {int(r['Cluster'])} - {r['Segmen']}"):
            st.write(r["Karakteristik"])
            st.markdown("**Strategi:** " + str(r["Strategi_Pemasaran"]))

# ---------------- Tab 3: Perbandingan model ----------------
with tab_model:
    st.subheader("Model terpilih")
    st.write(f"**{meta['model_name']}** ({meta['model_config']}) pada skenario fitur: {meta.get('scenario_label', '-')}")
    st.write(meta.get("selection_reason", ""))

    st.caption("Metrik internal label prediktor dihitung pada data latih (in-sample).")
    fm = meta.get("final_metrics", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette (lebih besar lebih baik)", metric_text(fm.get("Silhouette")))
    m2.metric("Davies-Bouldin (lebih kecil lebih baik)", metric_text(fm.get("Davies_Bouldin")))
    m3.metric("Calinski-Harabasz", metric_text(fm.get("Calinski_Harabasz"), "{:.1f}"))
    clustering = meta["cluster_metrics"]
    m4.metric(f"ARI bootstrap · {meta['model_name']}", metric_text(clustering["ARI_Bootstrap_Mean"]))
    if meta.get("knn_fidelity") is not None:
        fidelity = meta["knn_fidelity"]
        st.write("Metrik asli Agglomerative", {
            key: metric_text(clustering[key])
            for key in ("Silhouette", "Davies_Bouldin", "Calinski_Harabasz", "ARI_Bootstrap_Mean")
        })
        cv_accuracy = fidelity["cv_accuracy"]
        cv_text = f"{cv_accuracy:.1%} ({fidelity['cv_folds']} fold)" if cv_accuracy is not None else "tidak tersedia"
        st.write(f"Fidelity KNN pada CV: {cv_text}. Kesesuaian pada data latih: "
                 f"{fidelity['training_agreement']:.1%}. Label berbeda: {fidelity['training_mismatch']}. "
                 f"Klaster referensi yang hilang: {fidelity['missing_classes'] or 'tidak ada'}.")
        st.caption("CV mengukur kesesuaian dengan label Ward yang dibentuk dari seluruh data. "
                   "Scaler di-fit ulang di setiap fold.")

    st.subheader("Perbandingan seluruh metode")
    tabel_banding = banding_df.copy()
    if "Peringkat_Rata2" in tabel_banding.columns:
        tabel_banding["Peringkat_Rata2"] = tabel_banding["Peringkat_Rata2"].apply(
            lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    st.dataframe(tabel_banding)
    st.caption("DBSCAN hanya sebagai pembanding: menghasilkan titik noise dan tidak memiliki fungsi prediksi. "
               "Metrik internal DBSCAN hanya menilai baris non-noise. ARI memperlakukan noise (-1) sebagai satu label.")

# ---------------- Tab 4: Data ----------------
with tab_data:
    st.subheader("Data pelanggan berlabel segmen")
    semua_segmen = [SEGMENT_NAME[c] for c in CLUSTER_IDS]
    pilih = st.multiselect("Filter segmen", semua_segmen, default=semua_segmen)
    tampil = data_df[data_df["Segmen"].isin(pilih)]
    st.write(f"Menampilkan {len(tampil)} dari {len(data_df)} pelanggan.")
    st.dataframe(tampil)
    st.download_button("Unduh CSV (data terfilter)",
                       data=tampil.to_csv(index=False).encode("utf-8"),
                       file_name="data_tersegmentasi_terfilter.csv", mime="text/csv")

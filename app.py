import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ======================
# PAGE CONFIG
# ======================
st.set_page_config(
    page_title="Clustering Kerawanan Bencana Jabar 2024",
    layout="wide"
)

dark_mode = st.toggle("🌙 Dark Mode", value=True)

if dark_mode:
    plt.style.use("dark_background")
    st.markdown("""
    <style>
    .stApp { background-color: #0E1117; color: #E6EDF3; }

    .card {
        background: linear-gradient(180deg, #161B22, #0E1117);
        border-radius: 18px;
        padding: 1.6rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 28px rgba(0,0,0,0.45);
        border: 1px solid rgba(255,255,255,0.06);
    }

    .card-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }

    .card-subtitle {
        font-size: 0.95rem;
        opacity: 0.8;
        margin-bottom: 1rem;
    }

    .header-title {
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 800;
        text-align: center;
    }

    .header-subtitle {
        text-align: center;
        opacity: 0.8;
        margin-top: 0.3rem;
    }
    </style>
    """, unsafe_allow_html=True)
else:
    plt.style.use("default")

# ======================
# HEADER CARD
# ======================
st.markdown("""
<div class="card">
    <div class="header-title">🌏 Clustering Kerawanan Bencana Jawa Barat</div>
    <div class="header-subtitle">Tahun 2024 | Metode K-Means</div>
</div>
""", unsafe_allow_html=True)

# ======================
# LOAD DATA
# ======================
@st.cache_data
def load_data():
    return pd.read_csv("dataset_bencana_jabar_2024_clean.csv")

df = load_data()

# ======================
# NORMALISASI NAMA
# ======================
def normalize_nama(nama):
    if pd.isna(nama):
        return ""
    return nama.upper().replace("KABUPATEN ", "").replace("KOTA ", "").replace("KAB. ", "").strip()

df["nama_norm"] = df["nama_kabupaten_kota"].apply(normalize_nama)

# ======================
# FEATURES
# ======================
features = [
    "jumlah_banjir",
    "jumlah_gempa_bumi",
    "jumlah_kebakaran",
    "jumlah_tanah_longsor"
]

X = df[features]

# ======================
# K-MEANS
# ======================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

df["skor_total"] = X.sum(axis=1)

order = df.groupby("cluster")["skor_total"].mean().sort_values().index
df["cluster"] = df["cluster"].map({order[0]:0, order[1]:1, order[2]:2})

df["status_kerawanan"] = df["cluster"].map({
    0: "AMAN",
    1: "WASPADA",
    2: "BAHAYA"
})

# ======================
# DATASET CARD
# ======================
st.markdown("""
<div class="card">
    <div class="card-title">📄 Dataset Bencana Jawa Barat</div>
    <div class="card-subtitle">Data kejadian bencana tahun 2024 per wilayah</div>
</div>
""", unsafe_allow_html=True)

st.dataframe(
    df[["nama_kabupaten_kota"] + features + ["status_kerawanan"]],
    use_container_width=True
)

# ======================
# EDA CARD
# ======================
st.markdown("""
<div class="card">
    <div class="card-title">📊 Exploratory Data Analysis</div>
    <div class="card-subtitle">Rata-rata kejadian bencana berdasarkan tingkat kerawanan</div>
</div>
""", unsafe_allow_html=True)

eda_cluster = df.groupby("status_kerawanan")[features].mean()

fig_eda, ax_eda = plt.subplots(figsize=(9,5))
eda_cluster.plot(kind="bar", ax=ax_eda)
ax_eda.grid(axis="y")
st.pyplot(fig_eda)

# ======================
# FILTER CARD
# ======================
st.markdown("""
<div class="card">
    <div class="card-title">🎛 Analisis Per Jenis Bencana</div>
    <div class="card-subtitle">Pilih jenis bencana untuk analisis mendalam</div>
</div>
""", unsafe_allow_html=True)

fitur_pilih = st.selectbox("Pilih Jenis Bencana", features)

fig_fitur, ax_fitur = plt.subplots(figsize=(7,5))
sns.barplot(
    data=df,
    x="status_kerawanan",
    y=fitur_pilih,
    estimator=np.mean,
    ax=ax_fitur
)
ax_fitur.grid(axis="y")
st.pyplot(fig_fitur)

# ======================
# PCA CARD
# ======================
st.markdown("""
<div class="card">
    <div class="card-title">📌 Visualisasi Cluster (PCA)</div>
    <div class="card-subtitle">Pemetaan wilayah berdasarkan hasil K-Means</div>
</div>
""", unsafe_allow_html=True)

pca = PCA(n_components=2)
reduced = pca.fit_transform(X_scaled)

fig2, ax2 = plt.subplots(figsize=(10,7))
colors = ["green", "orange", "red"]

for c in range(3):
    pts = reduced[df["cluster"] == c]
    ax2.scatter(pts[:,0], pts[:,1], s=140, color=colors[c], label=df[df["cluster"]==c]["status_kerawanan"].iloc[0])

centroids = pca.transform(kmeans.cluster_centers_)
ax2.scatter(centroids[:,0], centroids[:,1], s=350, c="yellow", marker="X", label="Centroid")

ax2.legend()
ax2.grid(True)
st.pyplot(fig2)

# ======================
# RANKING CARD
# ======================
st.markdown("""
<div class="card">
    <div class="card-title">🏆 Ranking Wilayah</div>
    <div class="card-subtitle">Urutan wilayah berdasarkan tingkat kerawanan</div>
</div>
""", unsafe_allow_html=True)

df_rank = df.sort_values("skor_total").reset_index(drop=True)
df_rank["peringkat"] = df_rank.index + 1

st.dataframe(
    df_rank[["peringkat","nama_kabupaten_kota","status_kerawanan","skor_total"]],
    use_container_width=True
)

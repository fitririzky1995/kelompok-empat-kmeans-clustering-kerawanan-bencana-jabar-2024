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
    .stApp { background-color: #0E1117 !important; color: #E6EDF3 !important; }
    html, body, div, p, span, label { color: #E6EDF3 !important; }
    h1,h2,h3,h4,h5,h6 { color: #FFFFFF !important; }

    /* MOBILE TABLE OPTIMIZATION */
    @media (max-width: 768px) {
        .stDataFrame {
            font-size: 0.75rem;
        }
        .stDataFrame table {
            min-width: 650px;
        }
        .stDataFrame th, .stDataFrame td {
            padding: 6px 8px;
            white-space: nowrap;
        }
    }
    </style>
    """, unsafe_allow_html=True)
else:
    plt.style.use("default")

# ======================
# HEADER (RESPONSIVE)
# ======================
st.markdown("""
<style>
.header-container {
    text-align: center;
    padding: 1.5rem 0 1rem 0;
}
.header-title {
    font-size: clamp(1.8rem, 5vw, 3rem);
    font-weight: 800;
}
.header-subtitle {
    font-size: clamp(0.95rem, 3vw, 1.2rem);
    opacity: 0.85;
}
</style>

<div class="header-container">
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
# DATASET (HP FRIENDLY)
# ======================
st.subheader("📄 Dataset Bencana Jawa Barat Tahun 2024")
st.caption("Geser ke kanan (scroll) untuk melihat seluruh kolom")

df_dataset_mobile = df[[
    "nama_kabupaten_kota",
    "jumlah_banjir",
    "jumlah_gempa_bumi",
    "jumlah_kebakaran",
    "jumlah_tanah_longsor",
    "status_kerawanan"
]].rename(columns={
    "nama_kabupaten_kota": "Wilayah",
    "jumlah_banjir": "Banjir",
    "jumlah_gempa_bumi": "Gempa",
    "jumlah_kebakaran": "Kebakaran",
    "jumlah_tanah_longsor": "Longsor",
    "status_kerawanan": "Status"
})

st.dataframe(
    df_dataset_mobile,
    use_container_width=True,
    hide_index=True
)

# ======================
# EDA
# ======================
st.subheader("📊 Exploratory Data Analysis")
st.caption("Rata-rata kejadian bencana berdasarkan tingkat kerawanan")

eda_cluster = df.groupby("status_kerawanan")[features].mean()

fig_eda, ax_eda = plt.subplots(figsize=(9,5))
eda_cluster.plot(kind="bar", ax=ax_eda)
ax_eda.grid(axis="y")
st.pyplot(fig_eda)

# ======================
# EDA PER FITUR
# ======================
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
# METRIC
# ======================
total = len(df)
aman = (df["status_kerawanan"]=="AMAN").sum()
waspada = (df["status_kerawanan"]=="WASPADA").sum()
bahaya = (df["status_kerawanan"]=="BAHAYA").sum()

st.markdown(f"""
**Total Wilayah:** {total}  
🟢 Aman: {aman} | 🟡 Waspada: {waspada} | 🔴 Bahaya: {bahaya}
""")

# ======================
# PCA
# ======================
st.subheader("📌 Visualisasi Cluster (PCA)")

pca = PCA(n_components=2)
reduced = pca.fit_transform(X_scaled)

fig2, ax2 = plt.subplots(figsize=(10,7))
colors = ["green", "orange", "red"]

for c in range(3):
    pts = reduced[df["cluster"] == c]
    ax2.scatter(
        pts[:,0], pts[:,1],
        s=140, color=colors[c],
        label=df[df["cluster"]==c]["status_kerawanan"].iloc[0]
    )

centroids = pca.transform(kmeans.cluster_centers_)
ax2.scatter(centroids[:,0], centroids[:,1], s=350, c="yellow", marker="X", label="Centroid")

ax2.legend()
ax2.grid(True)
st.pyplot(fig2)

# ======================
# RANKING (HP FRIENDLY)
# ======================
st.subheader("🏆 Ranking Wilayah")
st.caption("Peringkat wilayah berdasarkan total kejadian bencana")

df_rank = df.sort_values("skor_total").reset_index(drop=True)
df_rank["peringkat"] = df_rank.index + 1

df_rank_mobile = df_rank[[
    "peringkat",
    "nama_kabupaten_kota",
    "status_kerawanan",
    "skor_total"
]].rename(columns={
    "peringkat": "Rank",
    "nama_kabupaten_kota": "Wilayah",
    "status_kerawanan": "Status",
    "skor_total": "Skor"
})

st.dataframe(
    df_rank_mobile,
    use_container_width=True,
    hide_index=True
)

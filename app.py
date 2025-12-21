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
    </style>
    """, unsafe_allow_html=True)
else:
    plt.style.use("default")

# ======================
# HEADER (RESPONSIVE & CENTER – MOBILE FRIENDLY)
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
    line-height: 1.2;
    margin-bottom: 0.4rem;
}

.header-subtitle {
    font-size: clamp(0.95rem, 3vw, 1.2rem);
    opacity: 0.85;
}
</style>

<div class="header-container">
    <div class="header-title">
        📊 Clustering Kerawanan Bencana Jawa Barat
    </div>
    <div class="header-subtitle">
        Tahun 2024 | Metode K-Means
    </div>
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
# TABEL DATASET
# ======================
st.subheader("📄 Dataset Bencana Jawa Barat Tahun 2024")

st.dataframe(
    df[["nama_kabupaten_kota"] + features + ["status_kerawanan"]],
    use_container_width=True
)

# ======================
# EDA (RINGKAS & JELAS)
# ======================
st.subheader("📊 Exploratory Data Analysis")

st.caption("Rata-rata kejadian bencana berdasarkan tingkat kerawanan")

eda_cluster = df.groupby("status_kerawanan")[features].mean()

fig_eda, ax_eda = plt.subplots(figsize=(9,5))
eda_cluster.plot(kind="bar", ax=ax_eda)

ax_eda.set_title("Rata-rata Kejadian Bencana per Tingkat Kerawanan")
ax_eda.set_ylabel("Rata-rata Jumlah Kejadian")
ax_eda.set_xlabel("Status Kerawanan")
ax_eda.grid(axis="y")

st.pyplot(fig_eda)

# ======================
# EDA PER FITUR (INTERAKTIF)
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

ax_fitur.set_title(f"Rata-rata {fitur_pilih.replace('_',' ').title()}")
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
*Total Wilayah:* {total}  
🟢 Aman: {aman} | 🟡 Waspada: {waspada} | 🔴 Bahaya: {bahaya}
""")

# ======================
# PCA + CLUSTER (DIPERJELAS)
# ======================
st.subheader("📌 Visualisasi Cluster (PCA)")

pca = PCA(n_components=2)
reduced = pca.fit_transform(X_scaled)

fig2, ax2 = plt.subplots(figsize=(10,7))
colors = ["green", "orange", "red"]

for c in range(3):
    pts = reduced[df["cluster"] == c]
    ax2.scatter(
        pts[:,0],
        pts[:,1],
        s=160,
        color=colors[c],
        edgecolors="black",
        linewidth=0.7,
        alpha=0.85,
        label=df[df["cluster"]==c]["status_kerawanan"].iloc[0]
    )

# Centroid
centroids = pca.transform(kmeans.cluster_centers_)
ax2.scatter(
    centroids[:,0],
    centroids[:,1],
    s=420,
    c="yellow",
    marker="X",
    edgecolors="black",
    linewidths=2,
    label="Centroid"
)

ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax2.set_title("PCA Visualization with K-Means Clusters")
ax2.legend()
ax2.grid(True)

st.pyplot(fig2)

# ======================
# RANKING
# ======================
st.subheader("🏆 Ranking Wilayah")

df_rank = df.sort_values("skor_total").reset_index(drop=True)
df_rank["peringkat"] = df_rank.index + 1

st.dataframe(
    df_rank[["peringkat","nama_kabupaten_kota","status_kerawanan","skor_total"]],
    use_container_width=True
)
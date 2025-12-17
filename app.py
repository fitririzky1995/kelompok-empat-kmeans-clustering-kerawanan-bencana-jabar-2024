import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pydeck as pdk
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

# ======================
# DARK MODE TOGGLE
# ======================
dark_mode = st.toggle("🌙 Dark Mode", value=True)

# ======================
# DARK / LIGHT MODE STYLE (FIX TOTAL)
# ======================
if dark_mode:
    plt.style.use("dark_background")
    st.markdown("""
    <style>
    .stApp {
        background-color: #0E1117 !important;
        color: #E6EDF3 !important;
    }

    html, body, div, p, span, label {
        color: #E6EDF3 !important;
    }

    h1,h2,h3,h4,h5,h6 {
        color: #FFFFFF !important;
    }

    /* Bootstrap Card */
    .card {
        background-color: #161B22 !important;
        color: #E6EDF3 !important;
        border-radius: 16px;
        border: none;
        box-shadow: 0 4px 14px rgba(0,0,0,0.6);
    }

    .card h6 { color: #9DA7B3 !important; }
    .card h2 { color: #FFFFFF !important; }

    /* DataFrame */
    [data-testid="stDataFrame"] {
        background-color: #161B22 !important;
        color: #E6EDF3 !important;
    }

    thead th {
        background-color: #1F2937 !important;
        color: #FFFFFF !important;
    }

    tbody td {
        color: #E6EDF3 !important;
    }

    /* Metric */
    [data-testid="metric-container"] {
        background-color: #161B22 !important;
        color: #FFFFFF !important;
        border-radius: 16px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.6);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        background-color: #161B22 !important;
        color: #E6EDF3 !important;
        border-radius: 10px;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        background-color: #238636 !important;
        color: #FFFFFF !important;
    }

    /* Button */
    .stButton > button {
        background-color: #238636 !important;
        color: #FFFFFF !important;
        border-radius: 10px;
        border: none;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

else:
    plt.style.use("default")
    st.markdown("""
    <style>
    .stApp {
        background-color: #F8F9FA;
        color: #212529;
    }

    h1,h2,h3,h4,h5,h6,p,span,label {
        color: #212529 !important;
    }

    .card {
        background-color: #FFFFFF;
        color: #212529;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }

    [data-testid="stDataFrame"] {
        background-color: white;
        color: #212529;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #E9ECEF;
        color: #212529;
        border-radius: 10px;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        background-color: #0D6EFD !important;
        color: white !important;
    }

    .stButton > button {
        background-color: #0D6EFD;
        color: white;
        border-radius: 10px;
        border: none;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

# ======================
# BOOTSTRAP
# ======================
st.markdown("""
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
""", unsafe_allow_html=True)

# ======================
# HEADER
# ======================
st.markdown("""
<div class="container-fluid">
  <div class="p-4 mb-4 bg-primary text-white rounded-4">
    <h1>📊 Clustering Kerawanan Bencana Jawa Barat</h1>
    <p class="mb-0">Tahun 2024 | Metode K-Means | Aman – Waspada – Bahaya</p>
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
# KMEANS
# ======================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

df["skor_total"] = X.sum(axis=1)

order = df.groupby("cluster")["skor_total"].mean().sort_values().index
df["cluster"] = df["cluster"].map({order[0]:0, order[1]:1, order[2]:2})
df["status_kerawanan"] = df["cluster"].map({0:"AMAN",1:"WASPADA",2:"BAHAYA"})

# ======================
# METRIC CARDS
# ======================
total = len(df)
aman = (df["status_kerawanan"]=="AMAN").sum()
waspada = (df["status_kerawanan"]=="WASPADA").sum()
bahaya = (df["status_kerawanan"]=="BAHAYA").sum()

st.markdown(f"""
<div class="row text-center">
  <div class="col-md-3"><div class="card p-3"><h6>Total Wilayah</h6><h2>{total}</h2></div></div>
  <div class="col-md-3"><div class="card p-3 bg-success text-white"><h6>Aman</h6><h2>{aman}</h2></div></div>
  <div class="col-md-3"><div class="card p-3 bg-warning text-dark"><h6>Waspada</h6><h2>{waspada}</h2></div></div>
  <div class="col-md-3"><div class="card p-3 bg-danger text-white"><h6>Bahaya</h6><h2>{bahaya}</h2></div></div>
</div>
""", unsafe_allow_html=True)

# ======================
# TABS
# ======================
tab1, tab2, tab3 = st.tabs(["🟢 Aman", "🟡 Waspada", "🔴 Bahaya"])

with tab1:
    st.dataframe(df[df["status_kerawanan"]=="AMAN"][["nama_kabupaten_kota","skor_total"]])

with tab2:
    st.dataframe(df[df["status_kerawanan"]=="WASPADA"][["nama_kabupaten_kota","skor_total"]])

with tab3:
    st.dataframe(df[df["status_kerawanan"]=="BAHAYA"][["nama_kabupaten_kota","skor_total"]])

# ======================
# SCATTER PLOT
# ======================
fig, ax = plt.subplots(figsize=(8,6))
sns.scatterplot(
    data=df,
    x="jumlah_banjir",
    y="jumlah_kebakaran",
    hue="status_kerawanan",
    palette={"AMAN":"green","WASPADA":"orange","BAHAYA":"red"},
    s=120,
    ax=ax
)
ax.set_title("Banjir vs Kebakaran")
ax.grid(True)
st.pyplot(fig)

# ======================
# PCA
# ======================
pca = PCA(n_components=2)
reduced = pca.fit_transform(X_scaled)

fig2, ax2 = plt.subplots(figsize=(10,7))
colors = ["green","orange","red"]

for c in range(3):
    pts = reduced[df["cluster"]==c]
    ax2.scatter(pts[:,0], pts[:,1], s=120, color=colors[c], label=f"Cluster {c}")

centroids = pca.transform(kmeans.cluster_centers_)
ax2.scatter(centroids[:,0], centroids[:,1], s=250, c="white" if dark_mode else "black", marker="x", label="Centroid")

ax2.legend()
ax2.grid(True)
st.pyplot(fig2)

# ======================
# PETA
# ======================
st.subheader("🗺️ Peta Kerawanan Bencana Jawa Barat")

with open("jawa_barat.geojson","r",encoding="utf-8") as f:
    geojson = json.load(f)

color_map = {
    "AMAN": [0,200,0,120],
    "WASPADA": [255,165,0,120],
    "BAHAYA": [200,0,0,120]
}

for feature in geojson["features"]:
    nama_geo = normalize_nama(feature["properties"].get("nama"))
    match = df[df["nama_norm"] == nama_geo]

    if not match.empty:
        status = match.iloc[0]["status_kerawanan"]
        feature["properties"]["fill_color"] = color_map[status]
        feature["properties"]["status"] = status
    else:
        feature["properties"]["fill_color"] = [120,120,120,80]
        feature["properties"]["status"] = "DATA TIDAK ADA"

layer = pdk.Layer(
    "GeoJsonLayer",
    geojson,
    filled=True,
    stroked=True,
    get_fill_color="properties.fill_color",
    get_line_color=[255,255,255],
    pickable=True
)

view_state = pdk.ViewState(latitude=-6.9, longitude=107.6, zoom=7)

st.pydeck_chart(pdk.Deck(
    layers=[layer],
    initial_view_state=view_state,
    tooltip={"html":"<b>{nama}</b><br>Status: {status}"}
))

# ======================
# RANKING
# ======================
st.subheader("🏆 Ranking Wilayah")

df_rank = df.sort_values("skor_total").reset_index(drop=True)
df_rank["peringkat"] = df_rank.index + 1

st.dataframe(df_rank[["peringkat","nama_kabupaten_kota","status_kerawanan","skor_total"]])

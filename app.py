import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Serangan Jantung", page_icon="🫀", layout="wide")

WARNA = {"Risiko rendah": "#66c2a5", "Risiko tinggi": "#fc8d62"}
NUM_ALL = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
CAT_ALL = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]
NAMA_VAR = {
    "age": "Usia", "sex": "Jenis kelamin", "cp": "Tipe nyeri dada",
    "trtbps": "Tekanan darah istirahat (mmHg)", "chol": "Kolesterol (mg/dl)",
    "fbs": "Gula darah puasa > 120 mg/dl", "restecg": "Hasil EKG istirahat",
    "thalachh": "Detak jantung maksimum", "exng": "Angina akibat olahraga",
    "oldpeak": "Depresi segmen ST (oldpeak)", "slp": "Kemiringan segmen ST",
    "caa": "Jumlah pembuluh darah utama (fluoroskopi)", "thall": "Hasil tes thalium",
}


@st.cache_resource
def muat_model():
    model = joblib.load("model/model_terbaik.joblib")
    fitur = joblib.load("model/kolom_fitur.joblib")
    info = joblib.load("model/info_model.joblib")
    return model, fitur, info


@st.cache_data
def muat_excel(path, **kwargs):
    if os.path.exists(path):
        return pd.read_excel(path, **kwargs)
    return None


model, fitur, info = muat_model()
df = muat_excel("output/dataset_bersih.xlsx")
nested = muat_excel("output/hasil_nested_cv.xlsx", index_col=0)
uji = muat_excel("output/hasil_evaluasi_data_uji.xlsx", index_col=0)
ranking = muat_excel("output/ranking_fitur.xlsx", index_col=0)

st.title("🫀 Prediksi Risiko Serangan Jantung")
st.caption("Final Project Data Mining dan Visualisasi · Kelompok 3 · "
           "Nur Habibah Putri Nastiti, Amanda Salsabiila Supriyatmo, Nanda Wardhana")

tab_ringkas, tab_eda, tab_model, tab_prediksi = st.tabs(
    ["Ringkasan", "Eksplorasi Data", "Perbandingan Model", "Simulasi Prediksi"])

# ---------------------------------------------------------------- Ringkasan
with tab_ringkas:
    st.subheader("Tentang aplikasi ini")
    st.write(
        "Aplikasi ini memanfaatkan data klinis dasar pasien untuk memprediksi apakah seorang pasien "
        "memiliki peluang serangan jantung yang tinggi atau rendah. Model dibangun dengan "
        "membandingkan tiga algoritma, yaitu Decision Tree, Random Forest, dan KNN, lalu model terbaik "
        f"({info['nama_model']}) dipakai untuk simulasi prediksi. Aplikasi ini merupakan alat bantu "
        "skrining awal berbasis pola statistik dan tidak menggantikan diagnosis tenaga medis."
    )
    if df is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Jumlah pasien", len(df))
        k2.metric("Risiko tinggi", f"{df['output'].mean():.1%}")
        k3.metric("Fitur dipakai model", len(fitur))
        k4.metric(f"ROC-AUC {info['nama_model']} (data uji)", f"{info['metrik_uji']['ROC-AUC']:.3f}")
    st.markdown("**Fitur yang dipakai model:** " + ", ".join(f"`{f}`" for f in fitur))

# ---------------------------------------------------------- Eksplorasi Data
with tab_eda:
    if df is None:
        st.warning("File output/dataset_bersih.xlsx tidak ditemukan.")
    else:
        d = df.copy()
        d["kelas"] = d["output"].map({0: "Risiko rendah", 1: "Risiko tinggi"})

        kiri, kanan = st.columns([1, 2])
        with kiri:
            hitung = d["kelas"].value_counts().reset_index()
            hitung.columns = ["kelas", "jumlah"]
            fig = px.pie(hitung, names="kelas", values="jumlah", hole=0.5,
                         color="kelas", color_discrete_map=WARNA, title="Distribusi kelas target")
            st.plotly_chart(fig, width="stretch")
        with kanan:
            var_num = st.selectbox("Variabel numerik", NUM_ALL,
                                   format_func=lambda c: f"{c} · {NAMA_VAR[c]}")
            fig = px.box(d, x="kelas", y=var_num, color="kelas", color_discrete_map=WARNA,
                         points="outliers", title=f"{var_num} berdasarkan kelas risiko")
            fig.update_layout(showlegend=False, xaxis_title="")
            st.plotly_chart(fig, width="stretch")

        kiri, kanan = st.columns(2)
        with kiri:
            var_cat = st.selectbox("Variabel kategorik", CAT_ALL,
                                   format_func=lambda c: f"{c} · {NAMA_VAR[c]}")
            prop = (d.groupby(var_cat)["output"].mean().reset_index()
                    .rename(columns={"output": "proporsi_risiko_tinggi"}))
            prop[var_cat] = prop[var_cat].astype(str)
            fig = px.bar(prop, x=var_cat, y="proporsi_risiko_tinggi",
                         title=f"Proporsi pasien berisiko tinggi per kategori {var_cat}",
                         color_discrete_sequence=[WARNA["Risiko tinggi"]])
            fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Risiko tinggi")
            st.plotly_chart(fig, width="stretch")
        with kanan:
            kor = d[NUM_ALL + CAT_ALL + ["output"]].corr().round(2)
            fig = px.imshow(kor, text_auto=True, color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Heatmap korelasi")
            st.plotly_chart(fig, width="stretch")

        with st.expander("Lihat dataset bersih"):
            st.dataframe(df, width="stretch")

# ------------------------------------------------------- Perbandingan Model
with tab_model:
    st.write(
        "Model terbaik dipilih berdasarkan F1 rata-rata dari nested cross validation pada data latih, "
        "karena estimasinya lebih stabil dibanding satu kali pengujian pada 60 pasien data uji."
    )
    if nested is not None:
        st.markdown("**Hasil nested cross validation (data latih)**")
        st.dataframe(nested.style.highlight_max(axis=0, color="#d9f0e8"), width="stretch")
    if uji is not None:
        st.markdown("**Hasil pada data uji (60 pasien)**")
        st.dataframe(uji.style.highlight_max(axis=0, color="#d9f0e8"), width="stretch")
        panjang = uji.reset_index().melt(id_vars=uji.index.name or "Model",
                                         var_name="Metrik", value_name="Nilai")
        fig = px.bar(panjang, x="Metrik", y="Nilai", color=uji.index.name or "Model",
                     barmode="group", title="Perbandingan metrik pada data uji",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")
    if ranking is not None and "rata_rata" in ranking.columns:
        r = ranking.reset_index().rename(columns={ranking.index.name or "index": "fitur"})
        r = r.sort_values("rata_rata", ascending=False)
        r["status"] = r["fitur"].apply(lambda f: "Dipakai" if f in fitur else "Tidak dipakai")
        fig = px.bar(r, x="rata_rata", y="fitur", color="status", orientation="h",
                     title="Rata-rata ranking fitur (semakin kecil semakin penting)",
                     color_discrete_map={"Dipakai": "#66c2a5", "Tidak dipakai": "#cccccc"})
        st.plotly_chart(fig, width="stretch")

# -------------------------------------------------------- Simulasi Prediksi
with tab_prediksi:
    st.write("Isi data klinis pasien di bawah ini, lalu tekan tombol prediksi.")

    def rentang(col, lo, hi):
        if df is not None and col in df:
            return float(df[col].min()), float(df[col].max()), float(df[col].median())
        return lo, hi, (lo + hi) / 2

    masukan = {}
    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)
        for i, f in enumerate(fitur):
            kol = c1 if i % 2 == 0 else c2
            label = f"{NAMA_VAR.get(f, f)} ({f})"
            if f == "exng":
                masukan[f] = kol.radio(label, [0, 1], horizontal=True,
                                       format_func=lambda v: "Ya" if v == 1 else "Tidak")
            elif f == "sex":
                masukan[f] = kol.radio(label, [0, 1], horizontal=True,
                                       format_func=lambda v: "Laki-laki" if v == 1 else "Perempuan")
            elif f == "fbs":
                masukan[f] = kol.radio(label, [0, 1], horizontal=True,
                                       format_func=lambda v: "Ya" if v == 1 else "Tidak")
            elif f in CAT_ALL:
                pilihan = sorted(df[f].unique().tolist()) if df is not None else [0, 1, 2, 3]
                masukan[f] = kol.selectbox(label, pilihan)
            elif f == "oldpeak":
                lo, hi, med = rentang(f, 0.0, 6.2)
                masukan[f] = kol.number_input(label, lo, hi, med, step=0.1)
            else:
                lo, hi, med = rentang(f, 0, 600)
                masukan[f] = kol.number_input(label, int(lo), int(hi), int(med), step=1)
        kirim = st.form_submit_button("Prediksi risiko", type="primary")

    if kirim:
        X_baru = pd.DataFrame([masukan])[fitur]
        prediksi = int(model.predict(X_baru)[0])
        peluang = float(model.predict_proba(X_baru)[0, 1])
        if prediksi == 1:
            st.error(f"Hasil: **Risiko tinggi** (probabilitas {peluang:.1%})")
        else:
            st.success(f"Hasil: **Risiko rendah** (probabilitas risiko tinggi {peluang:.1%})")
        st.progress(peluang)
        st.caption("Hasil ini hanya simulasi berbasis model statistik dan bukan diagnosis medis.")

import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CardioScope · Prediksi Resiko Serangan Jantung", layout="wide")

# ------------------------------------------------------------------ palet neon
BG, PANEL, TXT, DIM = "#FAFAF7", "#FFFFFF", "#1F2430", "#5B6070"
CYAN, VIOLET, PINK, AMBER, LIME = "#2E6F95", "#7A6A9A", "#B42318", "#B7862C", "#3B7D4F"
WARNA_KELAS = {"Resiko tinggi": PINK, "Resiko rendah": CYAN}
WARNA_MODEL = {"Decision Tree": AMBER, "Random Forest": CYAN, "KNN": VIOLET}

NUM_ALL = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
CAT_ALL = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]
NAMA = {
    "age": "Usia", "sex": "Jenis kelamin", "cp": "Tipe nyeri dada", "trtbps": "Tekanan darah istirahat",
    "chol": "Kolesterol", "fbs": "Gula darah puasa > 120", "restecg": "Hasil EKG istirahat",
    "thalachh": "Detak jantung maksimum", "exng": "Angina akibat olahraga", "oldpeak": "Depresi segmen ST",
    "slp": "Kemiringan segmen ST", "caa": "Pembuluh darah utama", "thall": "Hasil tes thalium",
}
SATUAN = {"thalachh": "bpm", "chol": "mg/dl", "oldpeak": "", "age": "tahun", "trtbps": "mmHg"}
BANTUAN = {
    "caa": "Jumlah pembuluh darah utama yang terlihat pada fluoroskopi.",
    "thall": "Kode hasil tes thalium pada dataset.",
    "thalachh": "Detak jantung maksimum yang dicapai saat tes.",
    "oldpeak": "Depresi segmen ST akibat olahraga dibanding saat istirahat.",
    "cp": "Kode tipe nyeri dada pada dataset.",
    "exng": "Apakah pasien mengalami angina yang dipicu olahraga.",
    "chol": "Kadar kolesterol serum.",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500..700&family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, p, label, li, input, button, textarea { font-family: 'Inter', sans-serif !important; }
.stApp { background: #FAFAF7; }
.block-container { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
#MainMenu, footer { visibility: hidden; }
h1, h2, h3 { font-family: 'Source Serif 4', Georgia, serif !important; }

.card, [class*="st-key-kartu"] { background: #FFFFFF; border: 1px solid #E3E1DA; border-radius: 10px; }
[class*="st-key-kartu"] { padding: 18px 18px !important; }

/* bagian pembuka */
.hero { display: grid; grid-template-columns: 1.1fr 1fr; gap: 40px; align-items: center; padding: 4px 0 30px; border-bottom: 1px solid #E3E1DA; margin-bottom: 22px; }
.kicker { font-size: .86rem; color: #5B6070; font-weight: 500; }
.hero .t { font-family: 'Source Serif 4', Georgia, serif; font-size: 3rem; font-weight: 700; line-height: 1.1; color: #1F2430; margin: 12px 0 14px; letter-spacing: -.5px; }
.hero .t span { color: #B42318; }
.hero .s { color: #4A4F5C; font-size: 1.04rem; line-height: 1.7; max-width: 560px; }
.team { margin-top: 18px; font-size: .9rem; color: #5B6070; line-height: 1.75; }
.team b { color: #1F2430; font-weight: 600; }
.panel { padding: 20px 22px; }
.panel-h { display: flex; justify-content: space-between; font-size: .86rem; color: #5B6070; font-weight: 500; }
.panel-h b { color: #1F2430; font-weight: 600; }
.ecgbox { margin: 12px 0 16px; border: 1px solid #E3E1DA; border-radius: 8px; background: #FCFCFA; height: 120px; overflow: hidden; }
.ecgbox svg { width: 100%; height: 100%; display: block; }
.vitals { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.vital { border: 1px solid #E3E1DA; border-radius: 8px; padding: 10px 14px; }
.vital .k { font-size: .8rem; color: #5B6070; }
.vital .v { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.8rem; font-weight: 700; color: #1F2430; line-height: 1.2; }

/* tab */
button[data-baseweb="tab"] p, [role="tab"] p { font-weight: 600; font-size: .98rem; }

/* judul bagian */
.sec { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.75rem; font-weight: 700; color: #1F2430; margin: 14px 0 4px; }
.sub { color: #5B6070; font-size: 1rem; line-height: 1.65; margin-bottom: 18px; max-width: 820px; }
.cards { display: grid; gap: 14px; }
.c4 { grid-template-columns: repeat(4, 1fr); }
.c3 { grid-template-columns: repeat(3, 1fr); }
.find { padding: 18px 20px; }
.find .h { font-weight: 600; color: #1F2430; font-size: 1rem; margin-bottom: 6px; }
.find .big { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.9rem; font-weight: 700; color: #B42318; display: block; margin-bottom: 4px; }
.find .d { color: #4A4F5C; font-size: .93rem; line-height: 1.55; }
.road { display: grid; grid-template-columns: repeat(6, 1fr); }
.node { padding: 16px 16px; border-right: 1px solid #E3E1DA; }
.node:last-child { border-right: none; }
.node .o { font-size: .8rem; font-weight: 600; color: #B42318; margin-bottom: 6px; }
.node .n { font-weight: 600; color: #1F2430; font-size: .98rem; }
.node .x { color: #5B6070; font-size: .86rem; margin-top: 2px; }
.warn { margin-top: 20px; padding: 14px 18px; background: #FFFFFF; border: 1px solid #E3E1DA; border-left: 3px solid #B42318; color: #1F2430; font-size: .95rem; line-height: 1.6; }

/* papan skor */
.score { padding: 18px 20px; }
.score.win { border: 1.5px solid #1F2430; }
.score .top { display: flex; justify-content: space-between; align-items: center; }
.score .nm { font-family: 'Source Serif 4', Georgia, serif; font-weight: 700; font-size: 1.25rem; }
.best { font-size: .78rem; font-weight: 600; color: #FFFFFF; background: #1F2430; border-radius: 4px; padding: 2px 8px; }
.bar { margin-top: 12px; }
.bar .lb { display: flex; justify-content: space-between; font-size: .88rem; color: #5B6070; margin-bottom: 4px; }
.bar .lb b { color: #1F2430; font-variant-numeric: tabular-nums; }
.track { height: 8px; border-radius: 4px; background: #EEECE6; overflow: hidden; }
.fill { height: 100%; border-radius: 4px; }

/* hasil prediksi */
.verdict { padding: 22px 24px; }
.verdict .lab { font-size: .88rem; color: #5B6070; }
.verdict .lab b { color: #1F2430; }
.verdict .res { font-family: 'Source Serif 4', Georgia, serif; font-size: 2.4rem; font-weight: 700; line-height: 1.1; margin: 4px 0 12px; }
.verdict .d { color: #4A4F5C; line-height: 1.6; font-size: .98rem; }
.pbar { height: 10px; border-radius: 5px; background: #EEECE6; overflow: hidden; margin: 6px 0 14px; }
.pbar i { display: block; height: 100%; }
.pct { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 14px; }
.pct div { border: 1px solid #E3E1DA; border-radius: 6px; padding: 8px 10px; font-size: .86rem; color: #4A4F5C; line-height: 1.45; }
.pct b { color: #1F2430; }
.foot { text-align: center; color: #8A8E99; font-size: .85rem; margin-top: 40px; padding-top: 18px; border-top: 1px solid #E3E1DA; }
label, [data-testid="stWidgetLabel"] p { color: #1F2430 !important; font-weight: 600 !important; }
@media (max-width: 960px) { .hero, .c4, .c3, .road { grid-template-columns: 1fr; } .hero .t { font-size: 2.3rem; } .node { border-right: none; border-bottom: 1px solid #E3E1DA; } }
</style>
"""

ECG_PATH = ("M0 95 H70 L82 95 L92 75 L104 95 L120 95 L134 20 L150 160 L164 95 L190 95 L206 70 L226 95 H300 "
            "L312 95 L322 75 L334 95 L350 95 L364 20 L380 160 L394 95 L420 95 L436 70 L456 95 H530 "
            "L542 95 L552 75 L564 95 L580 95 L594 20 L610 160 L624 95 L650 95 L666 70 L686 95 H760 "
            "L772 95 L782 75 L794 95 L810 95 L824 20 L840 160 L854 95 L880 95 L896 70 L916 95 H990 "
            "L1002 95 L1012 75 L1024 95 L1040 95 L1054 20 L1070 160 L1084 95 L1110 95 L1126 70 L1146 95 H1220")
def html(s):
    """Tulis HTML tanpa indentasi supaya tidak dibaca sebagai blok kode markdown."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def gaya(fig, tinggi=380, judul=None):
    fig.update_layout(
        title=dict(text=judul, font=dict(family="Source Serif 4, Georgia, serif", size=19, color=TXT), x=0.01) if judul else None,
        font=dict(family="Inter, sans-serif", color="#3A3F4B", size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=tinggi, margin=dict(l=10, r=10, t=56 if judul else 16, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, title=None),
        hoverlabel=dict(bgcolor=PANEL, bordercolor="#C9C6BD", font=dict(color=TXT, family="Inter")),
    )
    fig.update_xaxes(gridcolor="#ECEAE4", zeroline=False, linecolor="#C9C6BD")
    fig.update_yaxes(gridcolor="#ECEAE4", zeroline=False, linecolor="#C9C6BD")
    return fig


@st.cache_resource
def muat_model():
    return (joblib.load("model/model_terbaik.joblib"), joblib.load("model/kolom_fitur.joblib"),
            joblib.load("model/info_model.joblib"))


@st.cache_data
def muat_excel(path, **kwargs):
    return pd.read_excel(path, **kwargs) if os.path.exists(path) else None


model, fitur, info = muat_model()
df = muat_excel("output/dataset_bersih.xlsx")
nested = muat_excel("output/hasil_nested_cv.xlsx", index_col=0)
uji = muat_excel("output/hasil_evaluasi_data_uji.xlsx", index_col=0)
ranking = muat_excel("output/ranking_fitur.xlsx", index_col=0)

html(CSS)

# ------------------------------------------------------------------------- hero
n_pasien = len(df) if df is not None else 296
auc_uji = info["metrik_uji"].get("ROC-AUC", 0)
html(f"""
<div class="hero">
<div>
<div class="kicker">Final Project Data Mining dan Visualisasi · Kelas C · Kelompok 1</div>
<div class="t">Baca resiko jantung <span>sebelum terlambat.</span></div>
<div class="s">Seberapa banyak sih yang bisa dibaca dari hasil pemeriksaan kesehatan rutin? CardioScope mencoba menjawabnya dengan Random Forest, model terbaik setelah kami bandingkan dengan Decision Tree dan KNN. Cukup isi tujuh data klinis, dan perkiraan resikonya langsung muncul.</div>
<div class="team"><b>Disusun oleh</b><br>Nur Habibah Putri Nastiti (5003241158)<br>Amanda Salsabiila Supriyatmo (5003241174)<br>Nanda Wardhana (5003241205)</div>
</div>
<div class="card panel">
<div class="panel-h"><b>CardioScope</b><span>Ringkasan analisis</span></div>
<div class="ecgbox"><svg viewBox="0 0 1220 180" preserveAspectRatio="none" aria-label="Ilustrasi garis rekam jantung"><path d="{ECG_PATH}" fill="none" stroke="#B42318" stroke-width="2.5" stroke-linejoin="round"/></svg></div>
<div class="vitals">
<div class="vital"><div class="k">Pasien</div><div class="v">{n_pasien}</div></div>
<div class="vital"><div class="k">Fitur dipakai</div><div class="v">{len(fitur)}</div></div>
<div class="vital"><div class="k">ROC-AUC data uji</div><div class="v">{auc_uji:.3f}</div></div>
</div>
</div>
</div>
""")


tab1, tab_story, tab2, tab3, tab4, tab_why = st.tabs(["Ringkasan", "Cerita Data", "Eksplorasi", "Model", "Simulasi", "Kenapa?"])

# --------------------------------------------------------------------- Ringkasan
with tab1:
    html('<div class="sec">Dari data mentah ke prediksi</div>'
         '<div class="sub">Gimana sih caranya data mentah bisa berubah jadi prediksi? Berikut enam tahap yang kami lalui. Data uji sengaja kami sisihkan sejak awal supaya hasil evaluasinya tetap jujur.</div>')
    html("""
<div class="card" style="padding:26px 18px 22px"><div class="road">
<div class="node"><div class="o">01</div><div class="n">Preprocessing</div><div class="x">303 → 296 pasien</div></div>
<div class="node"><div class="o">02</div><div class="n">Eksplorasi</div><div class="x">Grafik dan uji statistik</div></div>
<div class="node"><div class="o">03</div><div class="n">Seleksi fitur</div><div class="x">13 → 7 fitur</div></div>
<div class="node"><div class="o">04</div><div class="n">Pemodelan</div><div class="x">3 model, nested CV</div></div>
<div class="node"><div class="o">05</div><div class="n">Evaluasi</div><div class="x">60 pasien data uji</div></div>
<div class="node"><div class="o">06</div><div class="n">Deployment</div><div class="x">Aplikasi ini</div></div>
</div></div>
""")
    html('<div class="sec">Empat temuan yang paling menarik</div>')
    html("""
<div class="cards c4">
<div class="card find"><div class="h">Kelas seimbang</div><div class="d"><span class="big">54 : 46</span><br>perbandingan pasien resiko tinggi dan rendah, jadi tidak perlu oversampling.</div></div>
<div class="card find"><div class="h">Tiga variabel kunci</div><div class="d"><span class="big">caa · thall · cp</span><br>selalu muncul paling atas, baik di uji statistik, seleksi fitur, maupun pohon keputusan.</div></div>
<div class="card find"><div class="h">Juara tipis</div><div class="d"><span class="big">0,001</span><br>selisih F1 antara Random Forest dan KNN. Akhirnya ROC-AUC yang jadi penentu.</div></div>
<div class="card find"><div class="h">Plot twist</div><div class="d"><span class="big">158 bpm</span><br>rata-rata detak jantung maksimum pasien resiko tinggi. Justru lebih tinggi daripada pasien resiko rendah.</div></div>
</div>
""")
    html('<div class="warn"><div><b>Perlu diingat:</b> CardioScope hanyalah alat bantu screening berbasis pola statistik, bukan pengganti diagnosis dari tenaga medis.</div></div>')

# ------------------------------------------------------------------ Cerita Data
from scipy.stats import chi2_contingency  # noqa: E402

STORY_CSS = """
<style>
.chap { display: flex; align-items: baseline; gap: 12px; margin-bottom: 8px; }
.chap .no { font-size: .82rem; font-weight: 600; color: #B42318; white-space: nowrap; }
.chap .q { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.3rem; font-weight: 700; color: #1F2430; }
.ans { border-radius: 6px; padding: 12px 16px; margin: 10px 0 6px; font-size: .97rem; line-height: 1.6; color: #1F2430; }
.ans.ok { background: #EEF6F0; border: 1px solid #B9D8C1; }
.ans.no { background: #FBEEEC; border: 1px solid #EBC3BD; }
.prog { display: flex; gap: 6px; margin: 2px 0 6px; }
.prog span { flex: 1; height: 6px; border-radius: 3px; background: #E7E4DC; }
.prog span.on { background: #9AA0AC; }
.prog span.ok { background: #3B7D4F; }
.prog-l { font-size: .86rem; color: #5B6070; margin-bottom: 18px; }
.final { text-align: center; padding: 22px 20px; }
.final .big { font-family: 'Source Serif 4', Georgia, serif; font-size: 2.6rem; font-weight: 700; color: #1F2430; line-height: 1.1; }
.final .d { color: #4A4F5C; margin-top: 6px; font-size: 1rem; }
.why-h { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.2rem; font-weight: 700; color: #1F2430; margin-bottom: 4px; }
.why-s { color: #5B6070; font-size: .94rem; margin-bottom: 12px; line-height: 1.6; }
.votes { display: grid; grid-template-columns: repeat(20, 1fr); gap: 5px; margin: 12px 0 10px; }
.votes i { aspect-ratio: 1; border-radius: 50%; }
.vlegend { display: flex; gap: 18px; color: #4A4F5C; font-size: .9rem; flex-wrap: wrap; align-items: center; }
.vlegend b { color: #1F2430; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.path { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
.stepr { display: flex; align-items: center; gap: 12px; border: 1px solid #E3E1DA; border-radius: 6px; padding: 10px 14px; background: #FFFFFF; }
.stepr .k { font-size: .8rem; font-weight: 600; color: #5B6070; white-space: nowrap; }
.stepr .t { color: #1F2430; font-size: .96rem; }
.leaf { border-radius: 6px; padding: 12px 16px; font-weight: 600; color: #FFFFFF; }
</style>
"""


def cramers_v(data, col):
    tab = pd.crosstab(data[col], data["output"])
    chi2 = chi2_contingency(tab)[0]
    return float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))


def buka(no):
    st.session_state[f"open_{no}"] = True


def ulangi_cerita():
    for k in list(st.session_state.keys()):
        if k.startswith("tebak_") or k.startswith("open_"):
            del st.session_state[k]


def bab(no, pertanyaan, opsi, benar, tampil, insight):
    with st.container(key=f"kartu_bab{no}"):
        html(f'<div class="chap"><span class="no">Pertanyaan {no}</span><span class="q">{pertanyaan}</span></div>')
        terbuka = st.session_state.get(f"open_{no}", False)
        pilih = st.radio("Tebakanmu", opsi, index=None, key=f"tebak_{no}", horizontal=True,
                         disabled=terbuka, label_visibility="collapsed")
        if not terbuka:
            st.button("Lihat jawabannya", key=f"btn_{no}", on_click=buka, args=(no,), disabled=pilih is None)
            return
        ok = pilih == benar
        html(f'<div class="ans {"ok" if ok else "no"}">'
             f'<div><b>{"Yes, tebakanmu benar!" if ok else "Waduh, meleset!"}</b> Jawaban yang tepat adalah <b>{benar}</b>. {insight}</div></div>')
        tampil()


with tab_story:
    html(STORY_CSS)
    html('<div class="sec">Coba tebak dulu, baru lihat datanya</div>'
         '<div class="sub">Sebelum melihat grafiknya, coba tebak dulu jawabannya. Ada lima pertanyaan dari data 296 pasien, dan beberapa jawabannya mungkin bikin kamu kaget.</div>')
    if df is None:
        st.warning("File output/dataset_bersih.xlsx tidak ditemukan.")
    else:
        d = df.copy()
        d["kelas"] = d["output"].map({0: "Resiko rendah", 1: "Resiko tinggi"})
        KUNCI = {}
        total_bab = 5
        status = []
        for i in range(1, total_bab + 1):
            if st.session_state.get(f"open_{i}"):
                status.append("ok" if st.session_state.get(f"tebak_{i}") == st.session_state.get(f"kunci_{i}") else "on")
            else:
                status.append("")
        html('<div class="prog">' + "".join(f'<span class="{s}"></span>' for s in status) + '</div>'
             f'<div class="prog-l">{sum(1 for x in status if x)} dari {total_bab} pertanyaan sudah dijawab</div>')

        # Bab 1: komposisi kelas
        pct = d["output"].mean()
        opsi1 = {"Sekitar 25%": .25, "Sekitar 54%": .54, "Sekitar 80%": .80}
        b1 = min(opsi1, key=lambda k: abs(opsi1[k] - pct))
        st.session_state["kunci_1"] = b1

        def tampil1():
            hit = d["kelas"].value_counts().reindex(["Resiko tinggi", "Resiko rendah"])
            fig = go.Figure(go.Pie(labels=hit.index, values=hit.values, hole=.68, sort=False,
                                   marker=dict(colors=[PINK, CYAN], line=dict(color="#FFFFFF", width=3)),
                                   textinfo="percent", insidetextorientation="horizontal",
                                   textfont=dict(size=15, color="#FFFFFF", family="Inter")))
            st.plotly_chart(gaya(fig, 320), width="stretch")
        bab(1, f"Kira-kira, berapa persen dari {len(d)} pasien yang beresiko tinggi?", list(opsi1), b1, tampil1,
            f"Tepatnya {pct:.1%}. Proporsi kedua kelas cukup seimbang, jadi kami tidak perlu menyeimbangkan data dengan teknik seperti oversampling.")

        # Bab 2: usia
        m_hi, m_lo = d.loc[d.output == 1, "age"].mean(), d.loc[d.output == 0, "age"].mean()
        b2 = "Lebih muda" if m_hi < m_lo else "Lebih tua"
        st.session_state["kunci_2"] = b2

        def tampil2():
            fig = go.Figure()
            for kelas in ["Resiko tinggi", "Resiko rendah"]:
                fig.add_trace(go.Violin(y=d.loc[d.kelas == kelas, "age"], name=kelas, box_visible=True, meanline_visible=True,
                                        line_color=WARNA_KELAS[kelas], fillcolor=WARNA_KELAS[kelas], opacity=.55))
            fig.update_layout(showlegend=False, yaxis_title="Usia (tahun)")
            st.plotly_chart(gaya(fig, 320), width="stretch")
        bab(2, "Menurutmu, dibanding pasien resiko rendah, pasien resiko tinggi cenderung…", ["Lebih tua", "Lebih muda", "Sama saja"], b2, tampil2,
            f"Ternyata rata-rata usia pasien resiko tinggi {m_hi:.1f} tahun, sedangkan pasien resiko rendah {m_lo:.1f} tahun. Hasil ini memang di luar dugaan, jadi kami membacanya sebagai pola di dalam data, bukan hubungan sebab-akibat.")

        # Bab 3: detak jantung maksimum
        t_hi, t_lo = d.loc[d.output == 1, "thalachh"].mean(), d.loc[d.output == 0, "thalachh"].mean()
        b3 = "Lebih tinggi" if t_hi > t_lo else "Lebih rendah"
        st.session_state["kunci_3"] = b3

        def tampil3():
            fig = go.Figure()
            for kelas in ["Resiko tinggi", "Resiko rendah"]:
                fig.add_trace(go.Histogram(x=d.loc[d.kelas == kelas, "thalachh"], name=kelas, opacity=.7,
                                           marker=dict(color=WARNA_KELAS[kelas]), nbinsx=22))
            fig.update_layout(barmode="overlay", xaxis_title="Detak jantung maksimum (bpm)", yaxis_title="Jumlah pasien")
            st.plotly_chart(gaya(fig, 320), width="stretch")
        bab(3, "Kalau soal detak jantung maksimum, pasien resiko tinggi itu…", ["Lebih tinggi", "Lebih rendah"], b3, tampil3,
            f"Rata-ratanya {t_hi:.1f} bpm pada pasien resiko tinggi dan {t_lo:.1f} bpm pada pasien resiko rendah. Selisih sekitar {abs(t_hi - t_lo):.0f} denyut inilah yang membuat thalachh masuk ke dalam fitur model.")

        # Bab 4: variabel terkuat
        kandidat = [c for c in ["thall", "cp", "fbs", "sex"] if c in d.columns]
        nilai_v = {c: cramers_v(d, c) for c in kandidat}
        b4 = max(nilai_v, key=nilai_v.get)
        st.session_state["kunci_4"] = b4

        def tampil4():
            s = pd.Series(nilai_v).sort_values()
            fig = go.Figure(go.Bar(x=s.values, y=[f"{NAMA[c]} ({c})" for c in s.index], orientation="h",
                                   marker=dict(color=[CYAN if c == b4 else "#D9D6CE" for c in s.index], cornerradius=8),
                                   text=[f"{v:.3f}" for v in s.values], textposition="outside", cliponaxis=False))
            fig.update_xaxes(range=[0, .65], title="Cramer's V (kekuatan hubungan dengan target)")
            st.plotly_chart(gaya(fig, 300), width="stretch")
        bab(4, "Dari empat variabel ini, mana yang hubungannya paling kuat dengan resiko?", kandidat, b4, tampil4,
            f"{NAMA[b4]} ({b4}) punya nilai Cramer's V paling besar, yaitu {nilai_v[b4]:.3f}. Sebaliknya, gula darah puasa (fbs) hampir tidak berhubungan sama sekali dengan resiko.")

        # Bab 5: model juara
        if nested is not None and "f1" in nested.columns:
            b5 = nested["f1"].idxmax()
            st.session_state["kunci_5"] = b5

            def tampil5():
                met = [m for m in ["f1", "roc_auc", "recall"] if m in nested.columns]
                lbl = {"f1": "F1", "roc_auc": "ROC-AUC", "recall": "Recall"}
                fig = go.Figure()
                for nama in nested.index:
                    fig.add_trace(go.Bar(name=nama, x=[lbl[m] for m in met], y=[nested.loc[nama, m] for m in met],
                                         marker=dict(color=WARNA_MODEL.get(nama, TXT), cornerradius=8),
                                         text=[f"{nested.loc[nama, m]:.3f}" for m in met], textposition="outside", cliponaxis=False))
                fig.update_yaxes(range=[.7, 1])
                fig.update_layout(barmode="group")
                st.plotly_chart(gaya(fig, 340), width="stretch")
            selisih = abs(nested["f1"].nlargest(2).diff().iloc[-1])
            bab(5, "Terakhir, model mana yang menang di nested cross validation?", list(nested.index), b5, tampil5,
                f"Selisih F1-nya dengan peringkat kedua cuma {selisih:.3f}, jadi persaingannya sangat ketat. Akhirnya ROC-AUC yang jadi penentu, dan {b5} unggul di sana.")

        dibuka = sum(1 for i in range(1, total_bab + 1) if st.session_state.get(f"open_{i}"))
        benar_n = sum(1 for i in range(1, total_bab + 1) if st.session_state.get(f"open_{i}")
                      and st.session_state.get(f"tebak_{i}") == st.session_state.get(f"kunci_{i}"))
        if dibuka == total_bab:
            pesan = ("Keren, intuisimu hampir setajam model!" if benar_n >= 4 else
                     "Lumayan! Data memang sering bikin kejutan." if benar_n >= 2 else
                     "Banyak plot twist-nya, kan? Justru karena itulah analisis data diperlukan.")
            html(f'<div class="card final"><div class="big">{benar_n}/{total_bab}</div><div class="d">{pesan}</div></div>')
        st.button("Main lagi dari awal", on_click=ulangi_cerita)


# -------------------------------------------------------------------- Eksplorasi
with tab2:
    if df is None:
        st.warning("File output/dataset_bersih.xlsx tidak ditemukan.")
    else:
        d = df.copy()
        d["kelas"] = d["output"].map({0: "Resiko rendah", 1: "Resiko tinggi"})
        html('<div class="sec">Yuk, lihat datanya lebih dekat</div>'
             '<div class="sub">Pilih variabel yang ingin kamu lihat, lalu arahkan kursor ke grafik untuk melihat detail angkanya.</div>')

        k1, k2 = st.columns([1, 1.7], gap="large")
        with k1:
            with st.container(key="kartu_donut"):
                hit = d["kelas"].value_counts().reindex(["Resiko tinggi", "Resiko rendah"])
                fig = go.Figure(go.Pie(labels=hit.index, values=hit.values, hole=.7, sort=False,
                                       marker=dict(colors=[PINK, CYAN], line=dict(color="#FFFFFF", width=3)),
                                       textinfo="percent", textfont=dict(size=15, color="#FFFFFF", family="Inter")))
                fig.add_annotation(text=f"<b style='font-size:30px'>{len(d)}</b><br>pasien", showarrow=False,
                                   font=dict(family="Source Serif 4", size=15, color=TXT))
                st.plotly_chart(gaya(fig, 420, "Komposisi kelas"), width="stretch")
        with k2:
            with st.container(key="kartu_violin"):
                v = st.selectbox("Variabel numerik", NUM_ALL, index=3, format_func=lambda c: f"{NAMA[c]} ({c})")
                fig = go.Figure()
                for kelas in ["Resiko tinggi", "Resiko rendah"]:
                    s = d.loc[d["kelas"] == kelas, v]
                    fig.add_trace(go.Violin(y=s, name=kelas, box_visible=True, meanline_visible=True,
                                            line_color=WARNA_KELAS[kelas], fillcolor=WARNA_KELAS[kelas],
                                            opacity=.55, points="outliers", marker=dict(size=5)))
                fig.update_layout(showlegend=False, yaxis_title=f"{NAMA[v]} {SATUAN.get(v, '')}".strip(), violingap=.35)
                st.plotly_chart(gaya(fig, 340, f"Sebaran {NAMA[v].lower()} per kelas"), width="stretch")

        k3, k4 = st.columns([1.2, 1], gap="large")
        with k3:
            with st.container(key="kartu_korelasi"):
                kor = d[NUM_ALL + CAT_ALL + ["output"]].corr()["output"].drop("output").sort_values()
                fig = go.Figure(go.Bar(x=kor.values, y=[f"{NAMA[i]} ({i})" for i in kor.index], orientation="h",
                                       marker=dict(color=[PINK if x > 0 else CYAN for x in kor.values], cornerradius=8),
                                       text=[f"{x:+.2f}" for x in kor.values], textposition="outside", cliponaxis=False))
                fig.update_xaxes(range=[-0.65, 0.65], title="Korelasi dengan target (merah = searah, biru = berlawanan)")
                st.plotly_chart(gaya(fig, 470, "Variabel mana yang paling berkorelasi dengan target?"), width="stretch")
        with k4:
            with st.container(key="kartu_kategori"):
                c = st.selectbox("Variabel kategorik", CAT_ALL, index=6, format_func=lambda x: f"{NAMA[x]} ({x})")
                p = d.groupby(c)["output"].agg(["mean", "count"]).reset_index()
                fig = go.Figure(go.Bar(x=p[c].astype(str), y=p["mean"],
                                       marker=dict(color=p["mean"], colorscale=[[0, CYAN], [1, PINK]], cmin=0, cmax=1, cornerradius=10),
                                       text=[f"{m:.0%}" for m in p["mean"]], textposition="outside", cliponaxis=False,
                                       customdata=p["count"], hovertemplate="Kategori %{x}<br>Resiko tinggi %{y:.0%}<br>n = %{customdata}<extra></extra>"))
                fig.update_xaxes(type="category", title=f"Kategori {c}")
                fig.update_yaxes(tickformat=".0%", range=[0, 1.15], title="Proporsi resiko tinggi")
                st.plotly_chart(gaya(fig, 380, "Proporsi pasien resiko tinggi di tiap kategori"), width="stretch")

        with st.expander("Lihat heatmap korelasi lengkap dan dataset bersih"):
            kor_all = d[NUM_ALL + CAT_ALL + ["output"]].corr()
            fig = go.Figure(go.Heatmap(z=kor_all.values, x=kor_all.columns, y=kor_all.index, zmin=-1, zmax=1,
                                       colorscale=[[0, CYAN], [.5, PANEL], [1, PINK]], xgap=2, ygap=2,
                                       text=kor_all.round(2).values, texttemplate="%{text}", textfont=dict(size=10)))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(gaya(fig, 520), width="stretch")
            st.dataframe(df, width="stretch", hide_index=True)

# ------------------------------------------------------------------------- Model
with tab3:
    html('<div class="sec">Jadi, model mana yang terbaik?</div>'
         '<div class="sub">Pemenangnya kami tentukan dari nested cross validation di data latih. Alasannya sederhana: hasilnya lebih stabil dibanding satu kali pengujian pada 60 pasien.</div>')
    if nested is not None:
        juara = nested["f1"].idxmax()
        kartu = ""
        for nama in ["Decision Tree", "Random Forest", "KNN"]:
            if nama not in nested.index:
                continue
            r = nested.loc[nama]
            w = WARNA_MODEL[nama]
            bars = "".join(
                f'<div class="bar"><div class="lb"><span>{lbl}</span><b>{r[k]:.3f}</b></div>'
                f'<div class="track"><div class="fill" style="width:{r[k]*100:.1f}%;background:{w}"></div></div></div>'
                for i, (lbl, k) in enumerate([("F1", "f1"), ("ROC-AUC", "roc_auc"), ("Recall", "recall"), ("Accuracy", "accuracy")]) if k in r)
            menang = nama == juara
            kartu += (f'<div class="card score{" win" if menang else ""}"><div class="top">'
                      f'<div class="nm" style="color:{w}">{nama}</div>{"<span class=best>Terbaik</span>" if menang else ""}</div>{bars}</div>')
        html(f'<div class="cards c3">{kartu}</div>')
        st.write("")

        k1, k2 = st.columns(2, gap="large")
        with k1:
            with st.container(key="kartu_radar"):
                met = [m for m in ["accuracy", "precision", "recall", "f1", "roc_auc"] if m in nested.columns]
                lbl = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
                fig = go.Figure()
                for nama in nested.index:
                    vals = [nested.loc[nama, m] for m in met]
                    fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=[lbl[m] for m in met] + [lbl[met[0]]],
                                                  name=nama, fill="toself", line=dict(color=WARNA_MODEL.get(nama, TXT), width=3),
                                                  opacity=.55))
                fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                             radialaxis=dict(range=[.75, .95], gridcolor="#E2DFD8", tickfont=dict(size=10), angle=90),
                                             angularaxis=dict(gridcolor="#E2DFD8", tickfont=dict(size=13, color=TXT))))
                st.plotly_chart(gaya(fig, 440, "Radar nested CV"), width="stretch")
        with k2:
            with st.container(key="kartu_dumbbell"):
                if uji is not None and "F1" in uji.columns:
                    fig = go.Figure()
                    for nama in ["Decision Tree", "Random Forest", "KNN"]:
                        if nama in nested.index and nama in uji.index:
                            a, b = nested.loc[nama, "f1"], uji.loc[nama, "F1"]
                            fig.add_trace(go.Scatter(x=[b, a], y=[nama, nama], mode="lines", showlegend=False,
                                                     line=dict(color="#CFCBC2", width=6)))
                    for lab, src, col, sym in [("Nested CV (236 pasien)", nested["f1"], CYAN, "circle"),
                                               ("Data uji (60 pasien)", uji["F1"], PINK, "diamond")]:
                        fig.add_trace(go.Scatter(x=src.values, y=src.index, mode="markers+text", name=lab,
                                                 marker=dict(size=20, color=col, symbol=sym, line=dict(color=BG, width=2)),
                                                 text=[f"{x:.3f}" for x in src.values], textposition="top center",
                                                 textfont=dict(color=col, family="Inter")))
                    fig.update_xaxes(range=[.72, .9], title="F1-score")
                    st.plotly_chart(gaya(fig, 440, "F1: nested CV vs data uji"), width="stretch")
                    st.caption("Skor di data uji memang turun, tapi selisih antarmodelnya cuma 1 sampai 2 pasien. Di data uji, satu pasien setara dengan sekitar 1,7% accuracy.")

    if ranking is not None and "rata_rata" in ranking.columns:
        with st.container(key="kartu_ranking"):
            r = ranking.reset_index().rename(columns={ranking.index.name or "index": "fitur"}).sort_values("rata_rata", ascending=False)
            fig = go.Figure(go.Bar(x=r["rata_rata"], y=[f"{NAMA.get(f, f)} ({f})" for f in r["fitur"]], orientation="h",
                                   marker=dict(color=[CYAN if f in fitur else "#E2DFD8" for f in r["fitur"]], cornerradius=8),
                                   text=["dipakai" if f in fitur else "" for f in r["fitur"]], textposition="inside",
                                   insidetextfont=dict(color="#FFFFFF", family="Inter")))
            fig.update_xaxes(title="Rata-rata ranking: semakin pendek semakin penting")
            st.plotly_chart(gaya(fig, 470, "Hasil seleksi fitur: 7 fitur terpilih"), width="stretch")

# --------------------------------------------------------------- Simulasi Live
with tab4:
    html('<div class="sec">Coba sendiri, yuk!</div>'
         '<div class="sub">Atur nilai klinis pasien di sebelah kiri. Tanpa perlu menekan tombol apa pun, model akan langsung menghitung ulang hasilnya.</div>')

    def info_kol(col, lo, hi, med):
        if df is not None and col in df:
            return float(df[col].min()), float(df[col].max()), float(df[col].median())
        return lo, hi, med

    def opsi(col):
        return sorted(int(v) for v in df[col].unique()) if df is not None else [0, 1, 2, 3]

    BAWAAN = {}
    for f in fitur:
        if f in CAT_ALL:
            BAWAAN[f] = int(df[f].mode()[0]) if df is not None else 0
        else:
            lo, hi, med = info_kol(f, 0, 600, 100)
            BAWAAN[f] = round(med, 1) if f == "oldpeak" else int(med)
    PROFIL = {
        "Contoh pasien A": {"caa": 0, "thall": 2, "thalachh": 172, "oldpeak": 0.0, "cp": 2, "exng": 0, "chol": 230},
        "Contoh pasien B": {"caa": 2, "thall": 3, "thalachh": 125, "oldpeak": 2.6, "cp": 0, "exng": 1, "chol": 285},
        "Kembali ke nilai median": BAWAAN,
    }
    for f, v in BAWAAN.items():
        st.session_state.setdefault(f"sim_{f}", v)

    def set_profil(nama):
        for k, v in PROFIL[nama].items():
            if k in fitur:
                st.session_state[f"sim_{k}"] = v

    pc = st.columns(len(PROFIL) + 2)
    for i, nama in enumerate(PROFIL):
        pc[i].button(nama, on_click=set_profil, args=(nama,), width="stretch")

    kiri, kanan = st.columns([1, 1.15], gap="large")
    masukan = {}
    with kiri:
        with st.container(key="kartu_input"):
            for f in fitur:
                label = f"{NAMA.get(f, f)} ({f})"
                key = f"sim_{f}"
                if f in ("exng", "fbs", "sex"):
                    teks = {"exng": ("Tidak", "Ya"), "fbs": ("Tidak", "Ya"), "sex": ("Perempuan", "Laki-laki")}[f]
                    if hasattr(st, "segmented_control"):
                        val = st.segmented_control(label, [0, 1], key=key, format_func=lambda v, t=teks: t[v], help=BANTUAN.get(f))
                    else:
                        val = st.radio(label, [0, 1], key=key, horizontal=True, format_func=lambda v, t=teks: t[v], help=BANTUAN.get(f))
                elif f in CAT_ALL:
                    if hasattr(st, "segmented_control"):
                        val = st.segmented_control(label, opsi(f), key=key, help=BANTUAN.get(f))
                    else:
                        val = st.radio(label, opsi(f), key=key, horizontal=True, help=BANTUAN.get(f))
                elif f == "oldpeak":
                    lo, hi, _ = info_kol(f, 0.0, 6.2, 0.8)
                    val = st.slider(label, float(lo), float(hi), step=0.1, key=key, help=BANTUAN.get(f))
                else:
                    lo, hi, _ = info_kol(f, 0, 600, 100)
                    val = st.slider(label, int(lo), int(hi), step=1, key=key,
                                    help=f"{BANTUAN.get(f, '')} Satuan: {SATUAN.get(f, '-')}.")
                masukan[f] = BAWAAN[f] if val is None else val

    X_baru = pd.DataFrame([masukan])[fitur]
    peluang = float(model.predict_proba(X_baru)[0, 1])
    tinggi = int(model.predict(X_baru)[0]) == 1
    warna = PINK if tinggi else LIME

    with kanan:
        persen = []
        if df is not None:
            for f in [x for x in fitur if x in NUM_ALL]:
                q = (df[f] < masukan[f]).mean()
                persen.append(f"<div>{NAMA[f]} <b>{masukan[f]:g}</b> berada di atas <b>{q:.0%}</b> pasien di data</div>")
        pesan = ("Pola klinis pasien ini mirip dengan pasien beresiko tinggi di dataset. Sebaiknya segera dikonsultasikan ke tenaga medis."
                 if tinggi else "Pola klinis pasien ini lebih mirip dengan pasien beresiko rendah di dataset. Meski begitu, tetap jaga pola hidup sehat, ya.")
        html(f"""
<div class="card verdict" style="border-top:4px solid {warna}">
<div class="lab">Hasil prediksi {info['nama_model']}</div>
<div class="res" style="color:{warna}">{"Resiko tinggi" if tinggi else "Resiko rendah"}</div>
<div class="lab">Probabilitas resiko tinggi: <b>{peluang:.0%}</b></div>
<div class="pbar"><i style="width:{peluang * 100:.0f}%;background:{warna}"></i></div>
<div class="d">{pesan}</div>
<div class="pct">{''.join(persen)}</div>
<div class="d" style="margin-top:14px;font-size:.9rem;color:#5B6070">Penasaran kenapa hasilnya begini? Cek tab <b>Kenapa?</b></div>
</div>
""")

        with st.container(key="kartu_whatif"):
            num_fitur = [x for x in fitur if x in NUM_ALL]
            if num_fitur:
                pilih = st.selectbox("Kalau nilai ini diubah, apa yang terjadi?", num_fitur, format_func=lambda c: f"{NAMA[c]} ({c})")
                lo, hi, _ = info_kol(pilih, 0, 600, 100)
                grid = np.linspace(lo, hi, 60)
                X_grid = pd.concat([X_baru] * len(grid), ignore_index=True)
                X_grid[pilih] = grid
                kurva = model.predict_proba(X_grid[fitur])[:, 1]
                fig = go.Figure()
                fig.add_hrect(y0=.5, y1=1, fillcolor=PINK, opacity=.07, line_width=0)
                fig.add_trace(go.Scatter(x=grid, y=kurva, mode="lines", line=dict(color=CYAN, width=4, shape="spline"),
                                         fill="tozeroy", fillcolor="rgba(46,111,149,.10)", name="Probabilitas",
                                         hovertemplate=f"{NAMA[pilih]} %{{x:.1f}}<br>Resiko %{{y:.0%}}<extra></extra>"))
                fig.add_trace(go.Scatter(x=[masukan[pilih]], y=[peluang], mode="markers", name="Pasien ini",
                                         marker=dict(size=18, color=warna, line=dict(color=BG, width=3))))
                fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Probabilitas resiko tinggi")
                fig.update_xaxes(title=f"{NAMA[pilih]} {SATUAN.get(pilih, '')}".strip())
                fig.update_layout(showlegend=False)
                st.plotly_chart(gaya(fig, 320), width="stretch")
                st.caption("Nilai lainnya dibuat tetap, hanya variabel yang dipilih yang digeser. Area berwarna merah muda menandakan zona resiko tinggi.")
    st.caption("Hasil ini merupakan simulasi berbasis model statistik dan bukan diagnosis medis.")

# ---------------------------------------------------------------------- Kenapa?
with tab_why:
    html(STORY_CSS)
    html('<div class="sec">Kenapa model memutuskan begitu?</div>'
         '<div class="sub">Bagian ini membedah data pasien yang sedang kamu atur di tab Simulasi. Kalau ingin mencoba pasien lain, ubah nilainya di sana lalu kembali ke sini.</div>')

    ringkas = " · ".join(f"{k} = {v:g}" for k, v in masukan.items())
    html(f'<div class="card" style="padding:14px 18px;margin-bottom:20px;font-size:.92rem;color:#4A4F5C">'
         f'<b>Pasien saat ini:</b> {ringkas} &nbsp;|&nbsp; <span style="color:{warna}">resiko tinggi {peluang:.0%}</span></div>')

    k1, k2 = st.columns([1.1, 1], gap="large")
    with k1:
        with st.container(key="kartu_kontrib"):
            html('<div class="why-h">Fitur mana yang paling berpengaruh?</div>'
                 '<div class="why-s">Gimana cara mengukurnya? Setiap fitur pasien ini kami ganti satu per satu dengan nilai seluruh pasien di data, lalu kami lihat seberapa jauh probabilitasnya berubah. '
                 'Batang merah berarti fitur tersebut menaikkan resiko, sedangkan batang biru menurunkannya.</div>')
            if df is not None:
                basis = df[fitur].reset_index(drop=True)
                kontrib = {}
                for f in fitur:
                    Xr = pd.concat([X_baru] * len(basis), ignore_index=True)
                    Xr[f] = basis[f].values
                    kontrib[f] = peluang - float(model.predict_proba(Xr[fitur])[:, 1].mean())
                s = pd.Series(kontrib).sort_values()
                fig = go.Figure(go.Bar(
                    x=s.values * 100, y=[f"{NAMA.get(f, f)} = {masukan[f]:g}" for f in s.index], orientation="h",
                    marker=dict(color=[PINK if v > 0 else CYAN for v in s.values], cornerradius=8),
                    text=[f"{v * 100:+.1f}" for v in s.values], textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}<br>pengaruh %{x:+.1f} poin persen<extra></extra>"))
                lim = max(5, float(np.abs(s.values).max() * 100) * 1.8)
                fig.update_yaxes(ticksuffix="   ")
                fig.update_xaxes(range=[-lim, lim], title="Perubahan probabilitas (poin persen)", zeroline=True,
                                 zerolinecolor="#9A9A9A")
                st.plotly_chart(gaya(fig, 400), width="stretch")
                top = s.abs().idxmax()
                arah = "menaikkan" if s[top] > 0 else "menurunkan"
                st.caption(f"Untuk pasien ini, pengaruh terbesar datang dari {NAMA.get(top, top)} ({top} = {masukan[top]:g}), "
                           f"yang {arah} resiko sekitar {abs(s[top]) * 100:.1f} poin persen.")

    with k2:
        with st.container(key="kartu_vote"):
            html('<div class="why-h">Gimana pohon-pohon di Random Forest memilih?</div>'
                 '<div class="why-s">Random Forest terdiri dari banyak pohon keputusan yang masing-masing memberi suara. Setiap titik di bawah mewakili satu pohon, '
                 'dan warnanya menunjukkan ke arah mana pohon itu condong untuk pasien ini.</div>')
            if hasattr(model, "estimators_"):
                arr = X_baru[fitur].values
                cond = [float(t.predict_proba(arr)[0, -1]) for t in model.estimators_]
                n_hi = sum(1 for c in cond if c > .5)
                titik = "".join(
                    f'<i style="background:{PINK if c > .5 else CYAN};opacity:{.45 + .55 * abs(c - .5) * 2:.2f}"></i>'
                    for j, c in enumerate(cond))
                html(f'<div class="votes">{titik}</div>'
                     f'<div class="vlegend"><span><span class="sw" style="background:{PINK}"></span>condong resiko tinggi: <b>{n_hi}</b></span>'
                     f'<span><span class="sw" style="background:{CYAN}"></span>condong resiko rendah: <b>{len(cond) - n_hi}</b></span>'
                     f'<span>dari <b>{len(cond)}</b> pohon</span></div>')
                st.caption("Probabilitas akhirnya adalah rata-rata keyakinan semua pohon. Makin pudar warna titiknya, makin ragu pohon tersebut.")
            else:
                st.info("Model akhir bukan Random Forest, jadi visual voting tidak tersedia.")

    if hasattr(model, "estimators_"):
        with st.container(key="kartu_path"):
            html('<div class="why-h">Ikuti perjalanan pasien di satu pohon</div>'
                 '<div class="why-s">Pilih nomor pohon, lalu lihat pertanyaan apa saja yang dilewati pasien ini sampai pohon tersebut mengambil keputusan.</div>')
            no = st.slider("Nomor pohon", 1, len(model.estimators_), 1, key="no_pohon")
            pohon = model.estimators_[no - 1].tree_
            x = X_baru[fitur].values[0]
            node, langkah = 0, []
            while pohon.children_left[node] != -1:
                fi, thr = pohon.feature[node], pohon.threshold[node]
                nama_f = fitur[fi]
                kiri = x[fi] <= thr
                langkah.append(f'<div class="stepr"><span class="k">Langkah {len(langkah) + 1}</span>'
                               f'<span class="t">Apakah <b>{nama_f}</b> ≤ <b>{thr:.2f}</b>? Pasien punya <b>{x[fi]:g}</b> → '
                               f'<b>{"ya" if kiri else "tidak"}</b></span></div>')
                node = pohon.children_left[node] if kiri else pohon.children_right[node]
            v = pohon.value[node][0]
            p_leaf = float(v[-1] / v.sum()) if v.sum() > 0 else 0.0
            warna_leaf = PINK if p_leaf > .5 else CYAN
            html('<div class="path">' + "".join(langkah) +
                 f'<div class="leaf" style="background:{warna_leaf}">'
                 f'Keputusan pohon #{no}: {p_leaf:.0%} pasien serupa beresiko tinggi → {"Resiko tinggi" if p_leaf > .5 else "Resiko rendah"}</div></div>')


html('<div class="foot">Kelompok 1 · Final Project Data Mining dan Visualisasi · Kelas C</div>')

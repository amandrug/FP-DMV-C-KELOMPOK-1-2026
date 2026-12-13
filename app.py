import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CardioScope · Prediksi Resiko Serangan Jantung", layout="wide")

# ------------------------------------------------------------------ palet neon
BG, PANEL, TXT, DIM = "#09090B", "#111114", "#F4F4F5", "#A1A1AA"
CYAN, VIOLET, PINK, AMBER, LIME = "#60A5FA", "#C084FC", "#F43F5E", "#FBBF24", "#60A5FA"
WARNA_KELAS = {"Resiko tinggi": PINK, "Resiko rendah": CYAN}
WARNA_MODEL = {"Decision Tree": AMBER, "Random Forest": PINK, "KNN": VIOLET}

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
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@500;600&display=swap');
@property --n { syntax: '<integer>'; initial-value: 0; inherits: false; }
html, body, .stApp, p, label, li, input, button, textarea, h1, h2, h3 { font-family: 'Geist', 'Inter', sans-serif !important; }
.stApp { background: #09090B; }
.block-container { max-width: 1200px; padding-top: 1.6rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
#MainMenu, footer { visibility: hidden; }

/* animasi halus, sekali jalan */
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { transform: scaleX(0); } }
@keyframes draw { to { stroke-dashoffset: 0; } }
@keyframes count { from { --n: 0; } to { --n: var(--to); } }
.rise { animation: rise .6s cubic-bezier(.2,.7,.2,1) both; }
.d1 { animation-delay: .06s; } .d2 { animation-delay: .12s; } .d3 { animation-delay: .18s; } .d4 { animation-delay: .24s; } .d5 { animation-delay: .3s; }
.count { animation: count 1.4s cubic-bezier(.2,.7,.2,1) both; counter-reset: n var(--n); }
.count::after { content: counter(n); }

/* kartu */
.card, [class*="st-key-kartu"] { background: #111114; border: 1px solid #232329; border-radius: 16px;
  box-shadow: 0 1px 2px rgba(0,0,0,.35), 0 1px 1px rgba(0,0,0,.2); }
[class*="st-key-kartu"] { padding: 20px 20px !important; animation: rise .6s cubic-bezier(.2,.7,.2,1) both; }
.lift { transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease; }
.lift:hover { transform: translateY(-3px); box-shadow: 0 10px 30px rgba(0,0,0,.5); border-color: #3A3A43; }

/* navbar */
.navbar { display: flex; justify-content: space-between; align-items: center; padding: 6px 0 18px; }
.logo { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.05rem; color: #F4F4F5; letter-spacing: -.2px; }
.logo .mk { width: 32px; height: 32px; border-radius: 9px; background: #F4F4F5; color: #111114; display: flex; align-items: center; justify-content: center; }
.navbar .meta { display: flex; gap: 8px; }
.chip { display: inline-flex; align-items: center; gap: 6px; font-size: .8rem; font-weight: 500; color: #D4D4D8; background: #111114; border: 1px solid #232329; border-radius: 999px; padding: 4px 11px; }
.chip.rose { color: #FB7185; background: rgba(244,63,94,.12); border-color: rgba(244,63,94,.35); }
.chip .dot { width: 6px; height: 6px; border-radius: 50%; background: #F43F5E; }

/* hero */
.hero { display: grid; grid-template-columns: 1.15fr 1fr; gap: 28px; align-items: stretch; padding: 34px; margin-bottom: 26px;
  background-color: #111114; background-image: radial-gradient(#232329 1px, transparent 1px); background-size: 18px 18px; background-position: -9px -9px; }
.hero .t { font-size: 3.1rem; font-weight: 700; line-height: 1.05; color: #FAFAFA; letter-spacing: -1.6px; margin: 16px 0 14px; }
.hero .t span { color: #F43F5E; }
.hero .s { color: #A1A1AA2; font-size: 1.04rem; line-height: 1.7; max-width: 540px; background: rgba(255,255,255,.85); }
.team { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 20px; }
.panel { padding: 22px; display: flex; flex-direction: column; gap: 14px; }
.panel-h { display: flex; justify-content: space-between; align-items: center; }
.panel-h .lb { font-size: .82rem; color: #A1A1AA; font-weight: 500; }
.panel-h .nm { font-size: 1.35rem; font-weight: 700; color: #F4F4F5; letter-spacing: -.4px; }
.ecgbox { border: 1px solid #18181D; border-radius: 12px; background: #09090B; height: 110px; overflow: hidden; }
.ecgbox svg { width: 100%; height: 100%; display: block; }
.ecgbox path { stroke-dasharray: 2600; stroke-dashoffset: 2600; animation: draw 2.2s ease-out .3s forwards; }
.vitals { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.vital { border: 1px solid #18181D; background: #09090B; border-radius: 12px; padding: 12px 14px; }
.vital .k { font-size: .78rem; color: #A1A1AA; font-weight: 500; }
.vital .v { font-family: 'Geist Mono', monospace !important; font-size: 1.6rem; font-weight: 600; color: #F4F4F5; line-height: 1.2; margin-top: 2px; }

/* tab: segmented control */
[data-baseweb="tab-list"], [role="tablist"] { gap: 4px; padding: 4px; background: #18181D; border-radius: 12px; width: fit-content; border-bottom: none !important; box-shadow: none !important; flex-wrap: wrap; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator { display: none !important; }
button[data-baseweb="tab"], [role="tab"] { border-radius: 9px !important; padding: 7px 16px !important; background: transparent; border: none !important; transition: background .2s ease; }
button[data-baseweb="tab"] p, [role="tab"] p { font-weight: 500; font-size: .93rem; color: #A1A1AA !important; }
button[data-baseweb="tab"]:hover p, [role="tab"]:hover p { color: #F4F4F5 !important; }
button[data-baseweb="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] { background: #111114; box-shadow: 0 1px 3px rgba(0,0,0,.4); }
button[data-baseweb="tab"][aria-selected="true"] p, [role="tab"][aria-selected="true"] p { color: #F4F4F5 !important; font-weight: 600; }

/* tombol */
.stButton button { background: #111114 !important; color: #F4F4F5 !important; border: 1px solid #232329 !important; border-radius: 10px !important;
  font-weight: 500 !important; box-shadow: 0 1px 2px rgba(0,0,0,.3); transition: all .2s ease; }
.stButton button:hover { border-color: #71717A !important; background: #09090B !important; }

/* judul bagian */
.sec { font-size: 1.6rem; font-weight: 700; color: #FAFAFA; letter-spacing: -.6px; margin: 18px 0 4px; }
.sub { color: #A1A1AA; font-size: .98rem; line-height: 1.65; margin-bottom: 18px; max-width: 760px; }
.cards { display: grid; gap: 14px; }
.c4 { grid-template-columns: repeat(4, 1fr); }
.c3 { grid-template-columns: repeat(3, 1fr); }
.find { padding: 20px; }
.find .ic { width: 38px; height: 38px; border-radius: 10px; display: flex; align-items: center; justify-content: center; background: rgba(244,63,94,.12); color: #F43F5E; margin-bottom: 14px; }
.find .h { font-weight: 600; color: #F4F4F5; font-size: .95rem; margin-bottom: 4px; }
.find .big { font-size: 1.7rem; font-weight: 700; color: #FAFAFA; letter-spacing: -.6px; display: block; margin-bottom: 4px; }
.find .d { color: #A1A1AA; font-size: .9rem; line-height: 1.55; }
.road { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }
.node { padding: 16px; border: 1px solid #18181D; border-radius: 12px; background: #09090B; }
.node .o { font-family: 'Geist Mono', monospace !important; font-size: .78rem; font-weight: 600; color: #F43F5E; background: rgba(244,63,94,.12); border-radius: 6px; padding: 2px 7px; display: inline-block; margin-bottom: 10px; }
.node .n { font-weight: 600; color: #F4F4F5; font-size: .95rem; }
.node .x { color: #A1A1AA; font-size: .84rem; margin-top: 2px; }
.warn { display: flex; gap: 12px; align-items: flex-start; margin-top: 20px; padding: 14px 18px; background: #111114; border: 1px solid #232329; border-radius: 12px; color: #D4D4D8; font-size: .93rem; line-height: 1.6; }
.warn svg { color: #F43F5E; flex-shrink: 0; margin-top: 2px; }

/* papan skor */
.score { padding: 20px; }
.score.win { border-color: #F4F4F5; box-shadow: 0 0 0 1px #F4F4F5, 0 10px 30px rgba(0,0,0,.5); }
.score .top { display: flex; justify-content: space-between; align-items: center; }
.score .nm { font-weight: 700; font-size: 1.15rem; letter-spacing: -.3px; }
.best { font-size: .75rem; font-weight: 600; color: #111114; background: #F4F4F5; border-radius: 999px; padding: 3px 10px; }
.bar { margin-top: 12px; }
.bar .lb { display: flex; justify-content: space-between; font-size: .86rem; color: #A1A1AA; margin-bottom: 5px; }
.bar .lb b { font-family: 'Geist Mono', monospace !important; color: #F4F4F5; font-weight: 600; }
.track { height: 6px; border-radius: 999px; background: #18181D; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; transform-origin: left; animation: grow 1s cubic-bezier(.2,.7,.2,1) .2s both; }

/* hasil prediksi */
.verdict { padding: 22px 24px; }
.verdict .head { display: flex; justify-content: space-between; align-items: center; }
.verdict .lab { font-size: .85rem; color: #A1A1AA; font-weight: 500; }
.status { font-size: .8rem; font-weight: 600; border-radius: 999px; padding: 4px 11px; }
.verdict .res { font-family: 'Geist Mono', monospace !important; font-size: 3rem; font-weight: 600; line-height: 1; margin: 14px 0 4px; letter-spacing: -1px; }
.verdict .res small { font-family: 'Geist', sans-serif; font-size: 1rem; font-weight: 500; color: #A1A1AA; letter-spacing: 0; margin-left: 6px; }
.verdict .d { color: #A1A1AA2; line-height: 1.6; font-size: .95rem; }
.pbar { height: 8px; border-radius: 999px; background: #18181D; overflow: hidden; margin: 12px 0 16px; }
.pbar i { display: block; height: 100%; border-radius: 999px; transform-origin: left; animation: grow .9s cubic-bezier(.2,.7,.2,1) both; }
.pct { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 14px; }
.pct div { border: 1px solid #18181D; background: #09090B; border-radius: 10px; padding: 9px 11px; font-size: .84rem; color: #A1A1AA2; line-height: 1.45; }
.pct b { color: #F4F4F5; font-weight: 600; }
.foot { display: flex; justify-content: space-between; color: #71717A; font-size: .84rem; margin-top: 44px; padding-top: 18px; border-top: 1px solid #232329; }
label, [data-testid="stWidgetLabel"] p { color: #E4E4E7 !important; font-weight: 500 !important; }
@media (max-width: 960px) { .hero, .c4, .c3, .road { grid-template-columns: 1fr; } .hero .t { font-size: 2.3rem; } .navbar .meta { display: none; } }
.stApp { background: radial-gradient(900px 420px at 18% -8%, rgba(244,63,94,.10), transparent 60%), #09090B !important; }
.card, [class*="st-key-kartu"] { box-shadow: inset 0 1px 0 rgba(255,255,255,.04), 0 1px 2px rgba(0,0,0,.4) !important; }
.lift:hover { border-color: #3A3A43 !important; box-shadow: inset 0 1px 0 rgba(255,255,255,.05), 0 14px 40px rgba(0,0,0,.55) !important; }
.logo .mk { background: #F43F5E !important; color: #FFFFFF !important; }
.hero { background-color: #0E0E11 !important; background-image: radial-gradient(#1E1E24 1px, transparent 1px) !important; border-color: #26262D !important; }
.hero .s { background: transparent !important; }
.hero .t { color: #FAFAFA !important; }
.best { background: #F4F4F5 !important; color: #09090B !important; }
.score.win { border-color: rgba(244,63,94,.6) !important; box-shadow: 0 0 0 1px rgba(244,63,94,.45), 0 14px 40px rgba(0,0,0,.5) !important; }
button[data-baseweb="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] { background: #26262C !important; box-shadow: inset 0 1px 0 rgba(255,255,255,.06) !important; }
[data-baseweb="tab-list"], [role="tablist"] { background: #131317 !important; border: 1px solid #232329 !important; }
.stButton button { background: #16161A !important; color: #F4F4F5 !important; border-color: #2A2A31 !important; }
.stButton button:hover { border-color: #F43F5E !important; background: #1B1B20 !important; }
.ecgbox { background: #0B0B0E !important; border-color: #1E1E24 !important; }
.ecgbox path { filter: drop-shadow(0 0 4px rgba(244,63,94,.6)); }
.vital, .node, .pct div { background: #0E0E11 !important; border-color: #1E1E24 !important; }
.chip { background: #16161A !important; border-color: #2A2A31 !important; color: #D4D4D8 !important; }
.chip.rose { background: rgba(244,63,94,.12) !important; border-color: rgba(244,63,94,.35) !important; color: #FB7185 !important; }
.chip .dot { box-shadow: 0 0 8px #F43F5E; }
.mtiles { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.mtile { background: #0E0E11; border: 1px solid #1E1E24; border-radius: 12px; padding: 14px 16px; }
.mtile .k { font-size: .8rem; color: #A1A1AA; }
.mtile .v { font-family: 'Geist Mono', monospace !important; font-size: 1.7rem; font-weight: 600; color: #F4F4F5; line-height: 1.2; margin-top: 2px; }
.mtile .n { font-size: .8rem; color: #71717A; margin-top: 2px; }
[data-testid="stExpander"] details { background: #111114; border-color: #232329; border-radius: 14px; }
</style>
"""

ECG_PATH = ("M0 95 H70 L82 95 L92 75 L104 95 L120 95 L134 20 L150 160 L164 95 L190 95 L206 70 L226 95 H300 "
            "L312 95 L322 75 L334 95 L350 95 L364 20 L380 160 L394 95 L420 95 L436 70 L456 95 H530 "
            "L542 95 L552 75 L564 95 L580 95 L594 20 L610 160 L624 95 L650 95 L666 70 L686 95 H760 "
            "L772 95 L782 75 L794 95 L810 95 L824 20 L840 160 L854 95 L880 95 L896 70 L916 95 H990 "
            "L1002 95 L1012 75 L1024 95 L1040 95 L1054 20 L1070 160 L1084 95 L1110 95 L1126 70 L1146 95 H1220")
def ikon(nama, ukuran=20):
    jalur = {
        "heart": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/><path d="M3.2 12h4.3l1.5-3 2.5 6 1.5-3h7.8"/>',
        "scale": '<path d="M12 3v18"/><path d="M5 7h14"/><path d="m5 7-3 7a3 3 0 0 0 6 0Z"/><path d="m19 7-3 7a3 3 0 0 0 6 0Z"/><path d="M8 21h8"/>',
        "key": '<circle cx="7.5" cy="15.5" r="5.5"/><path d="m21 2-9.6 9.6"/><path d="m15.5 7.5 3 3L22 7l-3-3"/>',
        "trophy": '<path d="M8 21h8"/><path d="M12 17v4"/><path d="M7 4h10v5a5 5 0 0 1-10 0V4Z"/><path d="M17 5h3v2a3 3 0 0 1-3 3"/><path d="M7 5H4v2a3 3 0 0 0 3 3"/>',
        "pulse": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
        "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
        "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
        "layers": '<path d="m12 2 10 5-10 5L2 7l10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
        "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    }[nama]
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{jalur}</svg>')


def html(s):
    """Tulis HTML tanpa indentasi supaya tidak dibaca sebagai blok kode markdown."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def gaya(fig, tinggi=380, judul=None):
    fig.update_layout(
        title=dict(text=judul, font=dict(family="Geist, sans-serif", size=19, color=TXT), x=0.01) if judul else None,
        font=dict(family="Geist, sans-serif", color="#A1A1AA", size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=tinggi, margin=dict(l=10, r=10, t=56 if judul else 16, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, title=None),
        hoverlabel=dict(bgcolor="#18181D", bordercolor="#3A3A43", font=dict(color=TXT, family="Geist")),
    )
    fig.update_xaxes(gridcolor="#1E1E24", zeroline=False, linecolor="#2E2E36")
    fig.update_yaxes(gridcolor="#1E1E24", zeroline=False, linecolor="#2E2E36")
    return fig


@st.cache_resource
def muat_model():
    return (joblib.load("model/model_terbaik.joblib"), joblib.load("model/kolom_fitur.joblib"),
            joblib.load("model/info_model.joblib"))


@st.cache_data
def muat_excel(path, **kwargs):
    return pd.read_excel(path, **kwargs) if os.path.exists(path) else None


model, fitur, info = muat_model()


@st.cache_data
def proba_semua(data):
    return model.predict_proba(data[fitur])[:, 1]


df = muat_excel("output/dataset_bersih.xlsx")
nested = muat_excel("output/hasil_nested_cv.xlsx", index_col=0)
uji = muat_excel("output/hasil_evaluasi_data_uji.xlsx", index_col=0)
ranking = muat_excel("output/ranking_fitur.xlsx", index_col=0)

html(CSS)

# ------------------------------------------------------------------------- hero
n_pasien = len(df) if df is not None else 296
auc_uji = info["metrik_uji"].get("ROC-AUC", 0)
pct_hi = float(df["output"].mean()) if df is not None else 0.541

html("""
<style>
.hero { background-image: radial-gradient(560px 280px at 95% 5%, rgba(96,165,250,.16), transparent 70%),
  radial-gradient(460px 260px at 2% 0%, rgba(244,63,94,.13), transparent 70%),
  radial-gradient(#1E1E24 1px, transparent 1px) !important;
  background-size: auto, auto, 18px 18px !important; background-position: 0 0, 0 0, -9px -9px !important; }
.hero .t .b { color: #60A5FA; }
.chip.blue { background: rgba(96,165,250,.12) !important; border-color: rgba(96,165,250,.35) !important; color: #93C5FD !important; }
.chip.blue .dot { background: #60A5FA; box-shadow: 0 0 8px #60A5FA; }
.team .chip svg { color: #60A5FA; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; }
.vital.r .v { color: #FB7185 !important; }
.vital.b .v { color: #93C5FD !important; }
.ecgbox { position: relative; }
.ecgbox .p2 { stroke: #60A5FA; opacity: .85; filter: drop-shadow(0 0 4px rgba(96,165,250,.6)) !important; }
.lgd { display: flex; gap: 14px; font-size: .8rem; color: #A1A1AA; }
.lgd span { display: inline-flex; align-items: center; gap: 6px; }
.lgd i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.mixbox { border: 1px solid #1E1E24; background: #0E0E11; border-radius: 12px; padding: 12px 14px; }
.mixbox .k { font-size: .78rem; color: #A1A1AA; font-weight: 500; }
.mix { display: flex; height: 10px; border-radius: 999px; overflow: hidden; margin-top: 10px; gap: 3px; }
.mix i { display: block; height: 100%; border-radius: 999px; transform-origin: left; animation: grow 1s cubic-bezier(.2,.7,.2,1) .4s both; }
.mixlab { display: flex; justify-content: space-between; font-size: .82rem; color: #A1A1AA; margin-top: 8px; }
.mixlab b { font-family: 'Geist Mono', monospace !important; font-weight: 600; }
</style>
""")

html(f"""
<div class="navbar rise">
<div class="logo"><span class="mk">{ikon("heart", 18)}</span>CardioScope</div>
<div class="meta"><span class="chip">Final Project Data Mining dan Visualisasi</span><span class="chip">Kelas C · Kelompok 1</span></div>
</div>
<div class="card hero rise d1">
<div>
<div class="badges"><span class="chip rose"><span class="dot"></span>Random Forest · ROC-AUC 0,918 (nested CV)</span><span class="chip blue"><span class="dot"></span>{n_pasien} pasien · {len(fitur)} fitur klinis</span></div>
<div class="t">Baca <span class="b">Resiko Jantung</span><br><span>Sebelum Terlambat.</span></div>
<div class="s">Seberapa banyak sih yang bisa dibaca dari hasil pemeriksaan kesehatan rutin? CardioScope mencoba menjawabnya dengan Random Forest, model terbaik setelah kami bandingkan dengan Decision Tree dan KNN. Cukup isi tujuh data klinis, dan perkiraan resikonya langsung muncul.</div>
<div class="team"><span class="chip">{ikon("users", 13)} Nur Habibah Putri Nastiti · 5003241158</span><span class="chip">{ikon("users", 13)} Amanda Salsabiila Supriyatmo · 5003241174</span><span class="chip"> {ikon("users", 13)} Nanda Wardhana · 5003241205</span></div>
</div>
<div class="card panel">
<div class="panel-h"><div><div class="lb">Model terpilih</div><div class="nm">Random Forest</div></div><span class="chip">200 pohon · 7 fitur</span></div>
<div class="ecgbox"><svg viewBox="0 0 1220 180" preserveAspectRatio="none" aria-label="Ilustrasi garis rekam jantung"><path class="p2" d="{ECG_PATH}" fill="none" stroke-width="2" stroke-linejoin="round" transform="translate(0,28)"/><path d="{ECG_PATH}" fill="none" stroke="#F43F5E" stroke-width="3" stroke-linejoin="round"/></svg></div>
<div class="vitals">
<div class="vital b"><div class="k">Pasien</div><div class="v"><span class="count" style="--to:{n_pasien}"></span></div></div>
<div class="vital"><div class="k">Fitur dipakai</div><div class="v"><span class="count" style="--to:{len(fitur)}"></span></div></div>
<div class="vital r"><div class="k">ROC-AUC uji</div><div class="v">{auc_uji:.3f}</div></div>
</div>
<div class="mixbox">
<div class="panel-h"><span class="k">Komposisi pasien</span><span class="lgd"><span><i style="background:#F43F5E"></i>Resiko tinggi</span><span><i style="background:#60A5FA"></i>Resiko rendah</span></span></div>
<div class="mix"><i style="width:{pct_hi * 100:.1f}%;background:#F43F5E"></i><i style="width:{(1 - pct_hi) * 100:.1f}%;background:#60A5FA"></i></div>
<div class="mixlab"><span><b style="color:#FB7185">{pct_hi:.1%}</b> resiko tinggi</span><span><b style="color:#93C5FD">{1 - pct_hi:.1%}</b> resiko rendah</span></div>
</div>
</div>
</div>
""")



tab1, tab_story, tab2, tab3, tab4, tab_why = st.tabs(["Summary", "Behind The Data", "Exploration", "Model", "Simulation", "Why?"])

# --------------------------------------------------------------------- Ringkasan
with tab1:
    html('<div class="sec">Dari raw data ke prediksi</div>'
         '<div class="sub">Gimana sih caranya raw data bisa berubah jadi prediksi? Berikut enam tahap yang kami lalui. Data uji sengaja kami sisihkan sejak awal supaya hasil evaluasinya tetap jujur.</div>')
    html("""
<div class="road rise">
<div class="node"><div class="o">01</div><div class="n">Preprocessing</div><div class="x">303 → 296 pasien</div></div>
<div class="node"><div class="o">02</div><div class="n">Eksplorasi</div><div class="x">Grafik dan uji statistik</div></div>
<div class="node"><div class="o">03</div><div class="n">Feature Selection</div><div class="x">13 → 7 fitur</div></div>
<div class="node"><div class="o">04</div><div class="n">Pemodelan</div><div class="x">3 model, nested CV</div></div>
<div class="node"><div class="o">05</div><div class="n">Evaluasi</div><div class="x">60 pasien data uji</div></div>
<div class="node"><div class="o">06</div><div class="n">Deployment</div><div class="x">Aplikasi ini</div></div>
</div>
""")
    html('<div class="sec">Empat insights yang paling menarik</div>')
    html(f"""
<div class="cards c4">
<div class="card find lift rise d1"><div class="ic">{ikon("scale")}</div><div class="h">Kelas seimbang</div><div class="d"><span class="big">54 : 46</span><br>perbandingan pasien resiko tinggi dan rendah, jadi tidak perlu oversampling.</div></div>
<div class="card find lift rise d2"><div class="ic">{ikon("key")}</div><div class="h">Tiga variabel kunci</div><div class="d"><span class="big">caa · thall · cp</span><br>selalu muncul paling atas, baik di uji statistik, feature selection, maupun pohon keputusan.</div></div>
<div class="card find lift rise d3"><div class="ic">{ikon("trophy")}</div><div class="h">Juara tipis</div><div class="d"><span class="big">0,001</span><br>selisih F1 antara Random Forest dan KNN. Akhirnya ROC-AUC yang jadi penentu.</div></div>
<div class="card find lift rise d4"><div class="ic">{ikon("pulse")}</div><div class="h">Plot twist</div><div class="d"><span class="big">158 bpm</span><br>rata-rata detak jantung maksimum pasien resiko tinggi. Justru lebih tinggi daripada pasien resiko rendah.</div></div>
</div>
""")
    html(f'<div class="warn">{ikon("info")}<div><b>Perlu diingat:</b> CardioScope hanyalah alat bantu screening berbasis pola statistik, bukan pengganti diagnosis dari tenaga medis.</div></div>')

# ------------------------------------------------------------------ Cerita Data
from scipy.stats import chi2_contingency  # noqa: E402

STORY_CSS = """
<style>
.chap { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
.chap .no { font-family: 'Geist Mono', monospace !important; font-size: .76rem; font-weight: 600; color: #F43F5E; background: rgba(244,63,94,.12); border-radius: 6px; padding: 3px 8px; white-space: nowrap; }
.chap .q { font-size: 1.15rem; font-weight: 600; color: #F4F4F5; letter-spacing: -.2px; }
.ans { border-radius: 12px; padding: 12px 16px; margin: 12px 0 6px; font-size: .95rem; line-height: 1.6; color: #F4F4F5; animation: rise .45s cubic-bezier(.2,.7,.2,1) both; }
.ans.ok { background: rgba(96,165,250,.10); border: 1px solid rgba(96,165,250,.35); }
.ans.no { background: rgba(244,63,94,.12); border: 1px solid rgba(244,63,94,.35); }
.prog { display: flex; gap: 6px; margin: 2px 0 6px; }
.prog span { flex: 1; height: 6px; border-radius: 999px; background: #232329; }
.prog span.on { background: #71717A; }
.prog span.ok { background: #60A5FA; }
.prog-l { font-size: .85rem; color: #A1A1AA; margin-bottom: 18px; }
.final { text-align: center; padding: 24px 20px; animation: rise .5s cubic-bezier(.2,.7,.2,1) both; }
.final .big { font-family: 'Geist Mono', monospace !important; font-size: 2.8rem; font-weight: 600; color: #F4F4F5; line-height: 1.1; }
.final .d { color: #A1A1AA2; margin-top: 6px; font-size: .98rem; }
.why-h { font-size: 1.1rem; font-weight: 600; color: #F4F4F5; margin-bottom: 4px; letter-spacing: -.2px; }
.why-s { color: #A1A1AA; font-size: .92rem; margin-bottom: 12px; line-height: 1.6; }
.votes { display: grid; grid-template-columns: repeat(20, 1fr); gap: 5px; margin: 12px 0 10px; }
.votes i { aspect-ratio: 1; border-radius: 4px; animation: rise .4s ease both; }
.vlegend { display: flex; gap: 18px; color: #A1A1AA2; font-size: .88rem; flex-wrap: wrap; align-items: center; }
.vlegend b { color: #F4F4F5; font-family: 'Geist Mono', monospace !important; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; }
.path { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
.stepr { display: flex; align-items: center; gap: 12px; border: 1px solid #232329; border-radius: 10px; padding: 10px 14px; background: #111114; animation: rise .4s ease both; }
.stepr .k { font-family: 'Geist Mono', monospace !important; font-size: .76rem; font-weight: 600; color: #A1A1AA; background: #18181D; border-radius: 6px; padding: 2px 8px; white-space: nowrap; }
.stepr .t { color: #F4F4F5; font-size: .94rem; }
.leaf { border-radius: 10px; padding: 12px 16px; font-weight: 600; color: #111114; animation: rise .4s ease both; }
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
                                   marker=dict(colors=[PINK, CYAN], line=dict(color="#111114", width=3)),
                                   textinfo="percent", insidetextorientation="horizontal",
                                   textfont=dict(size=15, color="#FFFFFF", family="Geist")))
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
                                   marker=dict(color=[CYAN if c == b4 else "#2E2E36" for c in s.index], cornerradius=8),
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
                                       marker=dict(colors=[PINK, CYAN], line=dict(color="#111114", width=3)),
                                       textinfo="percent", textfont=dict(size=15, color="#FFFFFF", family="Geist")))
                fig.add_annotation(text=f"<b style='font-size:30px'>{len(d)}</b><br>pasien", showarrow=False,
                                   font=dict(family="Geist", size=15, color=TXT))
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
                fig.update_xaxes(range=[-0.65, 0.65], title="Korelasi dengan target")
                st.plotly_chart(gaya(fig, 470, "Korelasi tiap variabel dengan target"), width="stretch")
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
                st.plotly_chart(gaya(fig, 380, "Resiko tinggi per kategori"), width="stretch")

        with st.container(key="kartu_scatter"):
            html('<div class="why-h">Cari pola sendiri</div>'
                 '<div class="why-s">Pilih dua variabel untuk dipetakan, lalu saring pasien berdasarkan rentang usia. Setiap titik mewakili satu pasien.</div>')
            sx, sy, su = st.columns([1, 1, 1.4])
            xv = sx.selectbox("Sumbu X", NUM_ALL, index=0, format_func=lambda c: f"{NAMA[c]} ({c})", key="sc_x")
            yv = sy.selectbox("Sumbu Y", NUM_ALL, index=3, format_func=lambda c: f"{NAMA[c]} ({c})", key="sc_y")
            umin, umax = int(d["age"].min()), int(d["age"].max())
            umur = su.slider("Rentang usia", umin, umax, (umin, umax), key="sc_umur")
            dd = d[(d["age"] >= umur[0]) & (d["age"] <= umur[1])]
            fig = go.Figure()
            for kelas in ["Resiko tinggi", "Resiko rendah"]:
                sub = dd[dd["kelas"] == kelas]
                fig.add_trace(go.Scatter(x=sub[xv], y=sub[yv], mode="markers", name=f"{kelas} ({len(sub)} pasien)",
                                         marker=dict(size=9, color=WARNA_KELAS[kelas], opacity=.8, line=dict(color=BG, width=1)),
                                         hovertemplate=f"{NAMA[xv]} %{{x}}<br>{NAMA[yv]} %{{y}}<extra>{kelas}</extra>"))
            fig.update_xaxes(title=f"{NAMA[xv]} {SATUAN.get(xv, '')}".strip())
            fig.update_yaxes(title=f"{NAMA[yv]} {SATUAN.get(yv, '')}".strip())
            st.plotly_chart(gaya(fig, 440), width="stretch")
            st.caption(f"Menampilkan {len(dd)} dari {len(d)} pasien. Klik nama kelas di legenda untuk menyembunyikan atau menampilkannya.")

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
            kartu += (f'<div class="card score lift rise d{len(kartu) % 3 + 1}{" win" if menang else ""}"><div class="top">'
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
                                             radialaxis=dict(range=[.75, .95], gridcolor="#2E2E36", tickfont=dict(size=10), angle=90),
                                             angularaxis=dict(gridcolor="#2E2E36", tickfont=dict(size=13, color=TXT))))
                st.plotly_chart(gaya(fig, 440, "Radar nested CV"), width="stretch")
        with k2:
            with st.container(key="kartu_dumbbell"):
                if uji is not None and "F1" in uji.columns:
                    fig = go.Figure()
                    for nama in ["Decision Tree", "Random Forest", "KNN"]:
                        if nama in nested.index and nama in uji.index:
                            a, b = nested.loc[nama, "f1"], uji.loc[nama, "F1"]
                            fig.add_trace(go.Scatter(x=[b, a], y=[nama, nama], mode="lines", showlegend=False,
                                                     line=dict(color="#3A3A43", width=6)))
                    for lab, src, col, sym in [("Nested CV (236 pasien)", nested["f1"], CYAN, "circle"),
                                               ("Data uji (60 pasien)", uji["F1"], PINK, "diamond")]:
                        fig.add_trace(go.Scatter(x=src.values, y=src.index, mode="markers+text", name=lab,
                                                 marker=dict(size=20, color=col, symbol=sym, line=dict(color=BG, width=2)),
                                                 text=[f"{x:.3f}" for x in src.values], textposition="top center",
                                                 textfont=dict(color=col, family="Geist")))
                    fig.update_xaxes(range=[.72, .9], title="F1-score")
                    st.plotly_chart(gaya(fig, 440, "F1: nested CV vs data uji"), width="stretch")
                    st.caption("Skor di data uji memang turun, tapi selisih antarmodelnya cuma 1 sampai 2 pasien. Di data uji, satu pasien setara dengan sekitar 1,7% accuracy.")

    if ranking is not None and "rata_rata" in ranking.columns:
        with st.container(key="kartu_ranking"):
            r = ranking.reset_index().rename(columns={ranking.index.name or "index": "fitur"}).sort_values("rata_rata", ascending=False)
            fig = go.Figure(go.Bar(x=r["rata_rata"], y=[f"{NAMA.get(f, f)} ({f})" for f in r["fitur"]], orientation="h",
                                   marker=dict(color=[CYAN if f in fitur else "#2E2E36" for f in r["fitur"]], cornerradius=8),
                                   text=["dipakai" if f in fitur else "" for f in r["fitur"]], textposition="inside",
                                   insidetextfont=dict(color="#FFFFFF", family="Geist")))
            fig.update_xaxes(title="Rata-rata ranking: semakin pendek semakin penting")
            st.plotly_chart(gaya(fig, 470, "Hasil feature selection: 7 fitur terpilih"), width="stretch")

    if df is not None:
        with st.container(key="kartu_ambang"):
            html('<div class="why-h">Coba geser ambang keputusannya</div>'
                 '<div class="why-s">Secara default, model menyebut pasien beresiko tinggi kalau probabilitasnya minimal 50%. '
                 'Kalau ambang ini diturunkan, makin banyak pasien beresiko yang tertangkap, tapi salah alarmnya juga ikut naik. Geser dan lihat sendiri trade-off-nya.</div>')
            amb = st.slider("Ambang probabilitas", 0.10, 0.90, 0.50, 0.05, key="ambang")
            pr = proba_semua(df)
            yt = df["output"].values
            yp = (pr >= amb).astype(int)
            tp = int(((yp == 1) & (yt == 1)).sum()); fn = int(((yp == 0) & (yt == 1)).sum())
            fp = int(((yp == 1) & (yt == 0)).sum()); tn = int(((yp == 0) & (yt == 0)).sum())
            rec = tp / (tp + fn) if tp + fn else 0.0
            prec = tp / (tp + fp) if tp + fp else 0.0
            acc = (tp + tn) / len(yt)
            ca, cb = st.columns([1, 1.1], gap="large")
            with ca:
                fig = go.Figure(go.Heatmap(z=[[tn, fp], [fn, tp]], x=["Diprediksi rendah", "Diprediksi tinggi"],
                                           y=["Aktual rendah", "Aktual tinggi"], text=[[tn, fp], [fn, tp]], texttemplate="%{text}",
                                           textfont=dict(size=22, family="Geist Mono", color="#F4F4F5"), showscale=False,
                                           colorscale=[[0, "#16161A"], [1, PINK]], xgap=4, ygap=4,
                                           hovertemplate="%{y}, %{x}: %{z} pasien<extra></extra>"))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(gaya(fig, 320, f"Confusion matrix pada ambang {amb:.0%}"), width="stretch")
            with cb:
                html(f'''<div class="mtiles" style="margin-top:46px">
<div class="mtile"><div class="k">Recall</div><div class="v">{rec:.3f}</div><div class="n">pasien beresiko yang tertangkap</div></div>
<div class="mtile"><div class="k">Precision</div><div class="v">{prec:.3f}</div><div class="n">alarm yang memang benar</div></div>
<div class="mtile"><div class="k">Accuracy</div><div class="v">{acc:.3f}</div><div class="n">semua prediksi yang benar</div></div>
<div class="mtile"><div class="k">Pasien beresiko terlewat</div><div class="v" style="color:{PINK}">{fn}</div><div class="n">dari {tp + fn} pasien beresiko tinggi</div></div>
</div>''')
            st.caption(f"Dihitung pada seluruh {len(yt)} pasien yang juga dipakai untuk melatih model akhir, jadi angkanya lebih optimistis dibanding hasil data uji. "
                       "Bagian ini dipakai untuk memahami trade-off ambang, bukan untuk mengukur performa model.")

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
        tint = "rgba(244,63,94,.14)" if tinggi else "rgba(96,165,250,.12)"
        tone = "#FB7185" if tinggi else "#93C5FD"
        html(f"""
<div class="card verdict rise">
<div class="head"><span class="lab">Hasil prediksi {info['nama_model']}</span><span class="status" style="background:{tint};color:{tone}">{"Resiko tinggi" if tinggi else "Resiko rendah"}</span></div>
<div class="res" style="color:{warna}">{peluang:.0%}<small>probabilitas resiko tinggi</small></div>
<div class="pbar"><i style="width:{peluang * 100:.0f}%;background:{warna}"></i></div>
<div class="d">{pesan}</div>
<div class="pct">{''.join(persen)}</div>
<div class="d" style="margin-top:14px;font-size:.88rem;color:#A1A1AA">Penasaran kenapa hasilnya begini? Cek tab <b>Kenapa?</b></div>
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
                                         fill="tozeroy", fillcolor="rgba(96,165,250,.12)", name="Probabilitas",
                                         hovertemplate=f"{NAMA[pilih]} %{{x:.1f}}<br>Resiko %{{y:.0%}}<extra></extra>"))
                fig.add_trace(go.Scatter(x=[masukan[pilih]], y=[peluang], mode="markers", name="Pasien ini",
                                         marker=dict(size=18, color=warna, line=dict(color=BG, width=3))))
                fig.update_yaxes(range=[0, 1], tickformat=".0%", title="Probabilitas resiko tinggi")
                fig.update_xaxes(title=f"{NAMA[pilih]} {SATUAN.get(pilih, '')}".strip())
                fig.update_layout(showlegend=False)
                st.plotly_chart(gaya(fig, 320), width="stretch")
                st.caption("Nilai lainnya dibuat tetap, hanya variabel yang dipilih yang digeser. Area berwarna merah muda menandakan zona resiko tinggi.")
    with st.container(key="kartu_simpan"):
        html('<div class="why-h">Bandingkan beberapa pasien</div>'
             '<div class="why-s">Simpan pasien yang sedang kamu atur, ubah nilainya, lalu simpan lagi. Semua pasien yang tersimpan langsung dibandingkan di grafik ini.</div>')
        st.session_state.setdefault("tersimpan", [])
        bs, bh, _ = st.columns([1.2, 1, 3])
        if bs.button("Simpan pasien ini", key="btn_simpan", width="stretch"):
            if len(st.session_state["tersimpan"]) < 8:
                st.session_state["tersimpan"].append({"Pasien": f"Pasien {len(st.session_state['tersimpan']) + 1}", **masukan,
                                                      "Probabilitas": peluang})
            else:
                st.warning("Maksimal 8 pasien. Hapus dulu untuk menyimpan yang baru.")
        if bh.button("Hapus semua", key="btn_hapus", width="stretch"):
            st.session_state["tersimpan"] = []
        data_simpan = st.session_state["tersimpan"]
        if data_simpan:
            tb = pd.DataFrame(data_simpan)
            fig = go.Figure(go.Bar(x=tb["Probabilitas"], y=tb["Pasien"], orientation="h",
                                   marker=dict(color=[PINK if v >= .5 else CYAN for v in tb["Probabilitas"]], cornerradius=6),
                                   text=[f"{v:.0%}" for v in tb["Probabilitas"]], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
            fig.add_vline(x=.5, line_dash="dash", line_color="#52525B")
            fig.update_xaxes(range=[0, 1.1], tickformat=".0%", title="Probabilitas resiko tinggi")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(gaya(fig, 110 + 46 * len(tb)), width="stretch")
            st.dataframe(tb.style.format({"Probabilitas": "{:.0%}", "oldpeak": "{:.1f}"}), hide_index=True, width="stretch")
        else:
            st.caption("Belum ada pasien yang disimpan. Atur nilainya di atas, lalu klik Simpan pasien ini.")

    st.caption("Hasil ini merupakan simulasi berbasis model statistik dan bukan diagnosis medis.")

# ---------------------------------------------------------------------- Kenapa?
with tab_why:
    html(STORY_CSS)
    html('<div class="sec">Kenapa model memutuskan begitu?</div>'
         '<div class="sub">Bagian ini membedah data pasien yang sedang kamu atur di tab Simulation. Kalau ingin mencoba pasien lain, ubah nilainya di sana lalu kembali ke sini.</div>')

    ringkas = " · ".join(f"{k} = {v:g}" for k, v in masukan.items())
    html(f'<div class="card" style="padding:14px 18px;margin-bottom:20px;font-size:.92rem;color:#A1A1AA">'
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
                                 zerolinecolor="#52525B")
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


html('<div class="foot"><span>CardioScope · Kelompok 1</span><span>Final Project Data Mining dan Visualisasi · Kelas C</span></div>')

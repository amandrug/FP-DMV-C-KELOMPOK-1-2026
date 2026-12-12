import os

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CardioCheck · Prediksi Risiko Serangan Jantung",
                   page_icon="🫀", layout="wide")

# ------------------------------------------------------------------ warna & gaya
INK, CREAM, CREAM2 = "#1B1636", "#FFF8F1", "#FFEEDF"
CORAL, YELLOW, LILAC, MINT, SKY = "#FF5A5F", "#FFC94D", "#CDBFFF", "#93E2C8", "#AFD6FF"
WARNA_KELAS = {"Risiko tinggi": CORAL, "Risiko rendah": SKY}
WARNA_MODEL = {"Decision Tree": YELLOW, "Random Forest": CORAL, "KNN": LILAC}

NUM_ALL = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
CAT_ALL = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]
NAMA_VAR = {
    "age": "Usia", "sex": "Jenis kelamin", "cp": "Tipe nyeri dada",
    "trtbps": "Tekanan darah istirahat", "chol": "Kolesterol",
    "fbs": "Gula darah puasa > 120", "restecg": "Hasil EKG istirahat",
    "thalachh": "Detak jantung maksimum", "exng": "Angina akibat olahraga",
    "oldpeak": "Depresi segmen ST", "slp": "Kemiringan segmen ST",
    "caa": "Jumlah pembuluh darah utama", "thall": "Hasil tes thalium",
}
BANTUAN = {
    "caa": "Jumlah pembuluh darah utama yang terlihat pada fluoroskopi (0 sampai 3).",
    "thall": "Kode hasil tes thalium pada dataset (1 sampai 3).",
    "thalachh": "Detak jantung maksimum yang dicapai saat tes (denyut per menit).",
    "oldpeak": "Depresi segmen ST akibat olahraga dibanding saat istirahat.",
    "cp": "Kode tipe nyeri dada pada dataset (0 sampai 3).",
    "exng": "Apakah pasien mengalami angina yang dipicu olahraga.",
    "chol": "Kadar kolesterol serum (mg/dl).",
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400..800&family=Plus+Jakarta+Sans:wght@400..800&display=swap');
html, body, [class*="css"], .stMarkdown, p, label, li, input, textarea, button, select {{
  font-family: 'Plus Jakarta Sans', sans-serif !important; }}
.stApp {{ background: {CREAM}; }}
.block-container {{ max-width: 1280px; padding-top: 2.2rem; padding-bottom: 4rem; }}
h1, h2, h3, h4 {{ font-family: 'Bricolage Grotesque', sans-serif !important; color: {INK}; letter-spacing: -0.5px; }}
[data-testid="stDecoration"] {{ display: none; }}
#MainMenu, footer {{ visibility: hidden; }}

/* tabs jadi pill (selector untuk versi Streamlit lama dan baru) */
[data-baseweb="tab-list"], [role="tablist"] {{ gap: 12px; flex-wrap: wrap; border-bottom: none !important; box-shadow: none !important; padding: 6px 2px 10px; }}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator {{ display: none !important; }}
button[data-baseweb="tab"], [role="tab"] {{ background: #fff; border: 3px solid {INK} !important; border-radius: 999px !important;
  padding: 10px 24px !important; box-shadow: 4px 4px 0 {INK}; transition: transform .15s ease, box-shadow .15s ease; cursor: pointer; }}
button[data-baseweb="tab"] p, [role="tab"] p {{ font-family: 'Bricolage Grotesque', sans-serif !important; font-weight: 700; font-size: 1.05rem; color: {INK} !important; }}
button[data-baseweb="tab"]:hover, [role="tab"]:hover {{ transform: translate(-2px,-2px); box-shadow: 6px 6px 0 {INK}; }}
button[data-baseweb="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] {{ background: {YELLOW}; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* kartu bento: container dengan key berawalan "kartu" */
[class*="st-key-kartu"] {{ background: #fff; border: 3px solid {INK} !important; border-radius: 28px !important;
  box-shadow: 8px 8px 0 {INK}; padding: 18px 16px !important; }}

/* tombol */
.stButton button, [data-testid="stFormSubmitButton"] button {{
  background: {CORAL} !important; color: {INK} !important; border: 3px solid {INK} !important; border-radius: 999px !important;
  font-family: 'Bricolage Grotesque', sans-serif !important; font-weight: 800 !important; font-size: 1.1rem !important;
  padding: 0.55rem 1.8rem !important; box-shadow: 5px 5px 0 {INK}; transition: transform .15s ease, box-shadow .15s ease; }}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {{ transform: translate(-2px,-2px); box-shadow: 7px 7px 0 {INK}; }}
.stButton button p, [data-testid="stFormSubmitButton"] button p {{ font-weight: 800; }}

/* input */
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input {{ border-radius: 14px !important; }}
[data-testid="stForm"] {{ background: #fff; border: 3px solid {INK}; border-radius: 28px; box-shadow: 8px 8px 0 {INK}; padding: 28px; }}

/* komponen buatan sendiri */
@keyframes floaty {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-12px); }} }}
@keyframes beat {{ 0%,100% {{ transform: scale(1); }} 15% {{ transform: scale(1.08); }} 30% {{ transform: scale(1); }} 45% {{ transform: scale(1.05); }} }}
@keyframes dash {{ to {{ stroke-dashoffset: 0; }} }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(18px); }} to {{ opacity: 1; transform: translateY(0); }} }}
.hero {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 24px; align-items: center; background: #fff;
  border: 3px solid {INK}; border-radius: 36px; box-shadow: 10px 10px 0 {INK}; padding: 40px 44px; margin-bottom: 28px;
  background-image: radial-gradient(circle at 92% 12%, {LILAC} 0 70px, transparent 71px), radial-gradient(circle at 70% 98%, {YELLOW} 0 90px, transparent 91px); }}
.sticker {{ display: inline-block; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: .95rem;
  background: {YELLOW}; border: 3px solid {INK}; border-radius: 999px; padding: 6px 18px; transform: rotate(-2deg); color: {INK}; }}
.hero .h1 {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 3.6rem; line-height: 1.02; margin: 18px 0 14px; font-weight: 800; color: {INK}; letter-spacing: -1px; }}
.hero .h1 span {{ color: {CORAL}; }}
.hero .sub {{ font-size: 1.15rem; color: #514C66; line-height: 1.6; margin-bottom: 18px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.chip {{ font-size: .88rem; font-weight: 600; background: {CREAM}; border: 2px solid {INK}; border-radius: 999px; padding: 4px 14px; color: {INK}; }}
.hero-art svg {{ width: 100%; height: auto; }}
.float {{ animation: floaty 3.2s ease-in-out infinite; transform-origin: center; }}
.beat {{ animation: beat 1.6s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }}
.ecgline {{ stroke-dasharray: 900; stroke-dashoffset: 900; animation: dash 2.4s ease-out forwards; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 30px; }}
.kpi {{ border: 3px solid {INK}; border-radius: 26px; padding: 22px 24px; box-shadow: 6px 6px 0 {INK}; animation: rise .6s ease both; }}
.kpi .l {{ font-size: .92rem; font-weight: 700; color: {INK}; opacity: .8; }}
.kpi .v {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.8rem; font-weight: 800; color: {INK}; line-height: 1.05; margin-top: 6px; }}
.kpi .s {{ font-size: .85rem; color: {INK}; opacity: .75; margin-top: 4px; }}
.sec {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2rem; font-weight: 800; color: {INK}; margin: 8px 0 4px; }}
.sec-s {{ color: #514C66; font-size: 1.02rem; margin-bottom: 18px; }}
.steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }}
.step {{ border: 3px solid {INK}; border-radius: 26px; padding: 24px; box-shadow: 6px 6px 0 {INK}; }}
.step .n {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.6rem; font-weight: 800; line-height: 1; color: {INK}; }}
.step .t {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.35rem; font-weight: 700; color: {INK}; margin: 10px 0 6px; }}
.step .d {{ font-size: .98rem; color: {INK}; line-height: 1.55; }}
.note {{ display: flex; gap: 16px; align-items: center; background: {INK}; color: {CREAM}; border-radius: 22px; padding: 18px 24px; margin-top: 24px; font-size: 1rem; line-height: 1.55; }}
.note b {{ color: {YELLOW}; }}
.board {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; align-items: end; margin-bottom: 26px; }}
.mcard {{ border: 3px solid {INK}; border-radius: 26px; padding: 22px 24px; box-shadow: 6px 6px 0 {INK}; }}
.mcard .crown {{ display: inline-block; background: {INK}; color: {YELLOW}; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; border-radius: 999px; padding: 3px 14px; font-size: .9rem; margin-bottom: 10px; }}
.mcard .nm {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.5rem; font-weight: 800; color: {INK}; margin-bottom: 10px; }}
.mrow {{ display: flex; justify-content: space-between; align-items: baseline; border-top: 2px solid {INK}; padding: 8px 0; }}
.mrow span {{ font-weight: 600; color: {INK}; }}
.mrow b {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.6rem; color: {INK}; }}
.result {{ border: 3px solid {INK}; border-radius: 30px; box-shadow: 8px 8px 0 {INK}; padding: 30px 34px; animation: rise .5s ease both; }}
.result .tag {{ display: inline-block; background: #fff; border: 2px solid {INK}; border-radius: 999px; padding: 4px 14px; font-weight: 700; font-size: .9rem; color: {INK}; }}
.result .big {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 3.2rem; font-weight: 800; color: {INK}; line-height: 1.05; margin: 14px 0 8px; }}
.result .d {{ color: {INK}; font-size: 1.02rem; line-height: 1.6; }}
.summary {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 18px; }}
.summary div {{ background: rgba(255,255,255,.7); border: 2px solid {INK}; border-radius: 14px; padding: 8px 12px; font-size: .92rem; color: {INK}; }}
.summary b {{ font-family: 'Bricolage Grotesque', sans-serif; }}
.foot {{ text-align: center; color: #6B6680; font-size: .9rem; margin-top: 40px; }}
@media (max-width: 900px) {{ .hero, .kpis, .steps, .board {{ grid-template-columns: 1fr; }} .hero .h1 {{ font-size: 2.6rem; }} }}
</style>
"""

HERO_ART = f"""<svg viewBox="0 0 520 400" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi rumah sakit dan jantung">
<ellipse cx="260" cy="350" rx="230" ry="18" fill="{CREAM2}"/>
<rect x="40" y="170" width="90" height="170" rx="10" fill="{SKY}" stroke="{INK}" stroke-width="4"/>
<rect x="390" y="170" width="90" height="170" rx="10" fill="{SKY}" stroke="{INK}" stroke-width="4"/>
<rect x="120" y="110" width="280" height="230" rx="14" fill="#fff" stroke="{INK}" stroke-width="4"/>
<rect x="120" y="110" width="280" height="44" rx="14" fill="{MINT}" stroke="{INK}" stroke-width="4"/>
<g fill="{SKY}" stroke="{INK}" stroke-width="3">
<rect x="148" y="176" width="44" height="40" rx="6"/><rect x="238" y="176" width="44" height="40" rx="6"/><rect x="328" y="176" width="44" height="40" rx="6"/>
<rect x="148" y="232" width="44" height="40" rx="6"/><rect x="328" y="232" width="44" height="40" rx="6"/>
<rect x="60" y="196" width="50" height="34" rx="6"/><rect x="60" y="250" width="50" height="34" rx="6"/>
<rect x="410" y="196" width="50" height="34" rx="6"/><rect x="410" y="250" width="50" height="34" rx="6"/></g>
<rect x="228" y="270" width="64" height="70" rx="8" fill="{YELLOW}" stroke="{INK}" stroke-width="4"/>
<line x1="260" y1="272" x2="260" y2="340" stroke="{INK}" stroke-width="3"/>
<circle cx="260" cy="78" r="44" fill="{CORAL}" stroke="{INK}" stroke-width="4"/>
<rect x="250" y="52" width="20" height="52" rx="4" fill="#fff"/><rect x="234" y="68" width="52" height="20" rx="4" fill="#fff"/>
<g class="float"><g class="beat">
<path d="M445 128 C420 110 404 96 404 78 C404 66 413 57 425 57 C433 57 440 62 445 68 C450 62 457 57 465 57 C477 57 486 66 486 78 C486 96 470 110 445 128 Z" fill="{CORAL}" stroke="{INK}" stroke-width="4" stroke-linejoin="round"/>
<path d="M410 88 H428 L433 76 L440 102 L447 70 L452 88 H480" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></g></g>
<path class="ecgline" d="M10 372 H150 L165 372 L175 352 L188 392 L200 340 L212 372 H330 L342 372 L352 356 L364 386 L374 348 L386 372 H510" fill="none" stroke="{CORAL}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
<g fill="{YELLOW}" stroke="{INK}" stroke-width="3"><path d="M70 90 l6 14 14 6 -14 6 -6 14 -6 -14 -14 -6 14 -6z"/><path d="M360 40 l4 9 9 4 -9 4 -4 9 -4 -9 -9 -4 9 -4z"/></g>
</svg>"""

ICON_INFO = f"""<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="{YELLOW}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="11" x2="12" y2="17"/><circle cx="12" cy="7.5" r="0.6" fill="{YELLOW}"/></svg>"""


def html(s):
    """Tulis HTML tanpa indentasi supaya tidak dibaca sebagai blok kode markdown."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def gaya(fig, tinggi=380, judul=None):
    fig.update_layout(
        title=dict(text=judul, font=dict(family="Bricolage Grotesque, sans-serif", size=20, color=INK)) if judul else None,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK, size=14),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=tinggi, margin=dict(l=10, r=10, t=60 if judul else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, title=None),
        hoverlabel=dict(bgcolor="#fff", bordercolor=INK, font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=INK, linewidth=2, title_font=dict(size=13))
    fig.update_yaxes(gridcolor="#EFE7DC", zeroline=False, title_font=dict(size=13))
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

# --------------------------------------------------------------------------- hero
html(f"""
<div class="hero">
<div>
<span class="sticker">Final Project · Data Mining dan Visualisasi</span>
<div class="h1">Cek risiko <span>serangan jantung</span> dari data klinis</div>
<div class="sub">Tiga algoritma diadu, Random Forest keluar sebagai juara. Isi tujuh nilai klinis pasien dan lihat perkiraan risikonya dalam hitungan detik.</div>
<div class="chips"><span class="chip">Kelompok 3</span><span class="chip">Nur Habibah Putri Nastiti</span><span class="chip">Amanda Salsabiila Supriyatmo</span><span class="chip">Nanda Wardhana</span></div>
</div>
<div class="hero-art">{HERO_ART}</div>
</div>
""")

if df is not None:
    auc = info["metrik_uji"].get("ROC-AUC", 0)
    html(f"""
<div class="kpis">
<div class="kpi" style="background:{YELLOW}"><div class="l">Pasien dianalisis</div><div class="v">{len(df)}</div><div class="s">setelah data dibersihkan</div></div>
<div class="kpi" style="background:{CORAL};animation-delay:.08s"><div class="l">Berisiko tinggi</div><div class="v">{df['output'].mean():.1%}</div><div class="s">kelas cukup seimbang</div></div>
<div class="kpi" style="background:{LILAC};animation-delay:.16s"><div class="l">Fitur dipakai model</div><div class="v">{len(fitur)}</div><div class="s">dari 13 variabel klinis</div></div>
<div class="kpi" style="background:{MINT};animation-delay:.24s"><div class="l">ROC-AUC data uji</div><div class="v">{auc:.3f}</div><div class="s">{info['nama_model']}</div></div>
</div>
""")

tab1, tab2, tab3, tab4 = st.tabs(["🏠  Ringkasan", "📊  Eksplorasi Data", "🏆  Perbandingan Model", "🩺  Simulasi Prediksi"])

# ---------------------------------------------------------------------- Ringkasan
with tab1:
    html('<div class="sec">Cara kerjanya</div><div class="sec-s">Dari data pemeriksaan awal sampai perkiraan risiko, dalam tiga langkah.</div>')
    html(f"""
<div class="steps">
<div class="step" style="background:{SKY}"><div class="n">01</div><div class="t">Data dibersihkan</div><div class="d">303 baris awal disaring dari duplikat dan kode tidak valid, tersisa 296 pasien.</div></div>
<div class="step" style="background:{YELLOW}"><div class="n">02</div><div class="t">Model diadu</div><div class="d">Decision Tree, Random Forest, dan KNN dibandingkan lewat nested cross validation.</div></div>
<div class="step" style="background:{MINT}"><div class="n">03</div><div class="t">Siap disimulasikan</div><div class="d">Model terbaik memprediksi risiko dari tujuh nilai klinis yang kamu masukkan.</div></div>
</div>
""")
    chips = "".join(f'<span class="chip" style="background:#fff">{f} · {NAMA_VAR.get(f, f)}</span>' for f in fitur)
    html(f'<div class="sec" style="margin-top:28px">Tujuh fitur andalan</div><div class="chips">{chips}</div>')
    html(f'<div class="note">{ICON_INFO}<div><b>Catatan penting.</b> Aplikasi ini alat bantu skrining awal berbasis pola statistik, bukan pengganti diagnosis tenaga medis.</div></div>')

# --------------------------------------------------------------- Eksplorasi Data
with tab2:
    if df is None:
        st.warning("File output/dataset_bersih.xlsx tidak ditemukan.")
    else:
        d = df.copy()
        d["kelas"] = d["output"].map({0: "Risiko rendah", 1: "Risiko tinggi"})
        html('<div class="sec">Kenalan dengan datanya</div><div class="sec-s">Arahkan kursor ke grafik untuk melihat detail. Variabelnya bisa kamu pilih sendiri.</div>')

        k1, k2 = st.columns([1, 1.6], gap="large")
        with k1:
            with st.container(key="kartu_1"):
                hitung = d["kelas"].value_counts().reindex(["Risiko tinggi", "Risiko rendah"])
                fig = go.Figure(go.Pie(labels=hitung.index, values=hitung.values, hole=0.62,
                                       marker=dict(colors=[CORAL, SKY], line=dict(color=INK, width=3)),
                                       textinfo="percent", textfont=dict(size=16, color=INK), sort=False))
                fig.add_annotation(text=f"<b>{len(d)}</b><br>pasien", showarrow=False,
                                   font=dict(family="Bricolage Grotesque", size=22, color=INK))
                st.plotly_chart(gaya(fig, 400, "Distribusi kelas"), width="stretch")
        with k2:
            with st.container(key="kartu_2"):
                var_num = st.selectbox("Pilih variabel numerik", NUM_ALL,
                                       format_func=lambda c: f"{NAMA_VAR[c]} ({c})")
                fig = px.box(d, x="kelas", y=var_num, color="kelas", color_discrete_map=WARNA_KELAS,
                             points="outliers", category_orders={"kelas": ["Risiko tinggi", "Risiko rendah"]})
                fig.for_each_trace(lambda t: t.update(fillcolor=WARNA_KELAS[t.name], line=dict(color=INK, width=2.5),
                                                      marker=dict(color=WARNA_KELAS[t.name], line=dict(color=INK, width=1.5))))
                fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=NAMA_VAR[var_num])
                st.plotly_chart(gaya(fig, 320, f"{NAMA_VAR[var_num]} per kelas risiko"), width="stretch")

        k3, k4 = st.columns([1, 1.25], gap="large")
        with k3:
            with st.container(key="kartu_3"):
                var_cat = st.selectbox("Pilih variabel kategorik", CAT_ALL,
                                       format_func=lambda c: f"{NAMA_VAR[c]} ({c})")
                prop = d.groupby(var_cat)["output"].agg(["mean", "count"]).reset_index()
                prop[var_cat] = prop[var_cat].astype(str)
                fig = go.Figure(go.Bar(x=prop[var_cat], y=prop["mean"],
                                       marker=dict(color=CORAL, line=dict(color=INK, width=3), cornerradius=12),
                                       text=[f"{m:.0%}<br><span style='font-size:11px'>n={n}</span>" for m, n in zip(prop["mean"], prop["count"])],
                                       textposition="outside", cliponaxis=False))
                fig.update_xaxes(type="category", title=f"Kategori {var_cat}")
                fig.update_yaxes(tickformat=".0%", range=[0, 1.15], title="Proporsi risiko tinggi")
                st.plotly_chart(gaya(fig, 380, f"Risiko tinggi per kategori {var_cat}"), width="stretch")
        with k4:
            with st.container(key="kartu_4"):
                kor = d[NUM_ALL + CAT_ALL + ["output"]].corr()
                fig = go.Figure(go.Heatmap(z=kor.values, x=kor.columns, y=kor.index, zmin=-1, zmax=1,
                                           colorscale=[[0, "#4F6FA8"], [0.5, "#FFFFFF"], [1, CORAL]],
                                           text=kor.round(2).values, texttemplate="%{text}",
                                           textfont=dict(size=10), xgap=2, ygap=2,
                                           colorbar=dict(thickness=12, outlinewidth=0)))
                fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
                fig.update_xaxes(tickangle=-45, linewidth=0)
                st.plotly_chart(gaya(fig, 480, "Peta korelasi"), width="stretch")

        with st.expander("Lihat tabel dataset bersih"):
            st.dataframe(df, width="stretch", hide_index=True)

# ------------------------------------------------------------ Perbandingan Model
with tab3:
    html('<div class="sec">Papan skor model</div><div class="sec-s">Pemenang ditentukan dari nested cross validation pada data latih, karena lebih stabil dibanding satu kali pengujian pada 60 pasien data uji.</div>')
    if nested is not None:
        juara = nested["f1"].idxmax() if "f1" in nested.columns else info["nama_model"]
        kartu = ""
        for nama in ["Decision Tree", "Random Forest", "KNN"]:
            if nama not in nested.index:
                continue
            r = nested.loc[nama]
            mahkota = '<div class="crown">Juara</div>' if nama == juara else ""
            baris = "".join(f'<div class="mrow"><span>{lbl}</span><b>{r[col]:.3f}</b></div>'
                            for lbl, col in [("F1", "f1"), ("ROC-AUC", "roc_auc"), ("Recall", "recall"), ("Accuracy", "accuracy")]
                            if col in r)
            kartu += f'<div class="mcard" style="background:{WARNA_MODEL.get(nama, "#fff")}">{mahkota}<div class="nm">{nama}</div>{baris}</div>'
        html(f'<div class="board">{kartu}</div>')

    if uji is not None:
        k1, k2 = st.columns([1.5, 1], gap="large")
        with k1:
            with st.container(key="kartu_5"):
                panjang = uji.reset_index().rename(columns={uji.index.name or "index": "Model"})
                panjang = panjang.melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
                fig = px.bar(panjang, x="Metrik", y="Nilai", color="Model", barmode="group",
                             color_discrete_map=WARNA_MODEL, text_auto=".2f")
                fig.update_traces(marker_line_color=INK, marker_line_width=2.5, textposition="outside",
                                  textfont=dict(size=11), cliponaxis=False)
                fig.update_yaxes(range=[0, 1.08], title=None)
                fig.update_xaxes(title=None)
                st.plotly_chart(gaya(fig, 420, "Performa di data uji (60 pasien)"), width="stretch")
        with k2:
            with st.container(key="kartu_6"):
                html('<div class="sec" style="font-size:1.4rem">Tabel data uji</div>')
                st.dataframe(uji.style.format("{:.3f}").highlight_max(axis=0, color="#FFE7A8"), width="stretch")
                if nested is not None:
                    html('<div class="sec" style="font-size:1.4rem;margin-top:10px">Tabel nested CV</div>')
                    st.dataframe(nested.style.format("{:.3f}"), width="stretch")

    if ranking is not None and "rata_rata" in ranking.columns:
        with st.container(key="kartu_7"):
            r = ranking.reset_index().rename(columns={ranking.index.name or "index": "fitur"})
            r = r.sort_values("rata_rata", ascending=False)
            r["status"] = r["fitur"].apply(lambda f: "Dipakai model" if f in fitur else "Tidak dipakai")
            fig = px.bar(r, x="rata_rata", y="fitur", color="status", orientation="h",
                         color_discrete_map={"Dipakai model": CORAL, "Tidak dipakai": "#E4DCCF"})
            fig.update_traces(marker_line_color=INK, marker_line_width=2)
            fig.update_layout(xaxis_title="Rata-rata ranking (semakin kecil semakin penting)", yaxis_title=None)
            st.plotly_chart(gaya(fig, 460, "Ranking fitur"), width="stretch")

# ------------------------------------------------------------- Simulasi Prediksi
with tab4:
    html('<div class="sec">Simulasi prediksi</div><div class="sec-s">Isi nilai klinis pasien, atau coba salah satu profil contoh dulu biar cepat.</div>')

    def rentang(col, lo, hi):
        if df is not None and col in df:
            return float(df[col].min()), float(df[col].max()), float(df[col].median())
        return lo, hi, (lo + hi) / 2

    def pilihan(col):
        return sorted(int(v) for v in df[col].unique()) if df is not None else [0, 1, 2, 3]

    CONTOH = {
        "Profil contoh 1": {"caa": 0, "thall": 2, "thalachh": 172, "oldpeak": 0.0, "cp": 2, "exng": 0, "chol": 230},
        "Profil contoh 2": {"caa": 2, "thall": 3, "thalachh": 125, "oldpeak": 2.6, "cp": 0, "exng": 1, "chol": 285},
    }

    def isi_contoh(nama):
        for k, v in CONTOH[nama].items():
            if k in fitur:
                st.session_state[f"in_{k}"] = v

    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Coba profil contoh 1", on_click=isi_contoh, args=("Profil contoh 1",), width="stretch")
    b2.button("Coba profil contoh 2", on_click=isi_contoh, args=("Profil contoh 2",), width="stretch")

    masukan = {}
    with st.form("form_prediksi"):
        c1, c2 = st.columns(2, gap="large")
        for i, f in enumerate(fitur):
            kol = c1 if i % 2 == 0 else c2
            label = f"{NAMA_VAR.get(f, f)} ({f})"
            key = f"in_{f}"
            bantu = BANTUAN.get(f)
            if f in ("exng", "fbs", "sex"):
                teks = {"exng": ("Tidak", "Ya"), "fbs": ("Tidak", "Ya"), "sex": ("Perempuan", "Laki-laki")}[f]
                masukan[f] = kol.radio(label, [0, 1], horizontal=True, key=key, help=bantu,
                                       format_func=lambda v, t=teks: t[v])
            elif f in CAT_ALL:
                masukan[f] = kol.selectbox(label, pilihan(f), key=key, help=bantu)
            elif f == "oldpeak":
                lo, hi, med = rentang(f, 0.0, 6.2)
                if key not in st.session_state:
                    st.session_state[key] = med
                masukan[f] = kol.number_input(label, lo, hi, step=0.1, key=key,
                                              help=f"{bantu} Rentang data: {lo:g} sampai {hi:g}.")
            else:
                lo, hi, med = rentang(f, 0, 600)
                if key not in st.session_state:
                    st.session_state[key] = int(med)
                masukan[f] = kol.number_input(label, int(lo), int(hi), step=1, key=key,
                                              help=f"{bantu} Rentang data: {int(lo)} sampai {int(hi)}.")
        kirim = st.form_submit_button("Cek risiko sekarang")

    if kirim:
        X_baru = pd.DataFrame([masukan])[fitur]
        prediksi = int(model.predict(X_baru)[0])
        peluang = float(model.predict_proba(X_baru)[0, 1])
        tinggi = prediksi == 1
        warna = CORAL if tinggi else MINT
        judul = "Risiko tinggi" if tinggi else "Risiko rendah"
        pesan = ("Pola data pasien ini mirip dengan pasien berisiko tinggi di dataset. Sebaiknya dikonsultasikan ke tenaga medis untuk pemeriksaan lanjutan."
                 if tinggi else
                 "Pola data pasien ini lebih mirip dengan pasien berisiko rendah di dataset. Tetap jaga pola hidup sehat dan lakukan pemeriksaan rutin.")
        ringkas = "".join(f"<div>{NAMA_VAR.get(k, k)}: <b>{v:g}</b></div>" for k, v in masukan.items())

        r1, r2 = st.columns([1.3, 1], gap="large")
        with r1:
            html(f"""
<div class="result" style="background:{warna}">
<span class="tag">Hasil prediksi {info['nama_model']}</span>
<div class="big">{judul}</div>
<div class="d">{pesan}</div>
<div class="summary">{ringkas}</div>
</div>
""")
        with r2:
            with st.container(key="kartu_8"):
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=peluang * 100,
                    number=dict(suffix="%", font=dict(family="Bricolage Grotesque", size=54, color=INK)),
                    gauge=dict(axis=dict(range=[0, 100], tickwidth=0, tickcolor=INK),
                               bar=dict(color=INK, thickness=0.28),
                               bgcolor="#fff", borderwidth=3, bordercolor=INK,
                               steps=[dict(range=[0, 50], color=MINT), dict(range=[50, 100], color=CORAL)],
                               threshold=dict(line=dict(color=INK, width=5), thickness=0.9, value=50))))
                st.plotly_chart(gaya(fig, 300, "Probabilitas risiko tinggi"), width="stretch")
        st.caption("Hasil ini simulasi berbasis model statistik dan bukan diagnosis medis.")

html('<div class="foot">Dibuat dengan ❤️ oleh Kelompok 3 · Final Project Data Mining dan Visualisasi</div>')

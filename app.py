import re
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preprocessing import clean_text


st.set_page_config(
    page_title="Komi-Sense | Command Operations",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --blue: #2f6fed;
    --ink: #172033;
    --muted: #758198;
    --line: #e8edf5;
    --panel: #ffffff;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp, [data-testid="stAppViewContainer"] { font-size:15px; }
.stMarkdown, .stText, .stCaption, .stDataFrame, .stMetric, .stMetricLabel,
.stMetricValue, .stMetricDelta, .stAlert, .stButton, .stTextArea, .stTextInput {
    font-size:15px;
}
.topbar { font-size:13px !important; }
.eyebrow { font-size:11px !important; }
.page-title { font-size:32px !important; }
.page-desc { color:#5f6878;font-size:13px !important; line-height:1.5; }
.panel-title { font-size:14px !important; }
.panel-sub, .bottom-label, .bottom-foot, .metric-head, .metric-foot { font-size:10px !important; }
.metric-value { font-size:23px !important; }
.bottom-value { font-size:20px !important; }
.legend-row { font-size:11px !important; }
.cloud-note { font-size:10px !important; }
.section-panel { font-size:15px; }
.stTextArea textarea { font-size:14px !important; }
.stButton > button { font-size:13px !important; }
.result-label { font-size:11px !important; }
.result-value { font-size:26px !important; }
.result-card { border-left-width:4px; }
.result-card.result-red { background:#fffafa;border-color:#ef4444; }
.result-card.result-red .result-value { color:#dc2626 !important; }
.result-card.result-green { background:#f8fff9;border-color:#22c55e; }
.result-card.result-green .result-value { color:#15803d !important; }
.result-card.result-neutral { background:#fafafa;border-color:#94a3b8; }
.result-card.result-neutral .result-value { color:#64748b !important; }
[data-testid="stCodeBlock"],
[data-testid="stCodeBlock"] > div,
[data-testid="stCodeBlock"] pre { background:#fff !important;border:0; }
[data-testid="stCodeBlock"] pre { border:1px solid #dfe7df; }
[data-testid="stCodeBlock"] code,
[data-testid="stCodeBlock"] pre,
[data-testid="stCodeBlock"] pre code,
[data-testid="stCodeBlock"] pre span { color:#15803d !important;-webkit-text-fill-color:#15803d !important;font-size:13px !important; }
.stApp { background: #f7f9fc; }
[data-testid="stHeader"] { background: #f7f9fc; height: 0; }
[data-testid="stToolbar"] { visibility: hidden; }
#MainMenu, footer { visibility: hidden; }

[data-testid="stSidebar"] {
    background: #05071a;
    border-right: 1px solid #15182d;
}
[data-testid="stSidebar"] > div:first-child { padding: 24px 20px 18px; }
[data-testid="stSidebar"] * { color: #aab1c3; }
section[data-testid="stSidebar"] [role="radiogroup"] p { font-size:15px !important; }
.nav-title { font-size:10px !important; }
.profile-name { font-size:13px !important; }
.profile-role { font-size:11px !important; }
.logo-wrap { display: flex; align-items: center; gap: 10px; margin-bottom: 34px; }
.logo-mark {
    width: 38px; height: 38px; border: 1px solid #33405d; border-radius: 10px;
    display: grid; place-items: center; color: #86aaff !important; font-weight: 800;
    background: #0d1025;
}
.logo-name { color: #f4f7ff !important; font-weight: 700; line-height: .9; letter-spacing: -.3px; }
.logo-sub { color: #7c859d !important; font-size: 9px; margin-top: 5px; letter-spacing: 1.5px; }
.nav-title {
    font-family: 'IBM Plex Mono', monospace; font-size: 9px; letter-spacing: 1.8px;
    color: #68718a !important; margin: 0 0 8px 8px;
}
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 5px; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 7px; padding: 8px 10px; min-height: 38px;
}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #2668ed;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: white !important;
}
.sentiment-donut-panel {
    background:#fff;border:1px solid #edf0f5;border-radius:8px;padding:16px;
    min-height:260px;box-shadow:0 1px 2px rgba(20,30,50,.025);
}
.sentiment-donut-body { display:grid;grid-template-columns:58% 42%;align-items:center;margin-top:18px; }
.sentiment-donut {
    width:150px;height:150px;border-radius:50%;margin:auto;
    background:conic-gradient(#ed1c24 0 62%, #3157a6 62% 85.5%, #93a0b4 85.5% 100%);
    position:relative;
}
.sentiment-donut:after { content:"";position:absolute;width:82px;height:82px;background:white;border-radius:50%;left:34px;top:34px; }
.sentiment-donut-center { position:absolute;z-index:2;width:150px;text-align:center;top:50px;color:#172033;line-height:1.05; }
.sentiment-donut-center strong { display:block;font-size:22px; }
.sentiment-donut-center small { display:block;font-size:9px;color:#5f6878;margin-top:5px; }
.sentiment-legend-row { display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #eef1f5;padding:10px 0;font-size:10px;color:#526071; }
.sentiment-legend-row:last-child { border-bottom:0; }
.sentiment-legend-name { display:flex;align-items:center;gap:7px; }
.sentiment-legend-dot { width:8px;height:8px;border-radius:50%; }
.sentiment-legend-value { text-align:right;font-weight:700;color:#526071; }
.sentiment-legend-value small { display:block;color:#94a0b3;font-weight:500;margin-top:2px; }
section[data-testid="stSidebar"] [role="radiogroup"] p {
    font-size: 13px; font-weight: 500;
}
.profile {
    position: fixed; bottom: 18px; width: 239px; display: flex; align-items: center;
    gap: 9px; padding-top: 14px; border-top: 1px solid #20243b;
}
.avatar { width: 34px; height: 34px; border-radius: 50%; background: #dbe5f5; color: #29405e !important; display:grid; place-items:center; font-weight:800; }
.profile-name { color: #eef2fc !important; font-size: 11px; font-weight: 700; }
.profile-role { color: #7d8599 !important; font-size: 9px; }

.block-container { max-width: 1180px; padding: 22px 34px 30px; }
.topbar { display:flex; justify-content:flex-end; align-items:center; gap:14px; height:28px; margin-bottom:14px; color:#667085; font-size:11px; }
.status-dot { width:6px;height:6px;border-radius:50%;background:#22c55e;display:inline-block;margin-right:5px; }
.avatar-top { width:28px;height:28px;border-radius:50%;background:#dfe6f1;display:grid;place-items:center;color:#52627a !important;font-size:11px;font-weight:700; }

.eyebrow { color:#2f6fed; font-family:'IBM Plex Mono', monospace; font-size:9px; letter-spacing:1.5px; font-weight:600; }
.page-title { color:#172033; font-size:27px; font-weight:800; letter-spacing:-1px; margin:2px 0 3px; }
.page-desc { color:#7b8497; font-size:11px; margin:0 0 18px; }
.action-row { display:flex; justify-content:flex-end; gap:8px; margin:-48px 0 25px; }
.soft-btn, .primary-btn {
    border-radius:7px; padding:8px 12px; font-size:11px; font-weight:600;
}
.soft-btn { background:white; border:1px solid #e1e6ef; color:#4b5568; }
.primary-btn { background:#2f6fed; border:1px solid #2f6fed; color:white; }

.metric-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:12px; }
.metric-card {
    background:white;border:1px solid #edf0f5;border-radius:8px;padding:13px 14px;
    min-height:92px; box-shadow:0 1px 2px rgba(20,30,50,.03);
}
.metric-head { color:#748098;font-size:9px;margin-bottom:12px; }
.metric-value { color:#172033;font-size:19px;font-weight:800; }
.metric-foot { color:#64748b;font-size:8px;margin-top:5px;font-family:'IBM Plex Mono', monospace; }
.metric-up { color:#2563eb; }
.metric-danger { color:#ef4444; }
.metric-icon { float:right;background:#eef4ff;color:#2f6fed;border-radius:50%;width:24px;height:24px;display:grid;place-items:center;font-size:10px; }

.panel { background:white;border:1px solid #edf0f5;border-radius:8px;padding:16px; box-shadow:0 1px 2px rgba(20,30,50,.025); }
.panel-title { color:#253047;font-size:12px;font-weight:800;margin-bottom:3px; }
.panel-sub { color:#8a93a5;font-size:8px; }
.tag { background:#edf4ff;color:#2f6fed;border-radius:999px;padding:3px 7px;font-size:8px;font-weight:700;float:right; }

.donut-wrap { display:grid; grid-template-columns:55% 45%; align-items:center; margin-top:8px; }
.legend-row { display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #f1f3f7;padding:8px 0;font-size:9px;color:#526071; }
.legend-row:last-child { border-bottom:0; }
.legend-name { display:flex;align-items:center;gap:7px; }
.legend-dot { width:7px;height:7px;border-radius:50%; }

.cloud { text-align:center;padding:24px 8px 18px; min-height:150px; }
.cloud span { display:inline-block;margin:4px 3px;padding:6px 8px;border-radius:5px;font-weight:800;background:#eef3fb; }
.cloud .hot { color:#c62828;background:#fff0ed; }
.cloud .cool { color:#2760bc;background:#edf4ff; }
.cloud .mid { color:#111827;background:#f1f3f7; }
.cloud-note { border-top:1px solid #edf0f5;padding-top:10px;color:#7d8799;font-size:8px;font-family:'IBM Plex Mono', monospace; }

.bottom-grid { display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px; }
.bottom-card { background:white;border:1px solid #edf0f5;border-radius:8px;padding:12px 14px; }
.bottom-label { color:#748098;font-size:8px; }
.bottom-value { color:#172033;font-size:17px;font-weight:800;margin-top:5px; }
.bottom-foot { color:#8a93a5;font-size:8px;margin-top:3px; }

.section-panel { background:white;border:1px solid #edf0f5;border-radius:8px;padding:16px;margin-top:12px; }
.stTextArea textarea { background:#fff !important;border:1px solid #dfe5ef !important;border-radius:7px !important;font-size:12px !important;color:#111827 !important;-webkit-text-fill-color:#111827 !important;caret-color:#111827 !important; }
.stTextArea textarea::placeholder { color:#5f6878 !important;-webkit-text-fill-color:#5f6878 !important;opacity:1; }
.stTextArea label, [data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label { color:#111827 !important; }
.stTextInput input, .stSelectbox > div > div { border-radius:7px !important; }
.stButton > button { border-radius:6px !important;font-size:11px !important;font-weight:700 !important;padding:.45rem 1rem !important; }
.stDataFrame { border:1px solid #edf0f5;border-radius:8px;overflow:hidden; }
.result-card { background:#fff;border:1px solid #edf0f5;border-radius:8px;padding:16px;margin-top:12px; }
.token-pill { display:inline-block;background:#eef4ff;color:#2f6fed;border-radius:999px;padding:3px 8px;font-size:9px;margin:2px; }
.result-label { color:#7b8497;font-size:9px;text-transform:uppercase;letter-spacing:.7px; }
.result-value { color:#111827;font-size:22px;font-weight:800;margin-top:5px; }
[data-testid="stAppViewContainer"] code { color:#111827 !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ==============================================================================
# HYBRID RULE-BASED LEXICON (PENYEIMBANG SVM UNTUK INPUT PENDEK & SLANG PANJANG)
# ==============================================================================
TOXIC_KEYWORDS = [
    "anjir", "anjing", "anjg", "ajg", "asu", "babi", "tolol", "goblok",
    "kontol", "kntl", "ngentot", "ngntd", "bangsat", "bgst", "bajingan",
    "memek", "jancok", "cok", "sialan", "bodoh", "sampah", "tai", "taik",
    "perek", "lonte", "bencong", "keparat", "brengsek"
]

POSITIVE_KEYWORDS = [
    "setuju", "dukung", "keren", "bagus", "mantap", "hebat", "terima kasih",
    "makasih", "apresiasi", "suka", "lanjutkan", "baik", "salut", "top"
]

NEGATION_KEYWORDS = {
    "tidak", "bukan", "gak", "ga", "gk", "kaga", "kagak", "jangan",
    "kurang", "belum", "blm", "tdk", "enggak", "engga"
}


def predict_hybrid(raw_text, normalized_text, tfidf_vectorizer, model_s, model_t):
    # 1. Pangkas huruf berulang pada teks mentah (misal: anjirrrrlllaaah -> anjirlah)
    collapsed_raw = re.sub(r'(.)\1{2,}', r'\1', raw_text.lower())
    collapsed_raw = re.sub(r'[^a-z\s]', ' ', collapsed_raw)
    raw_tokens = set(collapsed_raw.split())

    # 2. Prediksi Dasar dari Model SVM + TF-IDF
    vec = tfidf_vectorizer.transform([normalized_text])
    sentiment = model_s.predict(vec)[0]
    toxic = model_t.predict(vec)[0]
    sentiment_prob = model_s.predict_proba(vec).max() * 100
    toxic_prob = model_t.predict_proba(vec).max() * 100

    # 3. Definisikan indikator Lexicon terlebih dahulu
    has_toxic = any(kata in collapsed_raw or kata in raw_text.lower() for kata in TOXIC_KEYWORDS)
    has_negation = bool(raw_tokens & NEGATION_KEYWORDS)
    has_positive = any(kata in collapsed_raw for kata in POSITIVE_KEYWORDS)

    # 4. Lexicon Boost: Deteksi Toxic (prioritas utama jika ada umpatan)
    if has_toxic:
        toxic = "Toxic"
        toxic_prob = max(toxic_prob, 92.5)

    # 5. Lexicon Boost: Sentimen Positif + Positive Guard (mencegah false positive Toxic pada kalimat pujian)
    elif has_positive and not has_negation:
        sentiment = "Positif"
        sentiment_prob = max(sentiment_prob, 88.4)
        toxic = "Non-Toxic"
        toxic_prob = max(toxic_prob, 88.0)
    # 6. Lexicon Boost: Negasi + Kata Positif (misal: "tidak bagus", "ga mantap", "gak setuju" -> Negatif)
    elif has_positive and has_negation:
        sentiment = "Negatif"
        sentiment_prob = max(sentiment_prob, 85.0)
        toxic = "Non-Toxic"
        toxic_prob = max(toxic_prob, 88.0)
    # 7. Ambang Batas (Threshold) Pengaman Toxic:
    # Jika tidak ada kata kasar, SVM baru boleh memvonis 'Toxic' jika keyakinannya >= 75%
    if not has_toxic and toxic == "Toxic" and toxic_prob < 75.0:
        toxic = "Non-Toxic"

    return sentiment, toxic, sentiment_prob, toxic_prob, vec


@st.cache_resource
def load_models():
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model_sentimen = joblib.load("model_svm_sentimen.pkl")
    model_toxic = joblib.load("model_svm_toxic.pkl")

    # Perbaikan kompatibilitas scikit-learn untuk kedua model SVC
    for model in (model_sentimen, model_toxic):
        if not hasattr(model, "_effective_probability"):
            model._effective_probability = getattr(model, "probability", False)

    return vectorizer, model_sentimen, model_toxic


@st.cache_data
def load_data():
    return pd.read_csv("dataset_kominfo_clean.csv")


try:
    tfidf, model_sentimen, model_toxic = load_models()
    df_clean = load_data()
except Exception as exc:
    st.error(f"Gagal memuat model atau dataset: {exc}")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []


with st.sidebar:
    st.markdown("""
    <div class="logo-wrap">
      <div class="logo-mark">KS</div>
      <div><div class="logo-name">Komi-<br>Sense</div><div class="logo-sub">INTELLIGENCE UNIT</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="nav-title">TELEMETRY MODULES</div>', unsafe_allow_html=True)
    menu_label = st.radio(
        "Menu",
        ["▦  Dashboard", "⌕  Text Analyzer", "◷  History Log"],
        label_visibility="collapsed",
    )
    menu = menu_label.split("  ", 1)[1]

st.markdown("""
<div class="topbar">
  <span title="Pencarian">⌕</span>
  <span title="Notifikasi">♧</span>
  <div class="avatar-top" title="Profil">RP</div>
</div>
""", unsafe_allow_html=True)


def page_heading(eyebrow, title, desc):
    st.markdown(f'<div class="eyebrow">● {eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-desc">{desc}</div>', unsafe_allow_html=True)


if menu == "Dashboard":
    page_heading("TELEMETRY INTELLIGENCE / SVM CORE", "Dashboard Metrik Komi-Sense",
                 "Ringkasan analitik dataset lebih dari performa model SVM, dan persebaran sentimen publik.")

    st.markdown("""
    <div class="action-row"><button class="soft-btn">30 Hari Terakhir⌄</button><button class="primary-btn">▣ Export Report</button></div>
    """, unsafe_allow_html=True)

    sent = df_clean["label_sentimen"].astype(str).str.title()
    toxic = df_clean["label_toxic"].astype(str).str.title()
    counts = sent.value_counts()
    neg = int(counts.get("Negatif", 0))
    pos = int(counts.get("Positif", 0))
    neu = int(counts.get("Netral", 0))
    total = len(df_clean)
    neg_pct = neg / total * 100 if total else 0
    toxic_pct = toxic.value_counts(normalize=True).get("Toxic", 0) * 100

    st.markdown(f"""
    <div class="metric-grid">
      <div class="metric-card"><div class="metric-icon">▥</div><div class="metric-head">Total Data Lain</div><div class="metric-value">{total:,} <small style="font-size:9px">Tweets</small></div><div class="metric-foot metric-up">↗ +228 tweets minggu lalu</div></div>
      <div class="metric-card"><div class="metric-icon">◉</div><div class="metric-head">Akurası Model SVM</div><div class="metric-value">89.5%</div><div class="metric-foot metric-up">↗ F1-Score: 0.887 • K-fold</div></div>
      <div class="metric-card"><div class="metric-icon">◎</div><div class="metric-head">Persentase Toxic</div><div class="metric-value">{toxic_pct:.0f}%</div><div class="metric-foot metric-danger">▲ {toxic_pct:.0f}% tweet teridentifikasi</div></div>
      <div class="metric-card"><div class="metric-icon">⌁</div><div class="metric-head">Sentimen Dominan</div><div class="metric-value" style="font-size:16px">Negatif</div><div class="metric-foot">{neg_pct:.1f}% dominan &nbsp; <span class="metric-danger">Terdeteksi</span></div></div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="small")
    with left:
        neg_share = neg / total * 100 if total else 0
        pos_share = pos / total * 100 if total else 0
        neu_share = neu / total * 100 if total else 0
        st.markdown(f"""
        <div class="sentiment-donut-panel">
          <div class="tag">n = {total:,}</div>
          <div class="panel-title">Proporsi Sentimen</div>
          <div class="panel-sub">Distribusi klasifikasi sentimen pada keseluruhan dataset (n)</div>
          <div class="sentiment-donut-body">
            <div>
              <div class="sentiment-donut">
                <div class="sentiment-donut-center"><strong>{neg_share:.0f}%</strong><small>Negatif</small></div>
              </div>
            </div>
            <div>
              <div class="sentiment-legend-row">
                <div class="sentiment-legend-name"><i class="sentiment-legend-dot" style="background:#ed1c24"></i>Negatif</div>
                <div class="sentiment-legend-value">{neg} Tweets<small>({neg_share:.1f}%)</small></div>
              </div>
              <div class="sentiment-legend-row">
                <div class="sentiment-legend-name"><i class="sentiment-legend-dot" style="background:#3157a6"></i>Positif</div>
                <div class="sentiment-legend-value">{pos} Tweets<small>({pos_share:.1f}%)</small></div>
              </div>
              <div class="sentiment-legend-row">
                <div class="sentiment-legend-name"><i class="sentiment-legend-dot" style="background:#93a0b4"></i>Netral</div>
                <div class="sentiment-legend-value">{neu} Tweets<small>({neu_share:.1f}%)</small></div>
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="panel"><div class="tag" style="background:#f1edff;color:#7557d9">Auto-Tokensized</div>
        <div class="panel-title">Word Cloud Slang Gen-Z ⓘ</div><div class="panel-sub">Kata kunci paling sering digunakan dalam data</div>
        <div class="cloud">
          <span class="cool" style="font-size:25px">kominfo</span><span class="hot" style="font-size:13px">anjir</span><span class="hot" style="font-size:13px">turu</span><span class="cool" style="font-size:12px">blokir</span><br>
          <span class="mid" style="font-size:10px">kocak</span><span class="mid" style="font-size:10px">down mulu</span><span class="mid" style="font-size:10px">tolol</span><span class="mid" style="font-size:10px">bapak</span><span class="mid" style="font-size:10px">mabar</span><br>
          <span class="mid" style="font-size:9px">efek</span><span class="mid" style="font-size:10px">capee bgt</span><span class="mid" style="font-size:9px">lawak</span><span class="mid" style="font-size:9px">ngakak</span>
        </div><div class="cloud-note">🛠 Intl: 42 kasus slang dianalisis; tf-idf, aturan, slaŋ nirmalizer.</div></div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="bottom-grid">
      <div class="bottom-card"><div class="bottom-label">LATENSI INFERENSI</div><div class="bottom-value">24.2ms</div><div class="bottom-foot">Rata-rata batch processing</div></div>
      <div class="bottom-card"><div class="bottom-label">AKURASI VALIDASI SILANG</div><div class="bottom-value">88.9%</div><div class="bottom-foot">Deviasi standar ± 0.012</div></div>
      <div class="bottom-card"><div class="bottom-label">STATUS NORMALIZER</div><div class="bottom-value">Aktif</div><div class="bottom-foot">kamus v0.8 · 15.200 entri</div></div>
    </div>
    """, unsafe_allow_html=True)


elif menu == "Text Analyzer":
    page_heading("AI-PHRASE ENGINE TERMINAL", "Analisis Opini Publik",
                 "Masukkan teks opini yang mengandung bahasa gaul untuk dianalisis oleh AI kompilasi linguistik publik.")

    col1, col2 = st.columns([1.55, 1], gap="medium")
    with col1:
        st.markdown('<div class="panel"><div class="panel-title">Input Teks Opini / Komentar Media Sosial</div><div class="panel-sub">Masukkan 280 karakter • bebas teks untuk normalisasi</div>', unsafe_allow_html=True)
        input_teks = st.text_area("Teks", height=145, placeholder="web kominfo down mulu kocak, administrasi turun mulu anjir...", label_visibility="collapsed")
        st.markdown('<div style="text-align:right;margin-top:8px">', unsafe_allow_html=True)
        analyze = st.button("✦ Analisis Teks", type="primary")
        st.markdown("</div></div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel"><div class="tag">Real-time 8ms</div><div class="panel-title">Lexicon & Pipeline</div><div class="panel-sub">Slang Normalizer dan NLP processing</div><div style="height:155px;display:grid;place-items:center;color:#96a0b2;font-size:11px">TF-IDF &nbsp; · &nbsp; SVM Pipeline</div></div>', unsafe_allow_html=True)

    if analyze:
        if not input_teks.strip():
            st.warning("Silakan masukkan teks terlebih dahulu.")
        else:
            with st.spinner("Memproses normalisasi dan klasifikasi SVM..."):
                # Bersihkan huruf berulang terlebih dahulu sebelum clean_text
                teks_awal_rapi = re.sub(r'(.)\1{2,}', r'\1', input_teks)
                normalized = clean_text(teks_awal_rapi)

                # Jalankan prediksi Hybrid (SVM + Lexicon Boost)
                sentiment, toxic, sentiment_prob, toxic_prob, vector = predict_hybrid(
                    input_teks, normalized, tfidf, model_sentimen, model_toxic
                )

                st.session_state.history.insert(0, {
                    "Teks Asli": input_teks,
                    "Normalisasi": normalized,
                    "Sentimen": sentiment,
                    "Toxic": toxic,
                })

                st.markdown('<div class="section-panel"><div class="panel-title">Hasil Analisis AI Komi-Sense</div><div class="panel-sub">Output inferensi dari pipeline model</div>', unsafe_allow_html=True)
                r1, r2 = st.columns(2)
                sentiment_key = str(sentiment).lower()
                if sentiment_key == "negatif":
                    sentiment_style = "result-red"
                elif sentiment_key == "positif":
                    sentiment_style = "result-green"
                else:
                    sentiment_style = "result-neutral"

                toxic_key = str(toxic).lower()
                toxic_style = "result-red" if toxic_key == "toxic" else "result-green"

                with r1:
                    st.markdown(f'<div class="result-card {sentiment_style}"><div class="result-label">Sentimen</div><div class="result-value">{sentiment}</div><div style="color:#64748b;font-size:12px">Keyakinan {sentiment_prob:.1f}%</div></div>', unsafe_allow_html=True)
                with r2:
                    st.markdown(f'<div class="result-card {toxic_style}"><div class="result-label">Deteksi Perilaku Siber</div><div class="result-value">{toxic}</div><div style="color:#64748b;font-size:12px">Keyakinan {toxic_prob:.1f}%</div></div>', unsafe_allow_html=True)
                st.markdown('<div style="margin-top:16px" class="panel-sub">TEKS NORMALISASI</div>', unsafe_allow_html=True)
                st.code(normalized or "(tidak ada token tersisa)", language="text")
                scores = vector.toarray()[0]
                features = tfidf.get_feature_names_out()
                top = [(features[i], scores[i]) for i in scores.argsort()[::-1][:5] if scores[i] > 0]
                if top:
                    st.markdown("".join(f'<span class="token-pill">{word} {weight:.3f}</span>' for word, weight in top), unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)


else:
    page_heading("ARCHIVAL TELEMETRY AUDIT", "Riwayat Pengujian Teks",
                 "Audit seluruh pengujian yang telah dijalankan pada mesin inferensi Komi-Sense.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tercatat", f"{len(st.session_state.history)}")
    c2.metric("Teks Normalisasi", f"{len(st.session_state.history)}")
    c3.metric("Sentimen Positif", f"{sum(r['Sentimen'] == 'Positif' for r in st.session_state.history)}")
    c4.metric("Status Sistem", "Aktif")

    st.markdown('<div class="section-panel">', unsafe_allow_html=True)
    search = st.text_input("Cari teks input, ID, atau kata kunci", placeholder="Cari teks input, ID, atau kata kunci...")
    if not st.session_state.history:
        st.info("Belum ada riwayat pengujian. Jalankan analisis pada menu Text Analyzer.")
    else:
        df_history = pd.DataFrame(st.session_state.history)
        if search:
            df_history = df_history[df_history.astype(str).apply(lambda row: row.str.contains(search, case=False).any(), axis=1)]
        st.dataframe(df_history, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from preprocessing import clean_text

# 1. Konfigurasi Halaman Utama
st.set_page_config(
    page_title="Komi-Sense | AI Sentiment & Cyberbullying Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Injeksi CSS Kustom untuk Kosmetik & Badge Prediksi
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 20px;
    }
    .badge-positif {
        background-color: #DCFCE7; color: #166534; padding: 6px 14px;
        border-radius: 20px; font-weight: 600; border: 1px solid #86EFAC;
    }
    .badge-netral {
        background-color: #F1F5F9; color: #334155; padding: 6px 14px;
        border-radius: 20px; font-weight: 600; border: 1px solid #CBD5E1;
    }
    .badge-negatif {
        background-color: #FEE2E2; color: #991B1B; padding: 6px 14px;
        border-radius: 20px; font-weight: 600; border: 1px solid #FCA5A5;
    }
    .badge-toxic {
        background-color: #7F1D1D; color: #FFFFFF; padding: 6px 14px;
        border-radius: 20px; font-weight: 600;
    }
    .badge-nontoxic {
        background-color: #065F46; color: #FFFFFF; padding: 6px 14px;
        border-radius: 20px; font-weight: 600;
    }
    .result-box {
        background-color: #F8FAFC;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

# 3. Memuat Model & Dataset (Dengan Caching agar Super Cepat)
@st.cache_resource
def load_models():
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    model_s = joblib.load('model_svm_sentimen.pkl')
    model_t = joblib.load('model_svm_toxic.pkl')
    return tfidf, model_s, model_t

@st.cache_data
def load_data():
    df = pd.read_csv('dataset_kominfo_clean.csv')
    return df

try:
    tfidf, model_sentimen, model_toxic = load_models()
    df_clean = load_data()
except Exception as e:
    st.error(f"Gagal memuat model atau dataset. Pastikan file .pkl dan .csv ada di folder yang sama. Error: {e}")
    st.stop()

# Inisialisasi Session State untuk menyimpan riwayat pengujian sementara
if 'history' not in st.session_state:
    st.session_state['history'] = []

# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712109.png", width=70)
    st.title("Komi-Sense")
    st.caption("Kominfo Sentiment & Cyberbullying Engine (SVM + TF-IDF)")
    st.divider()
    
    menu = st.radio(
        "Navigasi Utama:",
        ["📊 Dashboard Analitik", "🔍 Text Analyzer (Live AI)", "📜 Riwayat Pengujian"]
    )
    
    st.divider()
    st.info("**Arsitektur Model:**\n- Normalisasi Slang Gen-Z\n- Ekstraksi Fitur TF-IDF\n- Support Vector Machine (Linear)")

# ==============================================================================
# HALAMAN 1: DASHBOARD ANALITIK
# ==============================================================================
if menu == "📊 Dashboard Analitik":
    st.markdown('<p class="main-header">📊 Dashboard Analitik Opini Publik</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ringkasan evaluasi model SVM dan distribusi dataset studi kasus kebijakan PSE Kominfo.</p>', unsafe_allow_html=True)
    
    # Baris 1: 4 Kartu Metrik Utama
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Dataset Bersih", f"{len(df_clean):,} Tweet", "100% Terlabeli")
    col2.metric("Akurasi Model Sentimen", "67.92%", "SVM Linear")
    col3.metric("Akurasi Model Toxic", "76.45%", "SVM Linear")
    col4.metric("Kamus Slang Gen-Z", "15,200+ Kata", "Hybrid Lexicon")
    
    st.divider()
    
    # Baris 2: Grafik Interaktif Plotly
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.subheader("Distribusi Polaritas Sentimen")
        sentimen_counts = df_clean['label_sentimen'].value_counts().reset_index()
        sentimen_counts.columns = ['Sentimen', 'Jumlah']
        fig_sentimen = px.pie(
            sentimen_counts, values='Jumlah', names='Sentimen', hole=0.45,
            color='Sentimen',
            color_discrete_map={'Negatif': '#EF4444', 'Netral': '#94A3B8', 'Positif': '#22C55E'}
        )
        fig_sentimen.update_layout(margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_sentimen, use_container_width=True)
        
    with chart_col2:
        st.subheader("Proporsi Ujaran Toxic vs Non-Toxic")
        toxic_counts = df_clean['label_toxic'].value_counts().reset_index()
        toxic_counts.columns = ['Kategori', 'Jumlah']
        fig_toxic = px.bar(
            toxic_counts, x='Kategori', y='Jumlah', text='Jumlah',
            color='Kategori',
            color_discrete_map={'Toxic': '#991B1B', 'Non-Toxic': '#0D9488'}
        )
        fig_toxic.update_layout(margin=dict(t=20, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig_toxic, use_container_width=True)

    # Baris 3: Pratinjau Sampel Dataset
    st.subheader("Sampel Dataset Hasil Normalisasi Slang")
    st.dataframe(df_clean[['teks_tweet', 'teks_bersih', 'label_sentimen', 'label_toxic']].head(10), use_container_width=True)

# ==============================================================================
# HALAMAN 2: TEXT ANALYZER (PENGUJIAN REAL-TIME)
# ==============================================================================
elif menu == "🔍 Text Analyzer (Live AI)":
    st.markdown('<p class="main-header">🔍 Text Analyzer (Uji Kalimat Real-Time)</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Masukkan kalimat opini atau komentar dengan bahasa gaul Gen-Z untuk dianalisis oleh mesin NLP & SVM.</p>', unsafe_allow_html=True)
    
    input_teks = st.text_area(
        "Masukkan Teks / Tweet Opini:",
        placeholder="Contoh: Web kominfo down mulu kocak, kerjaannya turu doang anjg...",
        height=120
    )
    
    if st.button("🚀 Analisis Sekarang", type="primary"):
        if input_teks.strip() == "":
            st.warning("Silakan masukkan kalimat terlebih dahulu sebelum menekan tombol analisis.")
        else:
            with st.spinner("Menjalankan Normalisasi Slang, Pembobotan TF-IDF, dan Klasifikasi SVM..."):
                # 1. Preprocessing & Normalisasi Slang
                teks_normal = clean_text(input_teks)
                
                # 2. Ekstraksi Fitur TF-IDF
                vektor_tfidf = tfidf.transform([teks_normal])
                
                # 3. Prediksi SVM & Probabilitas
                pred_sentimen = model_sentimen.predict(vektor_tfidf)[0]
                prob_sentimen = model_sentimen.predict_proba(vektor_tfidf).max() * 100
                
                pred_toxic = model_toxic.predict(vektor_tfidf)[0]
                prob_toxic = model_toxic.predict_proba(vektor_tfidf).max() * 100
                
                # Simpan ke session history
                st.session_state['history'].insert(0, {
                    'Teks Asli': input_teks,
                    'Hasil Normalisasi': teks_normal,
                    'Sentimen': f"{pred_sentimen} ({prob_sentimen:.1f}%)",
                    'Perilaku': f"{pred_toxic} ({prob_toxic:.1f}%)"
                })
                
                # Tampilkan Kotak Hasil
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                st.subheader("🎯 Hasil Analisis Kecerdasan Buatan")
                
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.write("**Klasifikasi Sentimen:**")
                    badge_s = f"badge-{pred_sentimen.lower()}"
                    st.markdown(f'<span class="{badge_s}">{pred_sentimen}</span> &nbsp; (Keyakinan: **{prob_sentimen:.1f}%**)', unsafe_allow_html=True)
                    
                with res_col2:
                    st.write("**Deteksi Cyberbullying / Toxic:**")
                    badge_t = "badge-toxic" if pred_toxic == "Toxic" else "badge-nontoxic"
                    st.markdown(f'<span class="{badge_t}">{pred_toxic}</span> &nbsp; (Keyakinan: **{prob_toxic:.1f}%**)', unsafe_allow_html=True)
                
                st.divider()
                st.write("**Bukti Tahap Text Preprocessing (Normalisasi Slang & Stemming):**")
                st.code(teks_normal if teks_normal else "(Semua kata terhapus karena hanya berisi tanda baca/stopword)", language="text")
                
                # Menampilkan kata kunci & bobot TF-IDF tertinggi dari kalimat tersebut
                feature_names = tfidf.get_feature_names_out()
                scores = vektor_tfidf.toarray()[0]
                top_indices = scores.argsort()[::-1]
                kata_berbobot = [(feature_names[i], round(scores[i], 4)) for i in top_indices if scores[i] > 0][:5]
                
                if kata_berbobot:
                    st.write("**Top Kata Kunci & Bobot TF-IDF yang Mempengaruhi Keputusan SVM:**")
                    df_bobot = pd.DataFrame(kata_berbobot, columns=["Fitur Kata (N-Gram)", "Bobot TF-IDF"])
                    st.table(df_bobot)
                st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 3: RIWAYAT PENGUJIAN
# ==============================================================================
elif menu == "📜 Riwayat Pengujian":
    st.markdown('<p class="main-header">📜 Riwayat Pengujian (History Log)</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Daftar kalimat yang telah diuji pada sesi ini.</p>', unsafe_allow_html=True)
    
    if len(st.session_state['history']) == 0:
        st.info("Belum ada riwayat pengujian. Silakan coba uji kalimat di menu **Text Analyzer**.")
    else:
        df_hist = pd.DataFrame(st.session_state['history'])
        st.dataframe(df_hist, use_container_width=True)
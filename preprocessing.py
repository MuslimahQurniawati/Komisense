import re
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# 1. Inisialisasi Sastrawi (Stemmer & Stopwords)
stem_factory = StemmerFactory()
stemmer = stem_factory.create_stemmer()

stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())

# Penting: Hapus kata negasi dari daftar stopword agar makna sentimen tidak terbalik!
kata_negasi = {'tidak', 'bukan', 'jangan', 'belum', 'tanpa', 'kurang'}
stopwords = stopwords - kata_negasi

# 2. Membangun Kamus Slang Hybrid (GitHub + Kustom Gen-Z Kominfo)
def load_slang_dict(github_csv_path='new_kamusalay.csv'):
    slang_dict = {}
    
    # Membaca kamus open-source dari GitHub dengan encoding latin1 & deteksi separator otomatis
    try:
        df_kamus = pd.read_csv(github_csv_path, encoding='latin1', sep=None, engine='python', on_bad_lines='skip')
        for index, row in df_kamus.iterrows():
            kata_slang = str(row.iloc[0]).strip().lower()
            kata_baku = str(row.iloc[1]).strip().lower()
            slang_dict[kata_slang] = kata_baku
        print(f"Berhasil memuat {len(slang_dict)} kata dari kamus GitHub!")
    except Exception as e:
        print(f"Peringatan: Gagal memuat kamus GitHub ({e}). Menggunakan kamus kustom saja.")

    # Kamus Kustom Spesifik Gen-Z & Konteks Kominfo (Menimpa/melengkapi kamus GitHub)
    kamus_kustom = {
        'turu': 'tidur',
        'kocak': 'lucu',
        'kekocakan': 'kelucuan',
        'ngntd': 'anjing',
        'anjg': 'anjing',
        'anjir': 'kaget',
        'gw': 'saya',
        'gue': 'saya',
        'lu': 'kamu',
        'luwh': 'kamu',
        'lo': 'kamu',
        'gak': 'tidak',
        'ga': 'tidak',
        'kaga': 'tidak',
        'kagak': 'tidak',
        'yg': 'yang',
        'dg': 'dengan',
        'dgn': 'dengan',
        'dr': 'dari',
        'utk': 'untuk',
        'krn': 'karena',
        'karna': 'karena',
        'tdk': 'tidak',
        'blm': 'belum',
        'udah': 'sudah',
        'udh': 'sudah',
        'bgt': 'banget',
        'emg': 'memang',
        'emangg': 'memang',
        'mabar': 'main bareng',
        'blok': 'blokir',
        'block': 'blokir',
        'gmn': 'bagaimana',
        'gmna': 'bagaimana',
        'knp': 'kenapa',
        'knpa': 'kenapa',
        'awikawok': 'tertawa',
        'wkwk': 'tertawa',
        'wkwkwk': 'tertawa',
        'mabok': 'mabuk',
        'mending': 'lebih baik'
    }
    
    slang_dict.update(kamus_kustom)
    return slang_dict

# Muat kamus sekali di awal agar proses cepat
KAMUS_SLANG = load_slang_dict()

# 3. Fungsi Utama Pembersihan Teks (Pipeline NLP)
def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # A. Case Folding
    text = text.lower()
    
    # B. Cleansing (Hapus URL, mention, hashtag, karakter encoding rusak, dan angka)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text) # Menghapus karakter aneh seperti Ã°Å¸
    text = re.sub(r'[^a-z\s]', ' ', text)     # Hanya sisakan huruf a-z dan spasi
    text = re.sub(r'\s+', ' ', text).strip()   # Hapus spasi berlebih
    
    # C. Normalisasi Slang Gen-Z
    words = text.split()
    normalized_words = [KAMUS_SLANG.get(word, word) for word in words]
    
    # D. Stopword Removal
    filtered_words = [word for word in normalized_words if word not in stopwords]
    
    # E. Stemming (Mengubah ke kata dasar)
    clean_sentence = ' '.join(filtered_words)
    stemmed_sentence = stemmer.stem(clean_sentence)
    
    return stemmed_sentence
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# 1. Memuat dataset bersih
print("Memuat dataset bersih...")
df = pd.read_csv('dataset_kominfo_clean.csv')
df = df.dropna(subset=['teks_bersih', 'label_sentimen', 'label_toxic']).copy()

# Normalisasi penulisan label agar tidak ada perbedaan huruf besar/kecil atau typo
df['label_sentimen'] = df['label_sentimen'].astype(str).str.strip().str.title()
df['label_toxic'] = df['label_toxic'].astype(str).str.strip().str.title()

# Filter hanya label yang valid (membuang baris jika ada typo label nyasar)
valid_sentimen = ['Positif', 'Netral', 'Negatif']
valid_toxic = ['Toxic', 'Non-Toxic']

df = df[df['label_sentimen'].isin(valid_sentimen) & df['label_toxic'].isin(valid_toxic)].copy()

print("\nDistribusi Label Sentimen Valid:")
print(df['label_sentimen'].value_counts())
print("\nDistribusi Label Toxic Valid:")
print(df['label_toxic'].value_counts())

X = df['teks_bersih']
y_sentimen = df['label_sentimen']
y_toxic = df['label_toxic']

# 2. Ekstraksi Fitur menggunakan TF-IDF
print("\nMelakukan pembobotan TF-IDF...")
tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(X)

# ==============================================================================
# MODEL 1: KLASIFIKASI SENTIMEN (Positif, Netral, Negatif)
# ==============================================================================
print("\n--- MELATIH MODEL 1: SENTIMEN ---")
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_tfidf, y_sentimen, test_size=0.2, random_state=42, stratify=y_sentimen
)

# class_weight='balanced' membantu SVM mengenali kelas minoritas (Positif/Netral)
model_sentimen = SVC(kernel='linear', C=1.0, class_weight='balanced', probability=True, random_state=42)
model_sentimen.fit(X_train_s, y_train_s)

# Evaluasi Model Sentimen
y_pred_s = model_sentimen.predict(X_test_s)
akurasi_sentimen = accuracy_score(y_test_s, y_pred_s)
print(f"Akurasi Model Sentimen: {akurasi_sentimen * 100:.2f}%")
print(classification_report(y_test_s, y_pred_s, zero_division=0))

# ==============================================================================
# MODEL 2: DETEKSI CYBERBULLYING / TOXIC (Toxic, Non-Toxic)
# ==============================================================================
print("\n--- MELATIH MODEL 2: TOXIC ---")
X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    X_tfidf, y_toxic, test_size=0.2, random_state=42, stratify=y_toxic
)

model_toxic = SVC(kernel='linear', C=1.0, class_weight='balanced', probability=True, random_state=42)
model_toxic.fit(X_train_t, y_train_t)

# Evaluasi Model Toxic
y_pred_t = model_toxic.predict(X_test_t)
akurasi_toxic = accuracy_score(y_test_t, y_pred_t)
print(f"Akurasi Model Toxic: {akurasi_toxic * 100:.2f}%")
print(classification_report(y_test_t, y_pred_t, zero_division=0))

# 3. Menyimpan Vectorizer dan Kedua Model ke Format .pkl untuk Streamlit
print("Menyimpan model ke file .pkl...")
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
joblib.dump(model_sentimen, 'model_svm_sentimen.pkl')
joblib.dump(model_toxic, 'model_svm_toxic.pkl')

print("\nSelesai! File 'tfidf_vectorizer.pkl', 'model_svm_sentimen.pkl', dan 'model_svm_toxic.pkl' berhasil dibuat.")
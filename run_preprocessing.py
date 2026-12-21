import pandas as pd
from preprocessing import clean_text

print("Memuat dataset berlabel...")
# Menggunakan encoding='latin1' dan sep=None agar otomatis membaca pemisah koma (,) atau titik koma (;) dari Excel
df = pd.read_csv('dataset_kominfo_siap.csv', encoding='latin1', sep=None, engine='python', on_bad_lines='skip')

# Mengambil 3 kolom pertama saja jika ada kolom kosong berlebih dari Excel
df = df.iloc[:, :3]
df.columns = ['teks_tweet', 'label_sentimen', 'label_toxic']

# Hapus baris jika ada yang kosong dan rapikan spasi pada label
df.dropna(inplace=True)
df['label_sentimen'] = df['label_sentimen'].astype(str).str.strip()
df['label_toxic'] = df['label_toxic'].astype(str).str.strip()

print(f"Total data valid yang dimuat: {len(df)} baris.")
print("Sedang menjalankan Text Preprocessing & Normalisasi Slang (Tunggu sekitar 1-2 menit)...")
df['teks_bersih'] = df['teks_tweet'].apply(clean_text)

# Hapus baris yang teks bersihnya menjadi kosong setelah dibersihkan
df = df[df['teks_bersih'].str.strip() != '']

# Simpan hasil akhir siap latih
output_path = 'dataset_kominfo_clean.csv'
df.to_csv(output_path, index=False, encoding='utf-8')

print(f"\nSelesai! {len(df)} data bersih disimpan ke '{output_path}'.")
print("\nContoh perbandingan sebelum dan sesudah preprocessing:")
print(df[['teks_tweet', 'teks_bersih']].head(5))
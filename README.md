# Analisis Engagement Konten Iklim

Aplikasi Streamlit untuk mereplikasi scope analisis dari notebook:

- descriptive EDA dan distribusi engagement;
- clustering K-Means dengan penjelasan cluster sebagai pola eksploratif;
- klasifikasi high/low engagement berbasis median total engagement;
- ringkasan sentimen;
- tren mingguan deskriptif dan caveat forecast;
- aturan asosiasi berbasis category-item dan uji permutasi;
- regresi likes beserta residual diagnostics.

## Menjalankan

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

## Kolom wajib

Unggah CSV atau Excel (.xlsx/.xls) dengan kolom persis berikut:

- `post_id`
- `post_date`
- `platform`
- `hashtag`
- `post_text`
- `engagement_likes`
- `engagement_shares`
- `engagement_comments`
- `user_followers`
- `user_location`
- `post_sentiment`
- `climate_topic`
- `call_to_action`

Kolom numerik dinormalisasi menjadi angka non-negatif. Baris tanpa tanggal tetap muncul,
tetapi tidak dihitung dalam tren mingguan.

## Metode dan caveat

- `total_engagement` adalah jumlah likes, shares, dan comments.
- `engagement_rate` adalah `total_engagement / user_followers * 100`.
- Label high/low dibuat dari median `total_engagement`.
- Untuk model high/low dan regresi likes, likes/shares/comments dikeluarkan sebagai fitur
  agar tidak bocor dari target. Prediktor dibatasi pada followers dan atribut konten.
- K-Means mengatur 2-6 cluster dari fitur engagement/followers yang distandardisasi.
  Hasil bersifat eksploratif dan tidak merepresentasikan segmen yang stabil secara kausal.
- Tren mingguan adalah ringkasan deskriptif, bukan forecast; aplikasi tidak mengklaim prediksi masa depan.
- Association rules menggunakan support/confidence/lift dan 100 permutasi label.
  P-value permutasi bersifat indikasi kebetulan pada dataset upload, bukan bukti kausal.
- Notebook sumber tidak disertakan dalam repositori saat aplikasi dibuat. Oleh karena itu,
  aplikasi menampilkan temuan yang dihitung dari upload saat ini, bukan klaim key findings
  dari notebook tanpa data sumber. Pengguna harus membandingkan hasil dengan notebook asli
  sebelum menyimpulkan temuan historis.

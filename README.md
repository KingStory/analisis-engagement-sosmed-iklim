# Analisis Engagement Media Sosial Iklim

Dashboard Streamlit untuk menganalisis engagement konten iklim dari data likes, komentar, dan followers.

## Menjalankan aplikasi

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

## Format data

Unggah file CSV atau Excel (.xlsx). Kolom yang dikenali:

- Tanggal: `date`, `tanggal`, `date_posted`, `created_at`
- Likes: `likes`, `like`, `suka`
- Komentar: `comments`, `comment`, `komentar`
- Followers: `followers`, `follower`, `pengikut`

Kolom likes dan comments wajib tersedia. Kolom berikut bersifat opsional:
`platform`, `account`, `category`, `post_title`, `caption`.

Nilai `engagement_rate` dihitung sebagai `(total likes + total komentar) / rata-rata followers x 100`.

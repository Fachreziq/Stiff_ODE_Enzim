# Simulasi Sistem Kaku (Stiff ODE): Kinetika Enzim Cepat-Lambat

Aplikasi web Streamlit untuk Praktikum Pemodelan dan Simulasi, Modul 11 / TA-10.
Membuktikan bahwa Euler/RK4/RK45 gagal atau boros pada sistem kaku, sedangkan Radau/BDF/LSODA efisien.

**Demo:** (isi tautan Streamlit Cloud di sini)

## Fitur
- Preset parameter kaku, normal, dan kustom
- Analisis kekakuan (nilai eigen Jacobian, batas stabilitas Euler dan RK4)
- Eksperimen Euler/RK4 dengan step size yang dapat diatur
- Perbandingan RK45, Radau, BDF, LSODA (waktu, nfev, njev, galat, kekekalan massa)
- Unduh data hasil simulasi (CSV)

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur repositori
```
app.py
requirements.txt
.streamlit/config.toml
README.md
Modul11_TA10_Stiff_ODE_Enzim.ipynb   # notebook (opsional, tambahkan sendiri)
```

## Deploy ke Streamlit Community Cloud
1. Upload semua berkas ke repositori GitHub (public).
2. Buka https://share.streamlit.io lalu login dengan akun GitHub.
3. Klik **Create app** → pilih repositori, branch `main`, Main file path `app.py`.
4. Klik **Deploy**. Tautan aplikasi muncul setelah build selesai.

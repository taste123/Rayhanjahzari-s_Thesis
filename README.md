# Komparasi Metode Machine Learning pada Data Bersih dan Data Berderau Prediksi xH₂O Rotary Kiln PT Vale Indonesia Tbk.

Repositori kode, eksperimen, metrik hasil, dan visualisasi untuk penelitian skripsi Program Studi Sistem Informasi, Universitas Hasanuddin.

## Struktur Direktori
- `notebooks/`: Notebook utama eksperimen pemodelan, evaluasi, dan uji ketahanan derau.
- `notebooks/pendukung/`: Notebook seleksi kandidat hyperparameter LSTM dan uji kepekaan langkah pelatihan.
- `scripts/`: Skrip Python untuk pemeriksaan titik potong data dan pembuatan visualisasi naskah.
- `hasil/`: Keluaran metrik evaluasi dalam format CSV (s2–s6). Tidak memuat data mentah operasional.
- `figures/`: Grafik dan visualisasi hasil penelitian (PNG).

## Urutan Eksekusi Notebook & Pemetaan Tabel
| Urutan | File | Deskripsi | Tabel / Gambar Terkait |
| :--- | :--- | :--- | :--- |
| 1 | `notebooks/pendukung/BAB3_Training_Model_V1_FROZEN.ipynb` | Seleksi 5 kandidat arsitektur LSTM (sel 16) | Tabel 5 |
| 2 | `notebooks/pendukung/nf_lstm_xh2o_tahap4.ipynb` | Uji kepekaan jumlah langkah pelatihan LSTM (sel 21) | Subbab 2.5.3 |
| 3 | `notebooks/lstm_neuralforecast_final.ipynb` | Pelatihan dan evaluasi 20 seed LSTM | Tabel 7, Tabel 9, Tabel 10 |
| 4 | `notebooks/02_stacking_nf.ipynb` | Pelatihan model dasar, validasi rolling-origin, dan Ensemble Stacking A & B | Tabel 4, Tabel 7, Tabel 9, Tabel 10, Tabel 11 |
| 5 | `notebooks/03_uji_derau_nf.ipynb` | Pengujian ketahanan terhadap derau Gaussian target ($\rho = 10\%\text{–}40\%, \kappa = 1, 2, 4$) | Tabel 13, Tabel 14, Gambar 7 |
| 6 | `notebooks/04_ci_bootstrap_plot_nf.ipynb` | Perhitungan selang kepercayaan 95% block bootstrap & interval prediksi 90% | Tabel 8, Gambar 10, Gambar 11, Gambar 12 |
| 7 | `notebooks/05_diagnostik_nf.ipynb` | Analisis karakteristik data xH₂O dan diagnostik residual | Tabel 6, Gambar 8, Gambar 9 |
| 8 | `notebooks/06_koreksi_bias.ipynb` | Analisis pembanding koreksi konstanta dan kalibrasi linear OOF | Tabel 12, Tabel 14 |

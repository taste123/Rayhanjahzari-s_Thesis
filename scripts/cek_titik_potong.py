"""Bukti pemilihan titik potong latih|uji (8 Apr 2025 17:00) dan batas 4 fold rolling-origin.

Jalankan dari folder training/:  python cek_titik_potong.py
Hanya membaca data, tidak melatih apa pun.
"""
import os
import sys
from pathlib import Path

try:
    import pandas as pd
except ModuleNotFoundError:
    _venv_py = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"
    if _venv_py.exists() and os.environ.get("_CEK_REEXEC") != "1":
        os.environ["_CEK_REEXEC"] = "1"
        os.execv(str(_venv_py), [str(_venv_py), __file__, *sys.argv[1:]])
    raise

DATA_PATH = Path(__file__).resolve().parent / "xH2O_to_Train_Chronological.csv"
raw = pd.read_csv(DATA_PATH, parse_dates=["Time"])
t = raw["Time"]
selang = t.diff().dt.total_seconds() / 3600          # jarak (jam) dari baris sebelumnya
n = len(raw)

print(f"Total baris: {n}  ({t.min()} s.d. {t.max()})\n")

# 1. Titik potong latih|uji: celah alami (>= 15 jam) yang paling dekat dengan 80% data
target80 = int(0.8 * n)
celah = selang[selang >= 15]
tabel = pd.DataFrame({
    "baris_ke": celah.index,
    "dari": t[celah.index - 1].values,
    "sampai": t[celah.index].values,
    "jeda_jam": celah.values.round(0),
    "porsi_latih_%": (celah.index / n * 100).round(1),
    "jarak_ke_80%_baris": (celah.index - target80).astype(int),
})
tabel["|jarak|"] = tabel["jarak_ke_80%_baris"].abs()
print(f"Titik 80% data = baris ke-{target80}. Semua celah >= 15 jam:")
print(tabel.sort_values("baris_ke").to_string(index=False))
pilih = tabel.loc[tabel["|jarak|"].idxmin()]
print(f"\n-> Celah terdekat ke 80%: baris ke-{pilih.baris_ke}, {pilih.dari} -> {pilih.sampai} "
      f"({pilih.jeda_jam:.0f} jam). Latih = {pilih.baris_ke} baris ({pilih['porsi_latih_%']}%).")

# 2. Batas fold: kuantil 20/40/60/80% data latih, digeser ke celah > 15 jam bila ada dalam radius 50 baris
n_latih = int(pilih.baris_ke)
print(f"\nBatas fold dari {n_latih} baris latih:")
for q in (0.2, 0.4, 0.6, 0.8):
    k = int(q * n_latih)
    sekitar = selang.iloc[max(1, k - 50): k + 51]
    besar = sekitar[sekitar > 15]
    if len(besar):
        b = int((pd.Series(besar.index) - k).abs().idxmin())
        b = int(besar.index[b])
        ket = f"digeser ke celah {selang[b]:.0f} jam ({t[b-1]} -> {t[b]})"
    else:
        b, ket = k, "tidak ada celah > 15 jam dalam ±50 baris, tetap"
    print(f"  kuantil {int(q*100)}%: baris ke-{k} -> dipakai baris ke-{b} ({t[b]}); {ket}")

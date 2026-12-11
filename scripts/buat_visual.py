"""Skrip pembuatan 13 visualisasi (v01 - v13) untuk skripsi xH2O Rotary Kiln (Versi Perbaikan Final).

Membuat gambar v01 - v13 dan berkas data pendamping (data_v01.csv - data_v12.csv)
di folder hasil_nf/visual/ berdasarkan data yang sudah ada di hasil_nf/ dan
xH2O_to_Train_Chronological.csv.
"""
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import matplotlib.patches as patches
from matplotlib.colors import TwoSlopeNorm

OUT_DIR = "hasil_nf/visual"
os.makedirs(OUT_DIR, exist_ok=True)

# Aturan gaya visualisasi dasar
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

WARNA = {
    "Baseline": "#7f7f7f",
    "Linear Regression": "#2a6f97",
    "Random Forest": "#e07a1f",
    "XGBoost": "#3a8f5c",
    "LSTM": "#c0392b",
    "Stacking A": "#7b5ea7",
    "Stacking B": "#8d6e63"
}

def fmt_koma(x, prec=2):
    return f"{x:.{prec}f}".replace(".", ",")

fmt2 = FuncFormatter(lambda x, p: f"{x:.2f}".replace(".", ","))
fmt3 = FuncFormatter(lambda x, p: f"{x:.3f}".replace(".", ","))
fmt4 = FuncFormatter(lambda x, p: f"{x:.4f}".replace(".", ","))

print("=== MEMULAI PEMBUATAN VISUALISASI PERBAIKAN ===")

# ==============================================================================
# v01: Distribusi xH2O
# ==============================================================================
print("\n--- v01: Distribusi xH2O ---")
raw = pd.read_csv("xH2O_to_Train_Chronological.csv", parse_dates=["Time"])
SPLIT = pd.Timestamp("2025-04-08 17:00")
df_unik = raw.rename(columns={"Time": "ds", "xH2O": "y"}).drop_duplicates("ds").reset_index(drop=True)

latih_y = df_unik[df_unik["ds"] < SPLIT]["y"]
uji_y = df_unik[df_unik["ds"] >= SPLIT]["y"]

rerata_latih = float(latih_y.mean())
rerata_uji = float(uji_y.mean())
prop_gt1_latih = float((latih_y > 1.0).mean() * 100)
prop_gt1_uji = float((uji_y > 1.0).mean() * 100)

print(f"Pemeriksa v01: rerata latih = {rerata_latih:.4f} (harapan: 0,8905)")
print(f"Pemeriksa v01: rerata uji (801 baris unik) = {rerata_uji:.4f}")
print(f"Pemeriksa v01: proporsi > 1%: latih = {prop_gt1_latih:.1f}% (harapan: 33,3%), uji = {prop_gt1_uji:.1f}% (harapan: 18,9%)")

# Simpan data pendamping v01
data_v01 = pd.DataFrame([
    {"himpunan": "Latih", "n_baris": len(latih_y), "rerata_xH2O": rerata_latih, "proporsi_gt_1pct": prop_gt1_latih},
    {"himpunan": "Uji", "n_baris": len(uji_y), "rerata_xH2O": rerata_uji, "proporsi_gt_1pct": prop_gt1_uji}
])
data_v01.to_csv(f"{OUT_DIR}/data_v01.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
bins = np.linspace(min(latih_y.min(), uji_y.min()), max(latih_y.max(), uji_y.max()), 35)
ax.hist(latih_y, bins=bins, color=WARNA["Linear Regression"], alpha=0.55, edgecolor="black", linewidth=0.5, label="Data Latih (n = 2.681)")
ax.hist(uji_y, bins=bins, color=WARNA["Random Forest"], alpha=0.55, edgecolor="black", linewidth=0.5, label="Data Uji (n = 801)")

ax.axvline(1.0, color="black", linestyle="--", linewidth=1.5, label="Batas Spesifikasi (1,00%)")
ax.axvline(rerata_latih, color=WARNA["Linear Regression"], linestyle=":", linewidth=1.8, label=f"Rerata Latih ({fmt_koma(rerata_latih, prec=4)}%)")
ax.axvline(rerata_uji, color=WARNA["Random Forest"], linestyle=":", linewidth=1.8, label=f"Rerata Uji ({fmt_koma(rerata_uji, prec=4)}%)")

ax.set_xlabel("xH₂O (%)")
ax.set_ylabel("Frekuensi")
ax.xaxis.set_major_formatter(fmt2)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v01_distribusi_xh2o.png", dpi=200)
plt.close()

# ==============================================================================
# v02: Selang Pencatatan
# ==============================================================================
print("\n--- v02: Selang Pencatatan ---")
selang_jam = df_unik["ds"].diff().dt.total_seconds() / 3600
selang_jam = selang_jam.dropna()

prop_2jam = float((selang_jam == 2).mean() * 100)
selang_terpanjang = float(selang_jam.max())
selang_gt_2jam = int((selang_jam > 2).sum())

print(f"Pemeriksa v02: selang 2 jam = {prop_2jam:.1f}% (harapan: 84,3%)")
print(f"Pemeriksa v02: selang terpanjang = {selang_terpanjang:.0f} jam (harapan: 74 jam)")
print(f"Pemeriksa v02: selang > 2 jam = {selang_gt_2jam} (harapan: 544)")

dist_selang = selang_jam.value_counts().reset_index()
dist_selang.columns = ["selang_jam", "frekuensi"]
dist_selang = dist_selang.sort_values("selang_jam").reset_index(drop=True)
dist_selang.to_csv(f"{OUT_DIR}/data_v02.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
bins_selang = np.arange(0, int(selang_terpanjang) + 3, 2)
counts, edges, bars = ax.hist(selang_jam, bins=bins_selang, color=WARNA["Linear Regression"], edgecolor="black", linewidth=0.5, log=True)

ax.axvline(2, color=WARNA["LSTM"], linestyle="--", linewidth=1.8, label=f"Selang Standar 2 Jam ({fmt_koma(prop_2jam, prec=1)}%)")
ax.axvline(selang_terpanjang, color=WARNA["Random Forest"], linestyle=":", linewidth=1.8, label=f"Selang Terpanjang ({selang_terpanjang:.0f} Jam)")

ax.set_xlabel("Selang Antarpencatatan (jam)")
ax.set_ylabel("Frekuensi (skala logaritmik)")
ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v02_selang_pencatatan.png", dpi=200)
plt.close()

# ==============================================================================
# v03: Skema Pembagian Data
# ==============================================================================
print("\n--- v03: Skema Pembagian Data ---")
batas_idx = [536, 1027, 1610, 2147]
batas_fold = [raw["Time"].iloc[i] for i in batas_idx] + [SPLIT]

t_min = df_unik["ds"].min()
t_max = df_unik["ds"].max()

data_v03_list = []
for fold_num in range(1, 5):
    t_val_start = batas_fold[fold_num - 1]
    t_val_end = batas_fold[fold_num]
    data_v03_list.append({"fold": f"Fold {fold_num}", "segmen": "Latih", "waktu_mulai": str(t_min), "waktu_selesai": str(t_val_start)})
    data_v03_list.append({"fold": f"Fold {fold_num}", "segmen": "Validasi", "waktu_mulai": str(t_val_start), "waktu_selesai": str(t_val_end)})
data_v03_list.append({"fold": "Evaluasi Akhir", "segmen": "Latih Lengkap", "waktu_mulai": str(t_min), "waktu_selesai": str(SPLIT)})
data_v03_list.append({"fold": "Evaluasi Akhir", "segmen": "Uji", "waktu_mulai": str(SPLIT), "waktu_selesai": str(t_max)})

data_v03 = pd.DataFrame(data_v03_list)
data_v03.to_csv(f"{OUT_DIR}/data_v03.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5.3), dpi=200)
y_pos = [4, 3, 2, 1, 0]
labels_y = ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Evaluasi Akhir"]

# Horizontal bars
for i in range(4):
    t_val_s = mdates.date2num(batas_fold[i])
    t_val_e = mdates.date2num(batas_fold[i+1])
    t_start = mdates.date2num(t_min)
    ax.barh(y_pos[i], t_val_s - t_start, left=t_start, height=0.55, color=WARNA["Linear Regression"],
            label="Segmen Latih (Ekspanding)" if i == 0 else "")
    ax.barh(y_pos[i], t_val_e - t_val_s, left=t_val_s, height=0.55, color=WARNA["Random Forest"],
            label="Segmen Validasi" if i == 0 else "")

t_split = mdates.date2num(SPLIT)
t_end = mdates.date2num(t_max)
ax.barh(y_pos[4], t_split - mdates.date2num(t_min), left=mdates.date2num(t_min), height=0.55, color=WARNA["Linear Regression"])
ax.barh(y_pos[4], t_end - t_split, left=t_split, height=0.55, color=WARNA["LSTM"], label="Segmen Uji (SPLIT)")

# Anotasi tanggal batas vertikal
tgl_labels = ["26 Agu 2024", "15 Okt 2024", "15 Des 2024", "09 Feb 2025", "08 Apr 2025\n(SPLIT)"]
for i, b in enumerate(batas_fold):
    b_num = mdates.date2num(b)
    ls = "--" if i == 4 else ":"
    c = "#c0392b" if i == 4 else "#555555"
    lw = 1.5 if i == 4 else 1.2
    ax.axvline(b_num, color=c, linestyle=ls, linewidth=lw, alpha=0.85)
    ax.text(b_num, 4.45, tgl_labels[i], ha="left", va="bottom", fontsize=9.5, rotation=35,
            fontweight="bold" if i == 4 else "normal", color=c)

ax.set_yticks(y_pos)
ax.set_yticklabels(labels_y, fontsize=12)
ax.set_ylim(-0.7, 5.8)
ax.xaxis_date()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
plt.setp(ax.get_xticklabels(), rotation=0, ha="center", fontsize=11)
ax.set_xlabel("Garis Waktu", fontsize=13)

# Legenda di luar area data (di bawah sumbu x)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True,
          facecolor="white", edgecolor="#cccccc", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v03_skema_pembagian_data.png", dpi=200)
plt.close()

# ==============================================================================
# v04: Contoh Injeksi Derau
# ==============================================================================
print("\n--- v04: Contoh Injeksi Derau ---")
y_latih_arr = df_unik[df_unik["ds"] < SPLIT]["y"].to_numpy().copy()
rng_v04 = np.random.default_rng(1000 * 20 + 0)
n_ubah = int(len(y_latih_arr) * 0.20)
idx_ubah = rng_v04.choice(len(y_latih_arr), size=n_ubah, replace=False)
y_derau = y_latih_arr.copy()
y_derau[idx_ubah] = np.clip(y_latih_arr[idx_ubah] + rng_v04.normal(0, np.std(y_latih_arr) * 1, n_ubah), 0, None)

data_v04 = pd.DataFrame({
    "indeks": np.arange(len(y_latih_arr)),
    "y_bersih": y_latih_arr,
    "y_derau": y_derau,
    "diinjeksi_derau": [i in idx_ubah for i in range(len(y_latih_arr))]
})
data_v04.to_csv(f"{OUT_DIR}/data_v04.csv", index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5.2), dpi=200, gridspec_kw={"width_ratios": [1.4, 1]})

# Kiri: Deret waktu
ax1.plot(data_v04["indeks"], data_v04["y_bersih"], color=WARNA["Baseline"], alpha=0.6, linewidth=0.9, label="xH₂O Bersih")
ax1.scatter(data_v04.loc[idx_ubah, "indeks"], data_v04.loc[idx_ubah, "y_derau"], color=WARNA["LSTM"], s=10, alpha=0.85, label=f"Titik Berderau (n = {n_ubah})")
ax1.set_xlabel("Urutan Data Latih")
ax1.set_ylabel("xH₂O (%)")
ax1.yaxis.set_major_formatter(fmt2)

# Teks di luar area plot (atas kiri)
ax1.text(0.02, 1.03, "Contoh ρ = 20%, κ = 1", transform=ax1.transAxes, fontsize=11, fontweight="bold", color="#333333")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

# Kanan: Histogram
bins_v04 = np.linspace(min(y_latih_arr.min(), y_derau.min()), max(y_latih_arr.max(), y_derau.max()), 30)
ax2.hist(y_latih_arr, bins=bins_v04, color=WARNA["Baseline"], alpha=0.6, label="Bersih")
ax2.hist(y_derau, bins=bins_v04, color=WARNA["LSTM"], alpha=0.5, label="Berderau")
ax2.set_xlabel("xH₂O (%)")
ax2.set_ylabel("Frekuensi")
ax2.xaxis.set_major_formatter(fmt2)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v04_contoh_injeksi_derau.png", dpi=200)
plt.close()

# ==============================================================================
# v05: RMSE per Metode
# ==============================================================================
print("\n--- v05: RMSE per Metode ---")
t2 = pd.read_csv("hasil_nf/s2_tabel_rmse_427.csv")

metode_v05 = [
    "Baseline",
    "Linear Regression",
    "Random Forest",
    "XGBoost",
    "LSTM",
    "Stacking A",
    "Stacking B"
]

baris_v05 = []
for m in metode_v05:
    if m == "Baseline":
        r = t2[t2["Metode"].str.startswith("Baseline")].iloc[0]
    elif m == "LSTM":
        r = t2[t2["Metode"].str.startswith("LSTM")].iloc[0]
    elif m in ["Stacking A", "Stacking B"]:
        r = t2[t2["Metode"].str.startswith(m)].iloc[0]
    else:
        r = t2[t2["Metode"] == m].iloc[0]
    
    sd = float(r["SD_RMSE"]) if pd.notna(r.get("SD_RMSE")) else 0.0
    baris_v05.append({
        "metode": m,
        "RMSE": float(r["RMSE"]),
        "SD_RMSE": sd,
        "R2": float(r["R2"]),
        "MAE": float(r["MAE"]),
        "MAPE": float(r["MAPE"])
    })

data_v05 = pd.DataFrame(baris_v05)
data_v05.to_csv(f"{OUT_DIR}/data_v05.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
warna_bars_v05 = [WARNA[m] for m in metode_v05]
err_bars_v05 = [row["SD_RMSE"] if row["SD_RMSE"] > 0 else 0 for _, row in data_v05.iterrows()]

bars_v05 = ax.bar(data_v05["metode"], data_v05["RMSE"], yerr=err_bars_v05, capsize=4,
                  color=warna_bars_v05, edgecolor="black", linewidth=0.5)

rmse_base = float(data_v05.loc[data_v05["metode"] == "Baseline", "RMSE"].iloc[0])
ax.axhline(rmse_base, color="black", linestyle="--", linewidth=1.2, label=f"Baseline: {fmt_koma(rmse_base, prec=4)}")

for bar, row in zip(bars_v05, data_v05.itertuples()):
    val = row.RMSE
    sd_val = row.SD_RMSE
    teks = fmt_koma(val, prec=4)
    y_pos = val + (sd_val if sd_val > 0 else 0) + 0.002
    ax.text(bar.get_x() + bar.get_width()/2, y_pos, teks, ha="center", va="bottom", fontsize=11)

ax.set_ylim(0.25, 0.338)
ax.set_ylabel("RMSE (427 baris uji)")
ax.yaxis.set_major_formatter(fmt3)
plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v05_rmse_per_metode.png", dpi=200)
plt.close()

# ==============================================================================
# v06: Ablasi Stacking (Label diperbarui sesuai instruksi perbaikan)
# ==============================================================================
print("\n--- v06: Ablasi Stacking ---")
metode_v06_labels = [
    "Linear Regression",
    "Stacking tanpa LSTM (RF+XGB; meta Linear Regression)",
    "Stacking tanpa LSTM (RF+XGB+LR; meta Ridge)",
    "Stacking A",
    "Stacking B"
]

baris_v06 = []
for m_label in metode_v06_labels:
    if "Linear Regression" == m_label:
        r = t2[t2["Metode"] == "Linear Regression"].iloc[0]
    elif "meta Ridge" in m_label:
        r = t2[t2["Metode"].str.contains("Ridge")].iloc[0]
    elif "meta Linear Regression" in m_label:
        r = t2[t2["Metode"].str.contains("tanpa LSTM") & t2["Metode"].str.contains("Linear Regression")].iloc[0]
    elif m_label == "Stacking A":
        r = t2[t2["Metode"].str.startswith("Stacking A")].iloc[0]
    elif m_label == "Stacking B":
        r = t2[t2["Metode"].str.startswith("Stacking B")].iloc[0]
    
    sd = float(r["SD_RMSE"]) if pd.notna(r.get("SD_RMSE")) else 0.0
    baris_v06.append({
        "metode": m_label,
        "RMSE": float(r["RMSE"]),
        "SD_RMSE": sd,
        "R2": float(r["R2"]),
        "MAE": float(r["MAE"]),
        "MAPE": float(r["MAPE"])
    })

data_v06 = pd.DataFrame(baris_v06)
data_v06.to_csv(f"{OUT_DIR}/data_v06.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
warna_v06 = [WARNA["Linear Regression"], "#4a90e2", "#5c6bc0", WARNA["Stacking A"], WARNA["Stacking B"]]
err_v06 = [r["SD_RMSE"] if r["SD_RMSE"] > 0 else 0 for _, r in data_v06.iterrows()]

bars_v06 = ax.bar(range(len(data_v06)), data_v06["RMSE"], yerr=err_v06, capsize=4,
                  color=warna_v06, edgecolor="black", linewidth=0.5)

for bar, row in zip(bars_v06, data_v06.itertuples()):
    val = row.RMSE
    sd_val = row.SD_RMSE
    teks = fmt_koma(val, prec=4)
    y_pos = val + (sd_val if sd_val > 0 else 0) + 0.001
    ax.text(bar.get_x() + bar.get_width()/2, y_pos, teks, ha="center", va="bottom", fontsize=11)

ax.set_ylim(0.27, 0.308)
ax.set_ylabel("RMSE (427 baris uji)")
ax.yaxis.set_major_formatter(fmt3)

labels_wrap_v06 = [
    "Linear Regression",
    "Stacking tanpa LSTM\n(RF+XGB; meta Linear Regression)",
    "Stacking tanpa LSTM\n(RF+XGB+LR; meta Ridge)",
    "Stacking A",
    "Stacking B"
]
ax.set_xticks(range(len(labels_wrap_v06)))
ax.set_xticklabels(labels_wrap_v06, rotation=22, ha="right", fontsize=9.5)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v06_ablasi_stacking.png", dpi=200)
plt.close()

# ==============================================================================
# v07: Sebaran Prediksi (Label xH2O %)
# ==============================================================================
print("\n--- v07: Sebaran Prediksi ---")
pr = pd.read_csv("hasil_nf/s2_prediksi_long.csv")
ref_lr = pr[pr["model"] == "LR"].sort_values("pos")
y_true_427 = ref_lr["y_true"].to_numpy()
rerata_uji_427 = float(np.mean(y_true_427))

def get_pred_array(model_name):
    g = pr[pr["model"] == model_name]
    if g["seed"].nunique() == 1:
        return g.sort_values("pos")["y_pred"].to_numpy()
    piv = g.pivot(index="pos", columns="seed", values="y_pred")
    return piv.mean(axis=1).to_numpy()

pred_dict = {
    "Aktual": y_true_427,
    "Baseline": np.full_like(y_true_427, rerata_latih),
    "Linear Regression": get_pred_array("LR"),
    "Random Forest": get_pred_array("RF"),
    "XGBoost": get_pred_array("XGB"),
    "LSTM": get_pred_array("LSTM"),
    "Stacking A": get_pred_array("Stacking A"),
    "Stacking B": get_pred_array("Stacking B"),
}

data_v07 = pd.DataFrame(pred_dict)
data_v07.insert(0, "pos", ref_lr["pos"].values)
data_v07.to_csv(f"{OUT_DIR}/data_v07.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
labels_v07 = list(pred_dict.keys())
data_plot_v07 = [pred_dict[k] for k in labels_v07]
posisi = np.arange(len(labels_v07))

violins = ax.violinplot(data_plot_v07, positions=posisi, showmeans=True, showmedians=False, showextrema=True)

for i, pc in enumerate(violins["bodies"]):
    lbl = labels_v07[i]
    c = WARNA.get(lbl, "#333333") if lbl != "Aktual" else "#333333"
    pc.set_facecolor(c)
    pc.set_edgecolor("black")
    pc.set_alpha(0.65)
    pc.set_linewidth(0.8)

violins["cmeans"].set_color("black")
violins["cmeans"].set_linewidth(1.5)
violins["cmins"].set_color("gray")
violins["cmaxes"].set_color("gray")
violins["cbars"].set_color("gray")

ax.axhline(rerata_latih, color="black", linestyle="--", linewidth=1.2, label=f"Rerata Latih: {fmt_koma(rerata_latih, prec=4)}")
ax.axhline(rerata_uji_427, color=WARNA["LSTM"], linestyle=":", linewidth=1.5, label=f"Rerata Uji 427: {fmt_koma(rerata_uji_427, prec=4)}")

ax.set_xticks(posisi)
ax.set_xticklabels(labels_v07, rotation=20, ha="right")
ax.set_ylabel("xH₂O (%)")
ax.yaxis.set_major_formatter(fmt2)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v07_sebaran_prediksi.png", dpi=200)
plt.close()

# ==============================================================================
# v08: Bias vs Varians
# ==============================================================================
print("\n--- v08: Bias vs Varians ---")
baris_v08 = []
e_b = np.full_like(y_true_427, rerata_latih) - y_true_427
bias2_b = float(np.mean(e_b)**2)
var_b = float(np.var(e_b, ddof=0))
mse_b = bias2_b + var_b
rmse_b = float(np.sqrt(mse_b))
baris_v08.append({"metode": "Baseline", "bias2": bias2_b, "varians": var_b, "mse_total": mse_b, "rmse": rmse_b})

for m, tag in [("Linear Regression", "LR"), ("Random Forest", "RF"), ("XGBoost", "XGB")]:
    p = pr[pr["model"] == tag].sort_values("pos")["y_pred"].to_numpy()
    e = p - y_true_427
    b2 = float(np.mean(e)**2)
    v = float(np.var(e, ddof=0))
    baris_v08.append({"metode": m, "bias2": b2, "varians": v, "mse_total": b2 + v, "rmse": float(np.sqrt(b2 + v))})

for m in ["LSTM", "Stacking A", "Stacking B"]:
    sub = pr[pr["model"] == m]
    b2_s, v_s = [], []
    for s in sorted(sub["seed"].unique()):
        p = sub[sub["seed"] == s].sort_values("pos")["y_pred"].to_numpy()
        e = p - y_true_427
        b2_s.append(np.mean(e)**2)
        v_s.append(np.var(e, ddof=0))
    b2_mean = float(np.mean(b2_s))
    v_mean = float(np.mean(v_s))
    baris_v08.append({"metode": m, "bias2": b2_mean, "varians": v_mean, "mse_total": b2_mean + v_mean, "rmse": float(np.sqrt(b2_mean + v_mean))})

data_v08 = pd.DataFrame(baris_v08)
data_v08.to_csv(f"{OUT_DIR}/data_v08.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
bars_b2 = ax.bar(data_v08["metode"], data_v08["bias2"], label="Bias²", color="#d95f02", edgecolor="black", linewidth=0.5)
bars_var = ax.bar(data_v08["metode"], data_v08["varians"], bottom=data_v08["bias2"], label="Varians Galat", color="#2a6f97", edgecolor="black", linewidth=0.5)

for i, row in data_v08.iterrows():
    tot = row["mse_total"]
    rm = row["rmse"]
    ax.text(i, tot + 0.002, f"RMSE\n{fmt_koma(rm, prec=4)}", ha="center", va="bottom", fontsize=10)

ax.set_ylim(0, 0.125)
ax.set_ylabel("Komponen MSE (Bias² + Varians)")
ax.yaxis.set_major_formatter(fmt3)
plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v08_bias_vs_varians.png", dpi=200)
plt.close()

# ==============================================================================
# v09: RMSE vs rho (Legenda di luar plot)
# ==============================================================================
print("\n--- v09: RMSE vs rho ---")
m3 = pd.read_csv("hasil_nf/s3_metrik_per_rep.csv")
m3_k1 = m3[m3["kondisi"].isin(["clean", "rho10_k1", "rho20_k1", "rho30_k1", "rho40_k1"])].copy()
grp_v09 = m3_k1.groupby(["rho", "metode"])["RMSE"].agg(["mean", "std"]).reset_index()
grp_v09.columns = ["rho", "metode", "RMSE_mean", "RMSE_sd"]
grp_v09["RMSE_sd"] = grp_v09["RMSE_sd"].fillna(0.0)

data_v09 = grp_v09.sort_values(["metode", "rho"]).reset_index(drop=True)
data_v09.to_csv(f"{OUT_DIR}/data_v09.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
metode_v09_order = ["LR", "RF", "XGBoost", "LSTM", "Stacking A", "Stacking B"]
markers_v09 = {"LR": "o", "RF": "s", "XGBoost": "^", "LSTM": "D", "Stacking A": "v", "Stacking B": "P"}
nama_legenda_v09 = {"LR": "Linear Regression", "RF": "Random Forest", "XGBoost": "XGBoost", "LSTM": "LSTM", "Stacking A": "Stacking A", "Stacking B": "Stacking B"}

for m in metode_v09_order:
    sub = data_v09[data_v09["metode"] == m].sort_values("rho")
    c = WARNA[nama_legenda_v09[m]]
    ax.errorbar(sub["rho"], sub["RMSE_mean"], yerr=sub["RMSE_sd"],
                 marker=markers_v09[m], markersize=6, capsize=3,
                 color=c, label=nama_legenda_v09[m], linewidth=1.5)

ax.set_xlabel("Tingkat Derau Latih ρ (%) [κ = 1]")
ax.set_ylabel("RMSE (427 baris uji)")
ax.yaxis.set_major_formatter(fmt3)
# Legenda di luar area plot (di bawah sumbu x)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=True,
          facecolor="white", edgecolor="#cccccc", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v09_rmse_vs_rho.png", dpi=200)
plt.close()

# ==============================================================================
# v10: Heatmap deltaRMSE
# ==============================================================================
print("\n--- v10: Heatmap deltaRMSE ---")
b3 = pd.read_csv("hasil_nf/s3_tabel_deltaRMSE.csv")
data_v10 = b3.copy()
data_v10.to_csv(f"{OUT_DIR}/data_v10.csv", index=False)

kondisi_order = ["rho10_k1", "rho20_k1", "rho30_k1", "rho40_k1", "rho40_k2", "rho40_k4"]
kondisi_labels = ["ρ=10%, κ=1", "ρ=20%, κ=1", "ρ=30%, κ=1", "ρ=40%, κ=1", "ρ=40%, κ=2", "ρ=40%, κ=4"]
metode_order = ["LR", "RF", "XGBoost", "LSTM", "Stacking A", "Stacking B"]

piv_drmse = data_v10.pivot(index="metode", columns="kondisi", values="dRMSE_mean").loc[metode_order, kondisi_order]
piv_det = data_v10.pivot(index="metode", columns="kondisi", values="terdeteksi (CI tidak memuat 0)").loc[metode_order, kondisi_order]

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
im = ax.imshow(piv_drmse.values, cmap="Reds", aspect="auto")

cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("ΔRMSE Rerata")
cbar.ax.yaxis.set_major_formatter(fmt3)

ax.set_xticks(np.arange(len(kondisi_labels)))
ax.set_yticks(np.arange(len(metode_order)))
ax.set_xticklabels(kondisi_labels, rotation=20, ha="right")
ax.set_yticklabels(metode_order)

for i in range(len(metode_order)):
    for j in range(len(kondisi_order)):
        val = piv_drmse.iloc[i, j]
        is_det = piv_det.iloc[i, j] == "ya"
        tanda = "*" if is_det else ""
        teks = f"{fmt_koma(val, prec=4)}{tanda}"
        color = "white" if val > piv_drmse.values.max() * 0.6 else "black"
        ax.text(j, i, teks, ha="center", va="center", color=color, fontsize=10, fontweight="bold" if is_det else "normal")

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v10_heatmap_deltaRMSE.png", dpi=200)
plt.close()

# ==============================================================================
# v11: Daya Uji kappa
# ==============================================================================
print("\n--- v11: Daya Uji kappa ---")
k_kondisi = ["rho40_k1", "rho40_k2", "rho40_k4"]
sub_k = b3[b3["kondisi"].isin(k_kondisi)].copy()
sub_k["kappa"] = sub_k["kondisi"].map({"rho40_k1": 1, "rho40_k2": 2, "rho40_k4": 4})
sub_k = sub_k.sort_values(["metode", "kappa"]).reset_index(drop=True)
sub_k.to_csv(f"{OUT_DIR}/data_v11.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
x_base = np.arange(len(metode_order))
lebar = 0.25
warna_k = {1: "#90caf9", 2: "#fb8c00", 4: "#c62828"}

for idx_k, kp in enumerate([1, 2, 4]):
    dat_k = sub_k[sub_k["kappa"] == kp].set_index("metode").loc[metode_order]
    y_vals = dat_k["dRMSE_mean"].values
    err_low = y_vals - dat_k["CI95_bawah"].values
    err_high = dat_k["CI95_atas"].values - y_vals
    yerr = [err_low, err_high]
    
    pos_bars = x_base + (idx_k - 1) * lebar
    ax.bar(pos_bars, y_vals, width=lebar, yerr=yerr, capsize=3,
           color=warna_k[kp], edgecolor="black", linewidth=0.5, label=f"κ = {kp}")

ax.set_xticks(x_base)
ax.set_xticklabels(metode_order)
ax.set_ylabel("ΔRMSE (ρ = 40%)")
ax.yaxis.set_major_formatter(fmt3)
ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v11_daya_uji_kappa.png", dpi=200)
plt.close()

# ==============================================================================
# v12: Skill Retention (Skala TwoSlopeNorm penuh tanpa terpotong)
# ==============================================================================
print("\n--- v12: Skill Retention ---")
sk = pd.read_csv("hasil_nf/s3_tabel_skill.csv")
data_v12 = sk.copy()
data_v12.to_csv(f"{OUT_DIR}/data_v12.csv", index=False)

piv_sk = data_v12.pivot(index="metode", columns="kondisi", values="skill_retention_%").loc[metode_order, kondisi_order]

val_min = float(piv_sk.values.min())
val_max = float(piv_sk.values.max())
norm_v12 = TwoSlopeNorm(vcenter=0.0, vmin=val_min, vmax=val_max)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
im_sk = ax.imshow(piv_sk.values, cmap="RdYlBu", aspect="auto", norm=norm_v12)

cbar_sk = ax.figure.colorbar(im_sk, ax=ax, fraction=0.046, pad=0.04)
cbar_sk.set_label("Skill Retention (%)")

ax.set_xticks(np.arange(len(kondisi_labels)))
ax.set_yticks(np.arange(len(metode_order)))
ax.set_xticklabels(kondisi_labels, rotation=20, ha="right")
ax.set_yticklabels(metode_order)

for i in range(len(metode_order)):
    for j in range(len(kondisi_order)):
        val = piv_sk.iloc[i, j]
        if pd.isna(val):
            teks = "NaN"
            ax.text(j, i, teks, ha="center", va="center", color="#777777", fontsize=10)
        else:
            teks = f"{fmt_koma(val, prec=1)}%"
            color = "white" if (val < -100 or val > 80) else "black"
            ax.text(j, i, teks, ha="center", va="center", color=color, fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v12_skill_retention.png", dpi=200)
plt.close()

# ==============================================================================
# v13: Alur Penelitian (Tata Letak Bersih & Teks Terbungkus Rapi)
# ==============================================================================
print("\n--- v13: Alur Penelitian ---")
langkah_v13 = [
    "(1) Data operasional Rotary Kiln #5 · 3.486 baris, 11 fitur sensor",
    "(2) Pembagian kronologis · latih 2.684, uji 802 (SPLIT 2025-04-08 17:00)",
    "(3) Blok kontinu selang 2 jam · 1.123 target latih (1.963 baris), 427 target uji (647 baris)",
    "(4) CV rolling-origin 4 fold → prediksi out-of-fold (923 baris)",
    "(5) Model: Linear Regression, Random Forest, XGBoost, LSTM, Stacking A dan B",
    "(6) Evaluasi 427 baris uji · RMSE, MAE, MAPE, R²",
    "(7) Uji derau pada target data latih · ρ = 10–40%, κ = 1, 2, 4",
    "(8) CI95 bootstrap dua sumber · 2.000 replikasi"
]

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
ax.set_xlim(0, 9)
ax.set_ylim(0, 5)
ax.axis("off")

box_w = 1.85
box_h = 1.75
gap_x = 0.35
margin_x = (9.0 - (4 * box_w + 3 * gap_x)) / 2.0
xs = [margin_x + i * (box_w + gap_x) for i in range(4)]

y_top = 2.7
y_bot = 0.45

# Baris Atas: Langkah 1 -> 2 -> 3 -> 4
for i in range(4):
    bx = xs[i]
    by = y_top
    rect = patches.FancyBboxPatch((bx, by), box_w, box_h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                 linewidth=1.2, edgecolor="#2a6f97", facecolor="#f0f6fa")
    ax.add_patch(rect)
    txt = textwrap.fill(langkah_v13[i], width=21)
    ax.text(bx + box_w/2, by + box_h/2, txt, ha="center", va="center", fontsize=10, multialignment="center", linespacing=1.25)
    
    if i < 3:
        ax.annotate("", xy=(xs[i+1], by + box_h/2), xytext=(bx + box_w, by + box_h/2),
                    arrowprops=dict(arrowstyle="->", color="#2a6f97", lw=2, mutation_scale=15))

# Baris Bawah (Snake): Langkah 5 (kanan) <- 6 <- 7 <- 8 (kiri)
bot_indices = [3, 2, 1, 0]
for idx_pos, col_i in enumerate(bot_indices):
    step_num = 4 + idx_pos
    bx = xs[col_i]
    by = y_bot
    rect = patches.FancyBboxPatch((bx, by), box_w, box_h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                 linewidth=1.2, edgecolor="#7b5ea7", facecolor="#f8f4fc")
    ax.add_patch(rect)
    txt = textwrap.fill(langkah_v13[step_num], width=21)
    ax.text(bx + box_w/2, by + box_h/2, txt, ha="center", va="center", fontsize=10, multialignment="center", linespacing=1.25)
    
    if idx_pos < 3:
        next_bx = xs[bot_indices[idx_pos+1]]
        ax.annotate("", xy=(next_bx + box_w, by + box_h/2), xytext=(bx, by + box_h/2),
                    arrowprops=dict(arrowstyle="->", color="#7b5ea7", lw=2, mutation_scale=15))

# Panah Vertikal dari Langkah 4 ke Langkah 5
ax.annotate("", xy=(xs[3] + box_w/2, y_bot + box_h), xytext=(xs[3] + box_w/2, y_top),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=2, mutation_scale=15))

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v13_alur_penelitian.png", dpi=200)
plt.close()

print("\n=== SEMUA VISUALISASI SELESAI DIPERBARUI ===")

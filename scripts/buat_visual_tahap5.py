"""Skrip pembuatan 5 visualisasi (v14 - v18) untuk Tahap 5 skripsi xH2O Rotary Kiln.

Membuat gambar v14 - v18 dan berkas data pendamping (data_v14.csv - data_v18.csv)
di folder hasil_nf/visual/ berdasarkan data s5_* di hasil_nf/.
"""
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

D = "hasil_nf"
OUT_DIR = "hasil_nf/visual"
os.makedirs(OUT_DIR, exist_ok=True)

# Aturan gaya visualisasi dasar
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.titlesize": 12,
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

print("=== MEMULAI PEMBUATAN VISUALISASI TAHAP 5 (v14 - v18) ===")

# ==============================================================================
# v14: RMSE per Fold
# ==============================================================================
print("\n--- v14: RMSE per Fold ---")
df_fold = pd.read_csv(f"{D}/s5_rmse_per_fold.csv")

metode_v14 = [
    "Baseline (rata-rata latih)",
    "Linear Regression",
    "Random Forest",
    "XGBoost",
    "LSTM",
    "Stacking A",
    "Stacking B"
]

baris_v14 = []
for m in metode_v14:
    sub = df_fold[df_fold["metode"] == m]
    if m in ["LSTM", "Stacking A", "Stacking B"]:
        sub_seed = sub[sub["seed"] > 0]
        agg = sub_seed.groupby("fold")["RMSE"].agg(["mean", "std"]).reset_index()
        for _, r in agg.iterrows():
            baris_v14.append({
                "metode": m,
                "fold": int(r["fold"]),
                "RMSE_mean": float(r["mean"]),
                "RMSE_std": float(r["std"])
            })
    else:
        sub_det = sub[sub["seed"] == 0]
        for _, r in sub_det.iterrows():
            baris_v14.append({
                "metode": m,
                "fold": int(r["fold"]),
                "RMSE_mean": float(r["RMSE"]),
                "RMSE_std": 0.0
            })

data_v14 = pd.DataFrame(baris_v14)
data_v14.to_csv(f"{OUT_DIR}/data_v14.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)

peta_label = {
    "Baseline (rata-rata latih)": ("Baseline", WARNA["Baseline"], "--", "s"),
    "Linear Regression": ("Linear Regression", WARNA["Linear Regression"], "-", "o"),
    "Random Forest": ("Random Forest", WARNA["Random Forest"], "-", "^"),
    "XGBoost": ("XGBoost", WARNA["XGBoost"], "-", "v"),
    "LSTM": ("LSTM (rerata 20 seed)", WARNA["LSTM"], "-", "d"),
    "Stacking A": ("Stacking A (rerata 20 seed)", WARNA["Stacking A"], "-", "p"),
    "Stacking B": ("Stacking B (rerata 20 seed)", WARNA["Stacking B"], "-", "h"),
}

folds = [1, 2, 3, 4]
for m in metode_v14:
    sub = data_v14[data_v14["metode"] == m].sort_values("fold")
    lbl, c, ls, mk = peta_label[m]
    if sub["RMSE_std"].sum() > 0:
        ax.errorbar(sub["fold"], sub["RMSE_mean"], yerr=sub["RMSE_std"],
                     label=lbl, color=c, linestyle=ls, marker=mk, capsize=3, linewidth=1.5, markersize=6)
    else:
        ax.plot(sub["fold"], sub["RMSE_mean"],
                label=lbl, color=c, linestyle=ls, marker=mk, linewidth=1.5, markersize=6)

ax.set_xticks(folds)
ax.set_xticklabels([f"Fold 1\n(n = 263)", f"Fold 2\n(n = 243)", f"Fold 3\n(n = 231)", f"Fold 4\n(n = 186)"])
ax.set_xlabel("Fold Validasi Kronologis (Out-of-Fold)")
ax.set_ylabel("RMSE")
ax.yaxis.set_major_formatter(fmt3)
ax.set_ylim(0.27, 0.355)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.5)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v14_rmse_per_fold.png", dpi=200)
plt.close()
print("v14 selesai.")

# ==============================================================================
# v15: CV Stabilitas
# ==============================================================================
print("\n--- v15: CV Stabilitas ---")
df_stab = pd.read_csv(f"{D}/s5_cv_stabilitas.csv")
df_stab.to_csv(f"{OUT_DIR}/data_v15.csv", index=False)

metode_v15_order = [
    "Baseline (rata-rata latih)",
    "Linear Regression",
    "Random Forest",
    "XGBoost",
    "LSTM",
    "Stacking A",
    "Stacking B",
    "Stacking tanpa LSTM (RF+XGB; meta Linear Regression)",
    "Stacking tanpa LSTM (RF+XGB+LR; meta Ridge)"
]

labels_wrap_v15 = [
    "Baseline",
    "Linear Regression",
    "Random Forest",
    "XGBoost",
    "LSTM",
    "Stacking A",
    "Stacking B",
    "Stacking tanpa LSTM\n(RF+XGB; meta Linear Regression)",
    "Stacking tanpa LSTM\n(RF+XGB+LR; meta Ridge)"
]

cv_vals = []
colors_v15 = []
hatches_v15 = []
for m in metode_v15_order:
    row = df_stab[df_stab["metode"] == m].iloc[0]
    cv_vals.append(float(row["CV_%"]))
    if "tanpa LSTM" in m:
        if "Linear Regression" in m:
            colors_v15.append(WARNA["Stacking A"])
            hatches_v15.append("///")
        else:
            colors_v15.append(WARNA["Stacking B"])
            hatches_v15.append("\\\\\\")
    else:
        short_m = m.replace(" (rata-rata latih)", "")
        colors_v15.append(WARNA.get(short_m, "#555555"))
        hatches_v15.append(None)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
x_pos = np.arange(len(metode_v15_order))
bars_v15 = ax.bar(x_pos, cv_vals, color=colors_v15, edgecolor="black", linewidth=0.6, width=0.65)

for bar, h in zip(bars_v15, hatches_v15):
    if h is not None:
        bar.set_hatch(h)

for bar, val in zip(bars_v15, cv_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{fmt_koma(val, 2)}%",
            ha="center", va="bottom", fontsize=9.5)

ax.set_xticks(x_pos)
ax.set_xticklabels(labels_wrap_v15, rotation=35, ha="right", fontsize=9.5)
ax.set_ylabel("Koefisien Variasi Antarfold (CV, %)")
ax.yaxis.set_major_formatter(fmt2)
ax.set_ylim(0, max(cv_vals) * 1.18)
ax.grid(True, axis="y", linestyle=":", alpha=0.6)

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="white", edgecolor="black", hatch="///", label="Ablasi: Stacking tanpa LSTM A"),
    Patch(facecolor="white", edgecolor="black", hatch="\\\\\\", label="Ablasi: Stacking tanpa LSTM B")
]
ax.legend(handles=legend_elements, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.5)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v15_cv_stabilitas.png", dpi=200)
plt.close()
print("v15 selesai.")

# ==============================================================================
# v16: Koefisien Meta-Learner
# ==============================================================================
print("\n--- v16: Koefisien Meta-Learner ---")
df_meta = pd.read_csv(f"{D}/s5_meta_koefisien_ringkas.csv")
df_meta.to_csv(f"{OUT_DIR}/data_v16.csv", index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5), dpi=200)

# Panel 1: Stacking A
suku_a = ["RF", "XGB", "LSTM", "intersep"]
mean_a, std_a, det_a = [], [], []
for s in suku_a:
    row = df_meta[(df_meta["meta"] == "Stacking A") & (df_meta["suku"] == s)].iloc[0]
    mean_a.append(float(row["mean"]))
    std_a.append(float(row["std"]))
    row_det = df_meta[(df_meta["meta"] == "Stacking tanpa LSTM A") & (df_meta["suku"] == s)]
    if len(row_det) > 0:
        det_a.append(float(row_det.iloc[0]["mean"]))
    else:
        det_a.append(np.nan)

x_a = np.arange(len(suku_a))
ax1.bar(x_a, mean_a, yerr=std_a, capsize=4, color=WARNA["Stacking A"], edgecolor="black", linewidth=0.6, width=0.55,
        label="Stacking A (rerata ± SD 20 seed)")
ax1.scatter(x_a, det_a, color="black", marker="D", s=45, zorder=5, label="Tanpa LSTM (baseline ablasi)")

for i, (m_val, s_val) in enumerate(zip(mean_a, std_a)):
    offset = 0.04 if m_val >= 0 else -0.07
    ax1.text(i, m_val + (s_val if m_val >= 0 else -s_val) + offset, fmt_koma(m_val, 3),
             ha="center", va="bottom" if m_val >= 0 else "top", fontsize=9)

ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax1.set_xticks(x_a)
ax1.set_xticklabels(["RF", "XGB", "LSTM", "Intersep"])
ax1.set_ylabel("Nilai Koefisien / Intersep")
ax1.set_xlabel("Suku Model (Meta Linear Regression)")
ax1.yaxis.set_major_formatter(fmt2)
ax1.set_ylim(-0.25, 1.15)
ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)

# Panel 2: Stacking B
suku_b = ["RF", "XGB", "LSTM", "LR", "intersep"]
mean_b, std_b, det_b = [], [], []
for s in suku_b:
    row = df_meta[(df_meta["meta"] == "Stacking B") & (df_meta["suku"] == s)].iloc[0]
    mean_b.append(float(row["mean"]))
    std_b.append(float(row["std"]))
    row_det = df_meta[(df_meta["meta"] == "Stacking tanpa LSTM B") & (df_meta["suku"] == s)]
    if len(row_det) > 0:
        det_b.append(float(row_det.iloc[0]["mean"]))
    else:
        det_b.append(np.nan)

x_b = np.arange(len(suku_b))
ax2.bar(x_b, mean_b, yerr=std_b, capsize=4, color=WARNA["Stacking B"], edgecolor="black", linewidth=0.6, width=0.55,
        label="Stacking B (rerata ± SD 20 seed)")
ax2.scatter(x_b, det_b, color="black", marker="D", s=45, zorder=5, label="Tanpa LSTM (baseline ablasi)")

for i, (m_val, s_val) in enumerate(zip(mean_b, std_b)):
    offset = 0.03 if m_val >= 0 else -0.06
    ax2.text(i, m_val + (s_val if m_val >= 0 else -s_val) + offset, fmt_koma(m_val, 3),
             ha="center", va="bottom" if m_val >= 0 else "top", fontsize=9)

ax2.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax2.set_xticks(x_b)
ax2.set_xticklabels(["RF", "XGB", "LSTM", "LR", "Intersep"])
ax2.set_xlabel("Suku Model (Meta Ridge α=1)")
ax2.yaxis.set_major_formatter(fmt2)
ax2.set_ylim(-0.15, 0.75)
ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v16_koefisien_meta.png", dpi=200)
plt.close()
print("v16 selesai.")

# ==============================================================================
# v17: Indeks Retensi RMSE
# ==============================================================================
print("\n--- v17: Indeks Retensi RMSE ---")
df_ri = pd.read_csv(f"{D}/s5_tabel_RI_RMSE.csv")
df_ri.to_csv(f"{OUT_DIR}/data_v17.csv", index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5), dpi=200)

metode_ri_order = ["LR", "RF", "XGBoost", "LSTM", "Stacking A", "Stacking B"]
warna_ri = {
    "LR": WARNA["Linear Regression"],
    "RF": WARNA["Random Forest"],
    "XGBoost": WARNA["XGBoost"],
    "LSTM": WARNA["LSTM"],
    "Stacking A": WARNA["Stacking A"],
    "Stacking B": WARNA["Stacking B"]
}

# Panel 1: Garis RI terhadap rho (kappa=1)
rhos = [10, 20, 30, 40]
for m in metode_ri_order:
    sub = df_ri[(df_ri["metode"] == m) & (df_ri["kondisi"].isin(["rho10_k1", "rho20_k1", "rho30_k1", "rho40_k1"]))].copy()
    sub["rho"] = sub["kondisi"].map({"rho10_k1": 10, "rho20_k1": 20, "rho30_k1": 30, "rho40_k1": 40})
    sub = sub.sort_values("rho")
    yerr = [sub["RI_RMSE"] - sub["CI95_bawah"], sub["CI95_atas"] - sub["RI_RMSE"]]
    ax1.errorbar(sub["rho"], sub["RI_RMSE"], yerr=yerr, marker="o", label=m, color=warna_ri[m],
                 capsize=3, linewidth=1.5, markersize=5)

ax1.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="RI = 1,00 (kondisi bersih)")
ax1.set_xlabel("Rasio Injeksi Derau ρ (%) [pada κ = 1]")
ax1.set_ylabel("Indeks Retensi RMSE (RI)")
ax1.set_xticks(rhos)
ax1.set_xticklabels(["10%", "20%", "30%", "40%"])
ax1.yaxis.set_major_formatter(fmt3)
ax1.set_ylim(0.992, 1.018)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)

# Panel 2: Batang RI pada rho=40% untuk kappa=1, 2, 4
kappas = ["rho40_k1", "rho40_k2", "rho40_k4"]
kappa_labels = ["κ = 1", "κ = 2", "κ = 4"]
x_grp = np.arange(len(kappas))
n_m = len(metode_ri_order)
bar_w = 0.12

for i, m in enumerate(metode_ri_order):
    sub = df_ri[(df_ri["metode"] == m) & (df_ri["kondisi"].isin(kappas))].set_index("kondisi").loc[kappas]
    pos = x_grp + (i - (n_m - 1) / 2) * bar_w
    y_vals = sub["RI_RMSE"].to_numpy()
    yerr = [y_vals - sub["CI95_bawah"].to_numpy(), sub["CI95_atas"].to_numpy() - y_vals]
    ax2.bar(pos, y_vals, yerr=yerr, width=bar_w, color=warna_ri[m], edgecolor="black", linewidth=0.5,
            capsize=2, label=m)

ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
ax2.set_xlabel("Kekuatan Derau (pada ρ = 40%)")
ax2.set_ylabel("Indeks Retensi RMSE (RI)")
ax2.set_xticks(x_grp)
ax2.set_xticklabels(kappa_labels)
ax2.yaxis.set_major_formatter(fmt2)
ax2.set_ylim(0.95, 1.25)
ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v17_indeks_retensi_rmse.png", dpi=200)
plt.close()
print("v17 selesai.")

# ==============================================================================
# v18: Level dan Bias OOF
# ==============================================================================
print("\n--- v18: Level dan Bias OOF ---")
df_stat = pd.read_csv(f"{D}/s5_oof_statistik.csv")
df_stat.to_csv(f"{OUT_DIR}/data_v18.csv", index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5), dpi=200)

# Panel 1: Tiga batang rerata xH2O
val_oof = float(df_stat[df_stat["besaran"].str.contains("pada baris OOF")]["nilai"].iloc[0])
val_train = float(df_stat[df_stat["besaran"].str.contains("seluruh data latih")]["nilai"].iloc[0])
val_test = float(df_stat[df_stat["besaran"].str.contains("427 baris uji")]["nilai"].iloc[0])

labels_p1 = ["Baris OOF\n(n = 923)", "Seluruh Latih\n(n = 2.681)", "Data Uji\n(n = 427)"]
vals_p1 = [val_oof, val_train, val_test]
colors_p1 = ["#5c6bc0", "#2a6f97", "#e07a1f"]

bars_p1 = ax1.bar(range(3), vals_p1, color=colors_p1, edgecolor="black", linewidth=0.6, width=0.55)
for bar, v in zip(bars_p1, vals_p1):
    ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{fmt_koma(v, 4)}%",
             ha="center", va="bottom", fontsize=10)

ax1.set_xticks(range(3))
ax1.set_xticklabels(labels_p1)
ax1.set_ylabel("Rerata xH₂O (%)")
ax1.yaxis.set_major_formatter(fmt2)
ax1.set_ylim(0, 1.05)
ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

# Panel 2: Batang bias rerata prediksi pada OOF
val_lr = float(df_stat[df_stat["besaran"].str.contains("Linear Regression")]["nilai"].iloc[0])
val_rf = float(df_stat[df_stat["besaran"].str.contains("Random Forest")]["nilai"].iloc[0])
val_xgb = float(df_stat[df_stat["besaran"].str.contains("XGBoost")]["nilai"].iloc[0])
val_lstm = float(df_stat[df_stat["besaran"].str.contains("LSTM")]["nilai"].iloc[0])

labels_p2 = ["Linear\nRegression", "Random\nForest", "XGBoost", "LSTM\n(20 seed)"]
vals_p2 = [val_lr, val_rf, val_xgb, val_lstm]
colors_p2 = [WARNA["Linear Regression"], WARNA["Random Forest"], WARNA["XGBoost"], WARNA["LSTM"]]

bars_p2 = ax2.bar(range(4), vals_p2, color=colors_p2, edgecolor="black", linewidth=0.6, width=0.55)
for bar, v in zip(bars_p2, vals_p2):
    sign = "+" if v > 0 else ""
    ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.0015, f"{sign}{fmt_koma(v, 4)}%",
             ha="center", va="bottom", fontsize=9.5)

ax2.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax2.set_xticks(range(4))
ax2.set_xticklabels(labels_p2)
ax2.set_ylabel("Bias Rerata Prediksi pada OOF (%)")
ax2.yaxis.set_major_formatter(fmt3)
ax2.set_ylim(0, 0.088)
ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/v18_level_dan_bias_oof.png", dpi=200)
plt.close()
print("v18 selesai.")

print("\n=== SEMUA VISUALISASI TAHAP 5 SELESAI DIBUAT ===")

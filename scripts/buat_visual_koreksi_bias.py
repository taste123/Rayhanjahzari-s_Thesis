"""v22: Visual percobaan koreksi level (Tahap 6) untuk slide Semhas.

Panel kiri : RMSE 427 baris uji untuk LR/RF/XGBoost sebelum dan sesudah
             dikurangi konstanta bias OOF, dibandingkan garis Stacking A dan B.
Panel kanan: CI95 block bootstrap selisih RMSE (model terkoreksi - Stacking A).
             Garis yang memotong nol = tidak berbeda nyata.

Sumber data (sudah ada, tidak melatih ulang apa pun):
  hasil_nf/s6_uji_427.csv, hasil_nf/s6_bootstrap.csv, hasil_nf/s6_bias_oof.csv
Keluaran:
  hasil_nf/visual/v22_koreksi_bias_rmse.png + hasil_nf/visual/data_v22.csv
"""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE = Path(__file__).resolve().parent / "hasil_nf"
OUT_DIR = BASE / "visual"
OUT_PNG = OUT_DIR / "v22_koreksi_bias_rmse.png"
OUT_CSV = OUT_DIR / "data_v22.csv"

MODELS = ["Linear Regression", "Random Forest", "XGBoost"]
C_RAW, C_KOR, C_A, C_B, INK, MUT = "#9FB5B4", "#D35400", "#0F5C5E", "#7A5C99", "#1F2D2D", "#5B6B6B"


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def main():
    uji = pd.read_csv(BASE / "s6_uji_427.csv").set_index("metode")
    boot = pd.read_csv(BASE / "s6_bootstrap.csv").set_index("pembanding")
    bias = pd.read_csv(BASE / "s6_bias_oof.csv").set_index("model")

    rows = []
    for m in MODELS:
        key = f"{m} + koreksi konstanta - Stacking A"
        rows.append({
            "model": m,
            "rmse_mentah": uji.loc[m, "RMSE"],
            "rmse_koreksi": uji.loc[f"{m} + koreksi konstanta", "RMSE"],
            "bias_oof": bias.loc[m, "bias_OOF"],
            "dRMSE_vs_A": boot.loc[key, "dRMSE"],
            "ci_bawah": boot.loc[key, "CI95_bawah"],
            "ci_atas": boot.loc[key, "CI95_atas"],
            "ci_memuat_0": bool(boot.loc[key, "CI_memuat_0"]),
        })
    d = pd.DataFrame(rows)
    rmse_a = uji.loc["Stacking A (rata-rata 20 seed) [tahap 2]", "RMSE"]
    rmse_b = uji.loc["Stacking B (rata-rata 20 seed) [tahap 2]", "RMSE"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=220,
                                  gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.32})
    x = np.arange(len(d)); w = 0.36
    b1 = ax.bar(x - w / 2, d.rmse_mentah, w, color=C_RAW, label="Sebelum koreksi (mentah)")
    b2 = ax.bar(x + w / 2, d.rmse_koreksi, w, color=C_KOR, label="Sesudah dikurangi konstanta bias OOF")
    ax.axhline(rmse_a, color=C_A, ls="--", lw=2, label=f"Stacking A ({koma(rmse_a)}); Stacking B {koma(rmse_b)}")
    for bar, v in zip(b1, d.rmse_mentah):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0006, koma(v), ha="center", va="bottom", fontsize=11, color=INK)
    for bar, v in zip(b2, d.rmse_koreksi):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0006, koma(v), ha="center", va="bottom", fontsize=11, color=C_KOR, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n(b = {koma(b)})" for m, b in zip(d.model, d.bias_oof)], fontsize=11)
    ax.set_ylim(0.27, 0.318)
    ax.set_ylabel("RMSE (427 baris uji)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v, 3)))
    ax.set_title("RMSE sebelum vs sesudah koreksi level", fontsize=13, fontweight="bold", color=C_A, loc="left")
    ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    ax.grid(axis="y", color="#E3ECEC"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    y = np.arange(len(d))[::-1]
    for yy, r in zip(y, d.itertuples()):
        col = C_KOR if r.ci_memuat_0 else INK
        ax2.plot([r.ci_bawah, r.ci_atas], [yy, yy], color=col, lw=3, solid_capstyle="round")
        ax2.plot(r.dRMSE_vs_A, yy, "o", color=col, ms=9)
        ax2.text(r.ci_atas + 0.0004, yy, f"{koma(r.dRMSE_vs_A)}\n[{koma(r.ci_bawah)}; {koma(r.ci_atas)}]",
                 va="center", fontsize=9, color=MUT)
    ax2.axvline(0, color=INK, lw=1.2)
    ax2.set_yticks(y); ax2.set_yticklabels([f"{m}\n+ koreksi" for m in d.model], fontsize=11)
    ax2.set_xlim(-0.0065, 0.0125); ax2.set_ylim(-0.6, len(d) - 0.4)
    ax2.set_xticks(np.arange(-0.006, 0.0121, 0.003))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v, 3)))
    ax2.set_xlabel("Selisih RMSE terhadap Stacking A (negatif = lebih baik)")
    ax2.set_title("CI95 block bootstrap: semua memuat 0", fontsize=13, fontweight="bold", color=C_A, loc="left")
    ax2.grid(axis="x", color="#E3ECEC"); ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.text(0.01, 0.005, "b = rerata (prediksi − aktual) pada 923 baris OOF data latih; data uji tidak dipakai untuk menaksir b. "
             "Sumbu y kiri dimulai dari 0,27. Sumber: s6_uji_427.csv, s6_bootstrap.csv.", fontsize=8.5, color=MUT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, facecolor="white"); plt.close(fig)
    d.assign(rmse_stacking_A=rmse_a, rmse_stacking_B=rmse_b).to_csv(OUT_CSV, index=False)
    print(f"Tersimpan: {OUT_PNG}")
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

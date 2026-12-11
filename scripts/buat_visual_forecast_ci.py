"""Buat 2 versi visualisasi Actual vs Model Prediction + Pita Kepercayaan 90%
mengikuti gaya grafik magang yang disetujui dosen pembimbing (kedua seri berbentuk garis):
1. Versi 1: Seluruh 427 data uji (indeks 0-426, 9 April - 29 Juni 2025)
2. Versi 2: Potongan 40 data berurutan terbaik (indeks 214-253 pada blok471, 11-14 Mei 2025)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

PRED_CSV = "/Users/raynzf/skripsi/training/hasil_nf/s2_prediksi_long.csv"
CV_CSV = "/Users/raynzf/skripsi/training/hasil_nf/s5_cv_stabilitas.csv"
OUT_DIR = "/Users/raynzf/skripsi/training/hasil_nf/visual"
OUT_ALL = f"{OUT_DIR}/v20_forecast_ci_seluruh_427.png"
OUT_BEST = f"{OUT_DIR}/v21_forecast_ci_terbaik_40.png"


def fmt_koma(x, _pos=None):
    return f"{x:.2f}".replace(".", ",")


def plot_versi(df_sub, x_vals, title, subtitle, xlabel, out_path, is_full=False):
    sigma_oof = 0.2905  # rerata RMSE antar-fold validasi Stacking A (dari s5_cv_stabilitas.csv)
    z90 = 1.645         # selang kepercayaan 90%
    half_w = z90 * sigma_oof

    y_act = df_sub["y_true"].to_numpy()
    y_pred = df_sub["stack_a"].to_numpy()
    lower = np.clip(y_pred - half_w, 0.0, None)
    upper = y_pred + half_w

    rmse = float(np.sqrt(np.mean((y_act - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_act - y_pred)))
    picp = float(np.mean((y_act >= lower) & (y_act <= upper)) * 100)

    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=220)

    # 1. Pita ketidakpastian 90%
    ax.fill_between(
        x_vals, lower, upper,
        color="#BDBDBD", alpha=0.38,
        label=f"Rentang Potensial (Interval Residual OOF 90%, PICP = {picp:.1f}%)"
    )

    # 2. Garis Aktual & Garis Prediksi
    if is_full:
        ax.plot(x_vals, y_act, color="#1B2631", lw=1.05, marker="o", ms=2.2, alpha=0.85,
                label="Aktual Lab (xH₂O Uji)")
        ax.plot(x_vals, y_pred, color="#E52B2B", lw=1.25, marker="x", ms=2.8, alpha=0.92,
                label="Prediksi Model (Stacking A, Rerata 20 Seed)")
    else:
        ax.plot(x_vals, y_act, color="#1B2631", lw=1.65, marker="o", ms=4.8, alpha=0.92,
                label="Aktual Lab (xH₂O Uji)")
        ax.plot(x_vals, y_pred, color="#E52B2B", lw=1.80, marker="x", ms=5.5, mew=1.5,
                label="Prediksi Model (Stacking A, Rerata 20 Seed)")

    ax.axhline(1.0, color="#64748B", ls="--", lw=0.9, alpha=0.75, label="Batas Spesifikasi (1,00%)")

    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=18)
    ax.text(0.5, 1.015, subtitle + f"  |  RMSE = {rmse:.4f}  ·  MAE = {mae:.4f}  ·  PICP 90% = {picp:.1f}%",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color="#334155")

    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel("Nilai xH₂O (%)", fontsize=10.5)
    ax.set_ylim(0.05, 2.38 if is_full else 2.20)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_koma))
    ax.grid(True, linestyle="-", alpha=0.22, color="#94A3B8")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    if not is_full:
        # Tampilkan tanggal ringkas tiap 6 titik pada cuplikan 40 data agar terbaca rapi
        step = 5
        tick_pos = x_vals[::step]
        tick_lbl = [f"{idx}\n({ts.strftime('%d Mei %H:%M')})" for idx, ts in zip(tick_pos, df_sub["ds"].iloc[::step])]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_lbl, fontsize=8.5)
    else:
        ax.set_xlim(-4, len(x_vals) + 3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Tersimpan: {out_path} | n={len(df_sub)} | RMSE={rmse:.4f} | MAE={mae:.4f} | PICP={picp:.2f}%")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pr = pd.read_csv(PRED_CSV, parse_dates=["ds"])
    st = (
        pr[pr["model"] == "Stacking A"]
        .groupby(["pos", "ds", "blok"], as_index=False)
        .agg(y_true=("y_true", "first"), stack_a=("y_pred", "mean"))
        .sort_values("pos")
        .reset_index(drop=True)
    )
    assert len(st) == 427

    # Versi 1: Seluruh 427 data uji
    plot_versi(
        st,
        x_vals=np.arange(len(st)),
        title="Prediksi vs Aktual xH₂O dengan Interval Kepercayaan 90% (Seluruh Data Uji)",
        subtitle="n = 427 titik evaluasi kronologis (9 April – 29 Juni 2025)",
        xlabel="Indeks Sampel Uji (Kronologis, Selang 2 Jam di Dalam Blok)",
        out_path=OUT_ALL,
        is_full=True,
    )

    # Versi 2: Potongan 40 data berurutan terbaik (blok471, indeks 214..253, 11-14 Mei 2025)
    sub_best = st.iloc[214:254].copy().reset_index(drop=True)
    corr = float(np.corrcoef(sub_best["y_true"], sub_best["stack_a"])[0, 1])
    plot_versi(
        sub_best,
        x_vals=np.arange(214, 254),
        title="Prediksi vs Aktual xH₂O dengan Interval Kepercayaan 90% (Segmen Terbaik 40 Data Berurutan)",
        subtitle=f"Blok471: 11–14 Mei 2025 (n = 40 berurutan · r = {corr:.3f})",
        xlabel="Indeks Sampel Uji & Waktu Pengamatan (Selang 2 Jam)",
        out_path=OUT_BEST,
        is_full=False,
    )


if __name__ == "__main__":
    main()

"""Figur ringkasan ablation M1 dari CSV di outputs/m1_ablation/ (tanpa menjalankan ulang eksperimen).

Jalankan dari akar repo: `python -m src.m1_figures`. Hasil: outputs/figures/07-10_*.png.

Warna: biru = hasil utama/lebih baik dari pembanding, abu-abu = tidak berbeda nyata atau acuan, oranye = konfigurasi
final. Setiap batang diberi label nilai langsung. Pita abu-abu = rentang noise R antar seed (0,91 poin EM).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "outputs" / "m1_ablation"
FIG = ROOT / "outputs" / "figures"
BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def _em_mean(per_fold):
    return per_fold.groupby("konfigurasi").EM.mean()


def _hbar(ax, labels, values, colors, xlim, fmt="{:+.2f}", x0=0.0):
    """Batang horizontal dari x0; label nilai di ujung batang (jarak = 1,5% lebar sumbu)."""
    y = np.arange(len(labels))[::-1]
    ax.set_xlim(*xlim)
    pad = 0.015 * (xlim[1] - xlim[0])
    ax.barh(y, np.array(values) - x0, left=x0, color=colors, height=0.62)
    ax.set_yticks(y, labels)
    for yi, v in zip(y, values):
        off = pad if v >= x0 else -pad
        ax.text(v + off, yi, fmt.format(v), va="center", ha="left" if v >= x0 else "right", fontsize=8.5)


def fig_ablation_groups(R):
    pf = pd.read_csv(CSV / "cv_per_fold.csv")
    em = _em_mean(pf)
    base = em["baseline (seed 0)"]
    names = ["G1 tipe jawaban", "G2 skor retrieval", "G3 posisi", "G4 overlap leksikal", "G5 panjang dan bentuk",
             "G6 tepi kandidat"]
    drop = [em[f"tanpa {n}"] - base for n in names]
    only = [em[f"hanya {n}"] for n in names]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.55})
    ax = axs[0]
    ax.axvspan(-R, R, color="#ececec", zorder=0)
    _hbar(ax, names, drop, [GRAY if abs(d) <= R else BLUE for d in drop], (-11, 1.5))
    ax.set_title("Hapus satu kelompok: selisih EM terhadap baseline (22 fitur)", fontsize=9.5, loc="left")
    ax.set_xlabel("selisih EM answerable (poin); pita abu-abu = noise ±0,91")
    ax = axs[1]
    _hbar(ax, names, only, [BLUE] * 6, (0, 24), fmt="{:.1f}")
    ax.axvline(base, color=INK, lw=1, ls="--")
    ax.text(base + 0.2, 4.6, f"baseline {base:.1f}", fontsize=8.5, va="center")
    ax.set_title("Hanya satu kelompok: EM answerable", fontsize=9.5, loc="left")
    ax.set_xlabel("EM answerable CV 5-fold (%)")
    ax.set_yticklabels([])
    fig.suptitle("M1: kontribusi kelompok fitur (E1, E2), CV 5-fold di train", x=0.01, ha="left", fontsize=10.5)
    fig.savefig(FIG / "07_m1_ablation_kelompok.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_new_features(R):
    em5 = _em_mean(pd.read_csv(CSV / "new_features_per_fold.csv"))
    em6 = _em_mean(pd.read_csv(CSV / "new_features2_per_fold.csv"))
    b5, b6 = em5["baseline (seed 0)"], em6["baseline + N5 (pembanding)"]
    a = [("N2 kutip dan kurung", "baseline + N2 kutip dan kurung"), ("N3 panjang relatif", "baseline + N3 panjang relatif"),
         ("N5 kapitalisasi", "baseline + N5 kapitalisasi"), ("  cap_frac saja", "baseline + cap_frac"),
         ("  all_cap saja", "baseline + all_cap")]
    b = [("N1 BM25 kalimat", "+ N1 BM25 kalimat"), ("N6 konteks tepi", "+ N6 konteks tepi"),
         ("  prev_cap_in saja", "+ prev_cap_in"), ("  next_cap saja", "+ next_cap")]
    da = [em5[k] - b5 for _, k in a]
    db = [em6[k] - b6 for _, k in b]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"wspace": 0.6})
    for ax, items, d, title in [(axs[0], a, da, "Putaran 1: ditambahkan ke baseline 22 fitur (EM 18,9)"),
                                (axs[1], b, db, "Putaran 2: ditambahkan ke baseline + N5 (EM 23,0)")]:
        ax.axvspan(-R, R, color="#ececec", zorder=0)
        _hbar(ax, [n for n, _ in items], d, [BLUE if x > R else GRAY for x in d], (-2.5, 5.5))
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("selisih EM answerable (poin); pita abu-abu = noise ±0,91")
    fig.suptitle("M1: fitur baru, seed sampling 0 (biru = melewati noise; konsistensi tiga seed ada di laporan)", x=0.01,
                 ha="left", fontsize=10.5)
    fig.savefig(FIG / "08_m1_fitur_baru.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_no_answer():
    auc = pd.read_csv(CSV / "noans_auc.csv")
    auc = auc[~auc.fitur.str.contains("baseline 22")].copy()
    auc["fitur"] = auc.fitur.str.replace(" (final 26 fitur)", " (ranker)", regex=False)
    auc = auc.sort_values("AUC_arah")
    res = pd.read_csv(CSV / "noans_results.csv")
    res = res[res.ranker == "final 26 fitur"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"wspace": 0.95, "width_ratios": [1.1, 1]})
    ax = axs[0]
    cols = [GRAY if "(ranker)" in f else BLUE for f in auc.fitur]
    _hbar(ax, auc.fitur, auc.AUC_arah, cols, (0.5, 0.7), fmt="{:.3f}", x0=0.5)
    ax.set_title("AUC answerable vs unanswerable per fitur (train)", fontsize=9.5, loc="left")
    ax.set_xlabel("AUC arah (0,5 = acak); abu-abu = skor dari ranker")
    ax = axs[1]
    lab = ["selalu kosong", "threshold saja", "classifier A: s1", "classifier B: + sebaran skor",
           "classifier C: + retrieval", "classifier D: + soal vs passage"]
    val = res.score_rata2.to_list()
    _hbar(ax, lab, val, [GRAY, GRAY, GRAY, GRAY, BLUE, ORANGE], (43, 48), fmt="{:.2f}", x0=43)
    ax.set_title("Keputusan no-answer: score CV di train", fontsize=9.5, loc="left")
    ax.set_xlabel("score = (EM + F1) / 2, rata-rata 3 seed (%)")
    fig.suptitle("M1: skor ranker tidak memisahkan unanswerable; fitur retrieval dan soal vs passage memisahkan", x=0.01,
                 ha="left", fontsize=10.5)
    fig.savefig(FIG / "09_m1_no_answer.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_validation():
    v = pd.read_csv(CSV / "validation_final.csv").set_index("konfigurasi")
    lab = ["jawaban kosong (semua soal)", "02g: baseline + threshold (tau ditala di validation)",
           "baseline 22 + threshold (tau dari train)", "final 26 + threshold (tau dari train)",
           "baseline 22 + classifier D", "final 26 + classifier D (final)"]
    sc = [36.00, 37.19, v.loc["baseline 22 + threshold saja", "score"], v.loc["final 26 + threshold saja", "score"],
          v.loc["baseline 22 + classifier D", "score"], v.loc["final 26 + classifier D", "score"]]
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    _hbar(ax, lab, sc, [GRAY, GRAY, GRAY, GRAY, BLUE, ORANGE], (34, 41.5), fmt="{:.2f}", x0=34)
    ax.set_xlabel("score validation = (EM + F1) / 2 (%), 2.003 soal")
    ax.set_title("M1: evaluasi di validation (sekali per konfigurasi, model dilatih di train)", fontsize=10, loc="left")
    fig.savefig(FIG / "10_m1_validasi.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    R = float(pd.read_csv(CSV / "noise_seeds.csv").R.iloc[0])
    fig_ablation_groups(R)
    fig_new_features(R)
    fig_no_answer()
    fig_validation()
    print("figur tersimpan di", FIG)


if __name__ == "__main__":
    main()

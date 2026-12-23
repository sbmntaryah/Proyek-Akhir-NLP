"""Paired bootstrap untuk selisih dua konfigurasi pada soal yang sama (dipakai Fase 1-6).

Tiap konfigurasi diwakili vektor nilai per soal (mis. score per soal = (EM + F1) / 2 dalam %, atau EM per soal answerable).
Soal diresample dengan pengembalian (`n` kali, indeks sama untuk kedua konfigurasi), lalu dihitung rata-rata selisih.
Interval = persentil 2,5 dan 97,5. Catatan: soal dari passage yang sama berkorelasi, sehingga interval ini cenderung
sedikit terlalu sempit.

Aturan baca (ditetapkan di reports/experiments.md): selisih <= noise antar run, atau interval memuat 0 -> "tidak terbukti".
"""
import numpy as np


def paired_bootstrap(a, b, n=1000, seed=0):
    """a, b: array sejajar (nilai per soal). Return dict diff (rata-rata a - b), lo, hi (interval 95%), p_pos."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p_pos": float((means > 0).mean())}


def verdict(res, noise, higher_is_better=True):
    """Kata putusan dari hasil `paired_bootstrap` dan noise antar run (poin Score atau EM)."""
    d, lo, hi = res["diff"], res["lo"], res["hi"]
    if lo <= 0 <= hi or abs(d) <= noise:
        return "tidak terbukti berbeda"
    better = d > 0 if higher_is_better else d < 0
    return "terbukti lebih baik" if better else "terbukti lebih buruk"


def fmt(res):
    return f"{res['diff']:+.2f} [{res['lo']:+.2f}; {res['hi']:+.2f}]"


def interaction_bootstrap(d, flag, n=1000, seed=0):
    """Selisih rata-rata `d` pada soal bertanda (`flag`) dikurangi pada soal tidak bertanda, dengan interval bootstrap.

    Dipakai untuk menguji "apakah keunggulan model A atas B lebih besar pada kelompok bertanda" (d = nilai A − nilai B
    per soal). Soal diresample bersama-sama; resample yang tidak memuat kedua kelompok dilewati."""
    d, flag = np.asarray(d, dtype=float), np.asarray(flag, dtype=bool)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        f = flag[i]
        if f.any() and (~f).any():
            vals.append(d[i][f].mean() - d[i][~f].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"diff": float(d[flag].mean() - d[~flag].mean()), "lo": float(lo), "hi": float(hi),
            "n_flag": int(flag.sum())}


def auc_diff_bootstrap(p_a, p_b, positive, n=1000, seed=0):
    """Selisih AUC (a - b) dengan interval bootstrap; soal diresample bersama. `positive` = array bool kelas positif."""
    from sklearn.metrics import roc_auc_score
    p_a, p_b, y = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float), np.asarray(positive, dtype=bool)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or (~y[i]).all():
            continue
        vals.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"diff": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), "lo": float(lo), "hi": float(hi)}

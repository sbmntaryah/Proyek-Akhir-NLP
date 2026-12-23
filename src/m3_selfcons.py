"""M3 Fase 39: self-consistency untuk Qwen3-14B thinking (beberapa sampel per soal, digabung dengan voting).

Sampel seed 0 = keluaran Fase 37 (notebook 150); seed 1-4 dari notebook 160. Aturan `aggregate` (ditetapkan sebelum hasil):

1. suara sah = sampel berjenis selain "terpotong"/"dibuang"; tanpa suara sah -> None (pakai jawaban file dasar);
2. kosong bila suara kosong > separuh suara sah; bila seri, ikut sampel sah dengan seed terkecil;
3. selain itu pilih satu jawaban tidak kosong dengan rata-rata token F1 tertinggi terhadap jawaban lain (minimum Bayes
   risk, sama dengan pemilih voting V). Seri -> kandidat paling awal di daftar.

`extra` = jawaban model lain (voting 4 LLM) yang ikut di langkah 3 saja, tidak ikut memutuskan kosong.
Hasil selalu salah satu kandidat, jadi tetap potongan persis context.
"""
from src.evaluate import f1, normalize

INVALID = ("terpotong", "dibuang")


def mbr(cands):
    """Kandidat dengan rata-rata token F1 tertinggi terhadap kandidat lain (seri -> paling awal)."""
    if len(cands) == 1:
        return cands[0]
    score = [sum(f1(a, b) for j, b in enumerate(cands) if j != i) for i, a in enumerate(cands)]
    return cands[max(range(len(cands)), key=lambda i: (round(score[i], 9), -i))]


def aggregate(samples, extra=()):
    """samples: list (jawaban, jenis) urut seed. Return jawaban, '' (kosong), atau None (tidak ada suara sah)."""
    valid = [a for a, kind in samples if kind not in INVALID]
    if not valid:
        return None
    n_empty = sum(not normalize(a) for a in valid)
    if 2 * n_empty > len(valid) or (2 * n_empty == len(valid) and not normalize(valid[0])):
        return ""
    return mbr([a for a in valid if normalize(a)] + [a for a in extra if normalize(a)])

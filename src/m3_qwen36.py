"""M3 Fase 48: Qwen3.6-27B thinking sebagai suara tambahan di atas file OA3, hanya pada soal yang belum bulat.

Aturan `choose` (ditetapkan sebelum hasil): tiap pendapat diberi bobot, kandidat dinilai dengan rata-rata 0,5*EM + 0,5*F1 terhadap
semua pendapat (kosong vs kosong = 1, kosong vs terisi = 0). Pendapat: 14B thinking (gabungan sampel), voting 4 LLM, 32B thinking,
masing-masing bobot 1, dan Qwen3.6 bobot 2. Jawaban dasar hanya diganti bila ada kandidat yang nilainya lebih tinggi (seri -> dasar).
"""
from src.evaluate import f1, normalize
from src.m3_selfcons import INVALID

W_NEW = 2


def sim(a, b):
    a_, b_ = normalize(a), normalize(b)
    if not a_ or not b_:
        return float(a_ == b_)
    return 0.5 * (a_ == b_) + 0.5 * f1(a, b)


def undecided(samples, big):
    """True bila sampel 14B thinking dan 32B thinking yang sah tidak semuanya sama."""
    return len({normalize(a) for a, k in list(samples) + list(big) if k not in INVALID}) > 1


def choose(base, others, new):
    """base: jawaban sekarang; others: pendapat lama (str); new: (jawaban, jenis) Qwen3.6 atau None."""
    if new is None or new[1] in INVALID:
        return base
    ops = [(a, 1) for a in others if a is not None] + [(new[0], W_NEW)]
    val = lambda c: round(sum(w * sim(c, a) for a, w in ops), 9)
    best = max([a for a, _ in ops], key=val)
    return best if val(best) > val(base) else base

"""M3 Fase 40: Qwen3-32B thinking sebagai pendapat ketiga, hanya pada soal yang jawabannya masih berbeda-beda.

`disputed`: soal dianggap sepakat bila 5 sampel 14B thinking dan 4 LLM (semua yang sah) memberi jawaban ternormalisasi sama.
`decide` (ditetapkan sebelum hasil):
- jawab/kosong = mayoritas dari tiga pendapat: 14B thinking (hasil `aggregate`), voting 4 LLM (kosong bila >= 3 dari 4 kosong,
  seri 2-2 ikut 14B thinking), dan 32B thinking;
- bila dijawab, span = `mbr` atas semua jawaban tidak kosong: sampel 14B, 4 LLM, lalu 32B.
32B "terpotong"/"dibuang"/belum dijalankan -> hasil Fase 39 dipakai apa adanya.
"""
from src.evaluate import normalize
from src.m3_selfcons import INVALID, aggregate, mbr


def disputed(samples, llm):
    return len({normalize(a) for a, k in samples if k not in INVALID} | {normalize(a) for a in llm}) > 1


def decide(samples, llm, big):
    """samples: [(jawaban, jenis)] 14B; llm: 4 jawaban; big: (jawaban, jenis) 32B atau None. None = pakai file dasar."""
    old = aggregate(samples, llm)
    if big is None or big[1] in INVALID or old is None:
        return old
    n = sum(not normalize(a) for a in llm)
    e14 = not normalize(old)
    e4 = e14 if n == 2 else n > 2
    if e14 + e4 + (not normalize(big[0])) >= 2:
        return ""
    return mbr([a for a, k in samples if k not in INVALID and normalize(a)] + [a for a in llm if normalize(a)]
               + ([big[0]] if normalize(big[0]) else []))

"""M1: pelabelan kandidat span terhadap gold answer.

Kandidat dianggap benar jika teksnya sama dengan salah satu gold answer setelah
dinormalisasi dengan aturan yang sama seperti evaluasi EM (src.evaluate.normalize).
Jadi label ini selaras dengan skor EM, dan jawaban yang muncul berulang di passage
dihitung benar di posisi mana pun.
"""
from src.evaluate import normalize


def gold_norm_set(x):
    """Himpunan teks gold ternormalisasi untuk satu instance (kosong jika unanswerable)."""
    return {normalize(a["text"]) for a in x["answers"]}


def is_gold(cand, gold_norm):
    """True jika teks kandidat (dict dari candidate_spans) cocok EM dengan gold."""
    return normalize(cand["text"]) in gold_norm

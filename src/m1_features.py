"""M1 tahap 3: fitur untuk tiap kandidat span.

Input: pertanyaan, passage, kalimat hasil retrieval (hits), dan kandidat dari
candidate_spans. Output: satu dict fitur per kandidat (urutan sama dengan cands).

Kelompok fitur:
- tipe jawaban: kata tanya, tipe kandidat (heuristik), dan gabungan keduanya
- kalimat: peringkat, skor, rasio skor terhadap kalimat teratas, posisi kalimat
- overlap dengan pertanyaan: di kalimat, di dalam kandidat, di jendela sekitar kandidat,
  jarak ke kata pertanyaan terdekat
- bentuk/posisi kandidat: panjang, posisi relatif, batas kalimat, tanda baca di tepi,
  kata fungsi di ujung
"""
import re

from src.data_utils import QUESTION_WORDS, question_word, tokens
from src.m1_spans import word_tokens

MONTHS = "januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember"
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")

# kata dari daftar kata tanya (token tunggal), dibuang saat menghitung overlap
QW_TOKENS = {t for w in QUESTION_WORDS for t in w.split()}
# kata fungsi umum (daftar heuristik buatan sendiri, bukan stopword resmi)
FUNC_WORDS = {"yang", "di", "ke", "dari", "dan", "atau", "dengan", "untuk", "pada", "adalah",
              "ini", "itu", "oleh", "sebagai", "dalam", "karena", "sehingga", "bahwa"}
WINDOW = 5        # jumlah token di kiri/kanan kandidat untuk fitur jendela
DIST_CAP = 30     # jarak maksimum (token) untuk fitur jarak


def answer_type(text):
    """Tipe jawaban berbasis aturan sederhana (sama dengan heuristik di notebook EDA)."""
    if _YEAR.search(text) or re.search(MONTHS, text.lower()):
        return "tanggal/tahun"
    if re.fullmatch(r"[\d.,\s]+", text):
        return "angka"
    if re.search(r"\d", text):
        return "angka+satuan"
    if text[:1].isupper():
        return "nama/entitas"
    return "frasa lain"


def _sentence_info(context, hit, q_words):
    """Token kalimat, himpunan kata tiap token, dan indeks token yang cocok dengan pertanyaan."""
    toks = word_tokens(context, hit["start"], hit["end"])
    words = [set(tokens(context[s:e])) for s, e in toks]
    match = [i for i, w in enumerate(words) if w & q_words]
    return toks, words, match


def candidate_features(question, context, hits, cands):
    """Dict fitur untuk tiap kandidat di `cands` (keluaran candidate_spans untuk `hits`)."""
    qword = question_word(question)
    q_words = set(tokens(question)) - QW_TOKENS
    n_q = max(1, len(q_words))
    top_score = hits[0]["score"] if hits else 0.0
    info = {h["idx"]: _sentence_info(context, h, q_words) for h in hits}
    sent_overlap = {idx: len(q_words & set().union(*words)) / n_q
                    for idx, (_, words, _) in info.items()}
    n_ctx = max(1, len(context))

    feats = []
    for c in cands:
        toks, words, match = info[c["sent_idx"]]
        i, j = c["tok_start"], c["tok_end"]
        ctoks = tokens(c["text"])
        ctype = answer_type(c["text"])

        window = set().union(*words[max(0, i - WINDOW):i], *words[j + 1:j + 1 + WINDOW])
        dists = [i - m if m < i else m - j for m in match if m < i or m > j]
        prev_ch = context[c["start"] - 1] if c["start"] > 0 else ""
        next_ch = context[c["end"]] if c["end"] < len(context) else ""

        feats.append({
            # tipe jawaban (kategorikal)
            "qword": qword,
            "cand_type": ctype,
            "qword_type": f"{qword}|{ctype}",
            # kalimat
            "sent_rank": c["sent_rank"],
            "sent_score": c["sent_score"],
            "sent_score_ratio": c["sent_score"] / top_score if top_score > 0 else 0.0,
            "sent_idx": c["sent_idx"],
            "q_overlap_sent": sent_overlap[c["sent_idx"]],
            # overlap dengan pertanyaan
            "cand_q_overlap": sum(t in q_words for t in ctoks) / max(1, len(ctoks)),
            "window_q_overlap": len(q_words & window) / n_q,
            "dist_q": min(min(dists, default=DIST_CAP), DIST_CAP),
            # bentuk dan posisi kandidat
            "n_words": c["n_words"],
            "rel_start": c["start"] / n_ctx,
            "has_digit": int(bool(re.search(r"\d", c["text"]))),
            "has_year": int(bool(_YEAR.search(c["text"]))),
            "first_cap": int(c["text"][:1].isupper()),
            "at_sent_start": int(i == 0),
            "at_sent_end": int(j == len(toks) - 1),
            "prev_punct": int(prev_ch in "(,;:"),
            "next_punct": int(next_ch in ".,;:)"),
            "first_func": int(bool(ctoks) and ctoks[0] in FUNC_WORDS),
            "last_func": int(bool(ctoks) and ctoks[-1] in FUNC_WORDS),
        })
    return feats

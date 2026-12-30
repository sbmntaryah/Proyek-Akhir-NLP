"""M1 tahap 2: kandidat span dari kalimat hasil retrieval.

Semua rentang kata berurutan (panjang 1..max_words) di dalam tiap kalimat top-k
dijadikan kandidat jawaban. Offset (start, end) dihitung di context asli, jadi bisa
dibandingkan dengan answer_start. Kandidat tidak melewati batas kalimat.
"""
import re

_CITATION = re.compile(r"\[\d+\]")
_TOKEN = re.compile(r"\S+")
# tanda baca di tepi token yang tidak ikut dalam span
_EDGE = ".,;:!?()\"'“”‘’"


def clean_text(text):
    """Hapus penanda sitasi [n] dan rapikan spasi (untuk teks jawaban)."""
    return " ".join(_CITATION.sub(" ", text).split())


def word_tokens(context, start, end):
    """Token (dipisah spasi) di context[start:end] sebagai list (s, e) offset di context.

    Sitasi [n] dimasking supaya bukan token; tanda baca di tepi token dibuang dari offset.
    """
    masked = _CITATION.sub(lambda m: " " * len(m.group()), context[start:end])
    toks = []
    for m in _TOKEN.finditer(masked):
        raw = m.group()
        core = raw.strip(_EDGE)
        if not core:
            continue
        lead = len(raw) - len(raw.lstrip(_EDGE))
        s = start + m.start() + lead
        toks.append((s, s + len(core)))
    return toks


def candidate_spans(context, hits, max_words=30):
    """Kandidat span dari kalimat `hits` (keluaran SentenceRetriever.rank, urut peringkat).

    Return list dict {start, end, text, n_words, tok_start, tok_end,
    sent_idx, sent_rank, sent_score}; sent_rank mulai dari 1.
    """
    cands = []
    for rank, h in enumerate(hits, 1):
        toks = word_tokens(context, h["start"], h["end"])
        for i in range(len(toks)):
            for j in range(i, min(i + max_words, len(toks))):
                s, e = toks[i][0], toks[j][1]
                cands.append({
                    "start": s, "end": e, "text": clean_text(context[s:e]),
                    "n_words": j - i + 1, "tok_start": i, "tok_end": j,
                    "sent_idx": h["idx"], "sent_rank": rank, "sent_score": h["score"],
                })
    return cands

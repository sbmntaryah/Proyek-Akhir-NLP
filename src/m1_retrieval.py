"""M1 tahap 1: sentence retrieval (TF-IDF cosine).

passage -> pecah kalimat -> skor tiap kalimat vs pertanyaan -> urut skor.
Offset kalimat dihitung di context asli (biar bisa dicocokkan dengan
answer_start); normalisasi hanya untuk menghitung skor.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_CITATION = re.compile(r"\[\d+\]")
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def normalize_text(text):
    """Huruf kecil, hapus penanda sitasi [n], rapikan spasi."""
    text = _CITATION.sub(" ", text.lower())
    return " ".join(text.split())


def sentence_spans(context):
    """Segmentasi kalimat; return list (start, end) offset karakter di `context`.

    Batas kalimat = spasi setelah . ! ? (aturan sama dengan data_utils.sentences).
    """
    spans = []
    pos = len(context) - len(context.lstrip())
    for m in _SENT_BOUNDARY.finditer(context):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    end = len(context.rstrip())
    if end > pos:
        spans.append((pos, end))
    return spans


class SentenceRetriever:
    """Ranking kalimat dengan TF-IDF cosine. IDF di-fit dari kalimat korpus (train)."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=False,                    # sudah dinormalisasi sendiri
            token_pattern=r"(?u)\b\w+\b",       # termasuk token 1 karakter (angka)
            sublinear_tf=True,
        )

    def fit(self, contexts):
        """Pelajari vocabulary dan IDF dari kalimat semua passage unik di `contexts`."""
        corpus = []
        for c in dict.fromkeys(contexts):       # unik, urutan tetap
            corpus.extend(normalize_text(c[s:e]) for s, e in sentence_spans(c))
        self.vectorizer.fit(corpus)
        return self

    def rank(self, question, context, k=None):
        """Kalimat passage urut skor menurun: list dict {idx, score, start, end, text}.
        Skor seri -> kalimat lebih awal. k=None -> semua kalimat."""
        spans = sentence_spans(context)
        if not spans:
            return []
        texts = [context[s:e] for s, e in spans]
        sent_vecs = self.vectorizer.transform([normalize_text(t) for t in texts])
        q_vec = self.vectorizer.transform([normalize_text(question)])
        # vektor sudah L2-normalized -> dot product = cosine
        scores = (sent_vecs @ q_vec.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")[:k]
        return [{"idx": int(i), "score": float(scores[i]),
                 "start": spans[i][0], "end": spans[i][1], "text": texts[i]}
                for i in order]

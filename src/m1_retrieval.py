"""M1 tahap 1: sentence retrieval (TF-IDF cosine).

passage -> pecah kalimat -> skor tiap kalimat vs pertanyaan -> urut skor.
Offset kalimat dihitung di context asli (biar bisa dicocokkan dengan
answer_start); normalisasi hanya untuk menghitung skor.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_utils import QUESTION_WORDS

_CITATION = re.compile(r"\[\d+\]")
# batas kalimat: spasi setelah . ! ? (boleh ada penanda sitasi [n] di antaranya,
# misalnya "...anak.[4] Kucing ..."); grup 1 = sitasi yang tetap ikut kalimat sebelumnya
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])((?:\[\d+\])*)\s+")
# urut dari yang terpanjang supaya "di mana" dicocokkan sebelum "mana"
_QWORD = re.compile(
    r"\b(?:" + "|".join(sorted(map(re.escape, QUESTION_WORDS), key=len, reverse=True)) + r")\b"
)


def normalize_text(text):
    """Huruf kecil, hapus penanda sitasi [n], rapikan spasi."""
    text = _CITATION.sub(" ", text.lower())
    return " ".join(text.split())


def sentence_spans(context):
    """Segmentasi kalimat; return list (start, end) offset karakter di `context`.

    Batas kalimat = spasi setelah . ! ? atau setelah penanda sitasi [n] yang menempel
    di tanda baca itu. (data_utils.sentences, dipakai di EDA, belum mengenali sitasi.)
    """
    spans = []
    pos = len(context) - len(context.lstrip())
    for m in _SENT_BOUNDARY.finditer(context):
        end = m.end(1)                      # sitasi ikut kalimat sebelumnya
        if end > pos:
            spans.append((pos, end))
        pos = m.end()
    end = len(context.rstrip())
    if end > pos:
        spans.append((pos, end))
    return spans


def strip_question_words(text):
    """Buang kata tanya (daftar QUESTION_WORDS) dari teks yang sudah dinormalisasi."""
    return " ".join(_QWORD.sub(" ", text).split())


def sentence_of(spans, pos):
    """Indeks kalimat yang memuat posisi karakter `pos`, atau None."""
    for i, (s, e) in enumerate(spans):
        if s <= pos < e:
            return i
    return None


class SentenceRetriever:
    """Ranking kalimat dengan TF-IDF cosine. IDF di-fit dari kalimat korpus (train).

    ngram_range: n-gram kata untuk TF-IDF, default unigram.
    drop_question_words: buang kata tanya dari pertanyaan sebelum dihitung skornya.
    """

    def __init__(self, ngram_range=(1, 1), drop_question_words=False):
        self.drop_question_words = drop_question_words
        self.vectorizer = TfidfVectorizer(
            lowercase=False,                    # sudah dinormalisasi sendiri
            token_pattern=r"(?u)\b\w+\b",       # termasuk token 1 karakter (angka)
            sublinear_tf=True,
            ngram_range=ngram_range,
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
        q_text = normalize_text(question)
        if self.drop_question_words:
            q_text = strip_question_words(q_text)
        q_vec = self.vectorizer.transform([q_text])
        # vektor sudah L2-normalized -> dot product = cosine
        scores = (sent_vecs @ q_vec.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")[:k]
        return [{"idx": int(i), "score": float(scores[i]),
                 "start": spans[i][0], "end": spans[i][1], "text": texts[i]}
                for i in order]


def gold_rank(retriever, x):
    """Peringkat (mulai 1) kalimat gold terbaik untuk soal answerable `x`.

    Return (jumlah_kalimat, peringkat); peringkat None jika kalimat gold tidak ketemu.
    Kalimat gold = kalimat yang memuat answer_start (salah satu gold answer cukup).
    """
    spans = sentence_spans(x["context"])
    gold = {i for a in x["answers"] if (i := sentence_of(spans, a["answer_start"])) is not None}
    order = [h["idx"] for h in retriever.rank(x["question"], x["context"])]
    ranks = [order.index(i) + 1 for i in gold]
    return len(spans), (min(ranks) if ranks else None)

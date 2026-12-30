"""M1 Fase 1 langkah 3: fitur no-answer baru (level soal), tanpa mengubah `m1_noans` / `m1_newfeat`.

Semua model teks (kosakata, IDF) dilatih dari passage TRAIN saja. Fitur dihitung per soal dari soal dan passage-nya.

Fitur baru (dasar: temuan langkah 2, ketidakcocokan terbanyak adalah ejaan/imbuhan, bukan bahasa):
- cng_max   : cosine TF-IDF n-gram karakter (3-5, dalam batas kata) antara soal (tanpa kata tanya) dan kalimat terbaik
- cng_gap   : selisih cng kalimat 1 dan 2
- cng_pass  : cosine n-gram karakter soal vs seluruh passage
- w_pass    : cosine TF-IDF kata soal vs seluruh passage
- q_oov     : porsi kata isi soal yang tidak ada di kosakata passage train
- q_soft_miss : porsi kata isi soal (>= 4 huruf) yang tidak punya kata di passage dengan awalan 4 huruf sama (imbuhan longgar);
                kata < 4 huruf dicocokkan persis

Yang sudah ada di 14 fitur classifier D dan karena itu bukan fitur baru: similarity maksimum (`sent_tfidf`), selisih top-1 dan
top-2 (`sent_gap`), porsi kata soal di passage (`1 - q_miss_frac`). Penanda beda bahasa tidak dibuat: hanya 28 soal di train
(langkah 2).
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.m1_features import QW_TOKENS
from src.m1_retrieval import normalize_text, sentence_spans, strip_question_words

_WORD = re.compile(r"(?u)\b\w+\b")
NEW_QF = ["cng_max", "cng_gap", "cng_pass", "w_pass", "q_oov", "q_soft_miss"]


class NaFeatureModel:
    """Vectorizer kata dan karakter yang dilatih dari passage train."""

    def fit(self, train_records):
        ctxs = list(dict.fromkeys(x["context"] for x in train_records))
        norm = [normalize_text(c) for c in ctxs]
        self.word = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b", sublinear_tf=True).fit(norm)
        sents = [normalize_text(c[a:b]) for c in ctxs for a, b in sentence_spans(c)]
        self.char = TfidfVectorizer(lowercase=False, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                    min_df=1).fit(sents)
        self.vocab = set(self.word.vocabulary_)
        return self

    def transform(self, records):
        """DataFrame NEW_QF, satu baris per record."""
        ctxs = list(dict.fromkeys(x["context"] for x in records))
        cidx = {c: i for i, c in enumerate(ctxs)}
        sent_text, sent_off = [], [0]
        for c in ctxs:
            sent_text += [normalize_text(c[a:b]) for a, b in sentence_spans(c)]
            sent_off.append(len(sent_text))
        S_char = self.char.transform(sent_text)
        P_char = self.char.transform([normalize_text(c) for c in ctxs])
        P_word = self.word.transform([normalize_text(c) for c in ctxs])
        qn = [strip_question_words(normalize_text(x["question"])) for x in records]
        Q_char = self.char.transform(qn)
        Q_word = self.word.transform(qn)
        p_tokens = {i: set(_WORD.findall(normalize_text(c))) for i, c in enumerate(ctxs)}
        p_prefix = {i: {t[:4] for t in ts if len(t) >= 4} for i, ts in p_tokens.items()}
        out = []
        for i, x in enumerate(records):
            ci = cidx[x["context"]]
            a, b = sent_off[ci], sent_off[ci + 1]
            sims = np.sort((Q_char[i] @ S_char[a:b].T).toarray().ravel())[::-1] if b > a else np.zeros(1)
            q_tok = {t for t in _WORD.findall(qn[i]) if t not in QW_TOKENS}
            n = max(len(q_tok), 1)
            soft = sum((t[:4] not in p_prefix[ci]) if len(t) >= 4 else (t not in p_tokens[ci]) for t in q_tok)
            out.append({
                "cng_max": float(sims[0]),
                "cng_gap": float(sims[0] - sims[1]) if len(sims) > 1 else 0.0,
                "cng_pass": float((Q_char[i] @ P_char[ci].T).toarray()[0, 0]),
                "w_pass": float((Q_word[i] @ P_word[ci].T).toarray()[0, 0]),
                "q_oov": sum(t not in self.vocab for t in q_tok) / n,
                "q_soft_miss": soft / n,
            })
        return pd.DataFrame(out, columns=NEW_QF)

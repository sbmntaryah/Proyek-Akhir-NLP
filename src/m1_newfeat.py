"""M1 fitur baru untuk ablation (Langkah 3): dihitung dari tabel kandidat lengkap (src/m1_cv.py).

Fitur baru tidak mengubah 22 fitur baseline dan tidak mengubah `m1_features.py`; dihitung terpisah dari
offset (start, end) tiap kandidat dan teks passage, jadi tabel kandidat tidak perlu dibangun ulang.

Kelompok (tiap kelompok diuji sebagai satu paket di atas baseline):
- N2 kutip dan kurung : in_quote, in_paren, enclosed
    in_quote  = 1 jika awal kandidat berada di dalam tanda kutip (jumlah tanda kutip sebelumnya ganjil,
                atau pasangan kutip lengkung terbuka belum tertutup)
    in_paren  = 1 jika awal kandidat berada di dalam tanda kurung ( ... ) yang belum tertutup
    enclosed  = 1 jika karakter tepat sebelum kandidat adalah pembuka (" “ ( ) dan karakter tepat sesudahnya
                penutup (" ” ) ), yaitu kandidat persis isi kutipan atau kurung
- N3 panjang relatif  : sent_len, n_words_rel
    sent_len    = jumlah kata di kalimat asal kandidat (= jumlah kandidat 1 kata di kalimat itu)
    n_words_rel = n_words / sent_len
- N5 kapitalisasi     : cap_frac, all_cap
    cap_frac = bagian kata kandidat yang diawali huruf kapital
    all_cap  = 1 jika semua kata kandidat diawali huruf kapital

Putaran 2 (`extra_feature_table`):
- N6 konteks tepi     : prev_cap_in, next_cap, prev_digit, next_digit, prev_func, next_func
    Sifat kata tepat sebelum (prev_*) dan tepat sesudah (next_*) kandidat, di dalam kalimat yang sama
    (bernilai 0 jika tetangga itu di luar kalimat). prev_cap_in juga 0 jika tetangga adalah kata pertama
    kalimat (kata pertama selalu berkapital sehingga tidak informatif). *_cap = diawali huruf kapital,
    *_digit = memuat angka, *_func = kata fungsi (daftar FUNC_WORDS di m1_features).
- N1 BM25 kalimat     : bm25, bm25_ratio, bm25_rank
    Skor BM25 (k1 = 1,5, b = 0,75; IDF dari retriever, panjang rata-rata = rata-rata kalimat passage itu)
    kalimat asal kandidat terhadap pertanyaan; rasio terhadap skor tertinggi di passage; dan peringkat
    (1 = terbaik) di antara semua kalimat passage. Pemilihan top-3 kalimat tetap oleh TF-IDF.
"""
import re

import numpy as np
import pandas as pd

from src.m1_features import FUNC_WORDS
from src.m1_retrieval import normalize_text, sentence_spans
from src.m1_spans import word_tokens

NEW_GROUPS = {
    "N2 kutip dan kurung": ["in_quote", "in_paren", "enclosed"],
    "N3 panjang relatif": ["sent_len", "n_words_rel"],
    "N5 kapitalisasi": ["cap_frac", "all_cap"],
}
NEW_FEATURES = sum(NEW_GROUPS.values(), [])
EXTRA_GROUPS = {
    "N6 konteks tepi": ["prev_cap_in", "next_cap", "prev_digit", "next_digit", "prev_func", "next_func"],
    "N1 BM25 kalimat": ["bm25", "bm25_ratio", "bm25_rank"],
}
EXTRA_FEATURES = sum(EXTRA_GROUPS.values(), [])
BM25_K1, BM25_B = 1.5, 0.75
_WORD = re.compile(r"(?u)\b\w+\b")

_OPEN, _CLOSE = '"“(', '"”)'


def _char_state(context):
    """Array (len+1): status kutip dan kurung sebelum tiap posisi. Return (in_quote, in_paren)."""
    n = len(context)
    arr = np.frombuffer(context.encode("utf-32-le"), dtype=np.uint32)
    q_straight = np.cumsum(np.r_[0, arr == ord('"')])
    q_open = np.cumsum(np.r_[0, arr == ord("“")]) - np.cumsum(np.r_[0, arr == ord("”")])
    p_open = np.cumsum(np.r_[0, arr == ord("(")]) - np.cumsum(np.r_[0, arr == ord(")")])
    assert len(q_straight) == n + 1
    return ((q_straight % 2 == 1) | (q_open > 0)).astype(np.int8), (p_open > 0).astype(np.int8)


def new_feature_table(table, records):
    """DataFrame float32 (baris sejajar `table`) berisi NEW_FEATURES.

    Juga mengembalikan jumlah kandidat yang jumlah kata dari tokenisasi passage-nya tidak sama dengan
    `n_words` (harus 0 atau sangat kecil; ini cek konsistensi tokenisasi untuk N5).
    """
    q = table["qidx"].to_numpy()
    st = table["start"].to_numpy()
    en = table["end"].to_numpy()
    nw = table["n_words"].to_numpy()
    out = {c: np.zeros(len(table), dtype=np.float32) for c in NEW_FEATURES}

    # N3: panjang kalimat dari jumlah kandidat 1 kata per (soal, kalimat)
    key = q.astype(np.int64) * 100000 + table["sent_idx"].to_numpy()
    sent_len = pd.Series((nw == 1).astype(np.int32)).groupby(key).transform("sum").to_numpy()
    out["sent_len"][:] = sent_len
    out["n_words_rel"][:] = nw / np.maximum(sent_len, 1)

    bounds = np.flatnonzero(np.r_[True, q[1:] != q[:-1], True])
    mismatch = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        ctx = records[int(q[a])]["context"]
        s, e = st[a:b], en[a:b]
        # N2
        in_q, in_p = _char_state(ctx)
        out["in_quote"][a:b] = in_q[s]
        out["in_paren"][a:b] = in_p[s]
        prev = np.array([ctx[i - 1] if i > 0 else "" for i in s], dtype=object)
        nxt = np.array([ctx[i] if i < len(ctx) else "" for i in e], dtype=object)
        out["enclosed"][a:b] = [int(p != "" and p in _OPEN and n != "" and n in _CLOSE)
                                for p, n in zip(prev, nxt)]
        # N5: kapitalisasi per kata passage, dijumlahkan dengan jumlah kumulatif
        toks = word_tokens(ctx, 0, len(ctx))
        ts = np.array([t[0] for t in toks])
        te = np.array([t[1] for t in toks])
        cum = np.r_[0, np.cumsum([ctx[t[0]].isupper() for t in toks])]
        i = np.minimum(np.searchsorted(ts, s), len(toks) - 1)
        j = np.minimum(np.searchsorted(te, e), len(toks) - 1)                # indeks kata terakhir (kata berakhir tepat di e)
        n_tok = j - i + 1
        mismatch += int((n_tok != nw[a:b]).sum())
        caps = cum[j + 1] - cum[i]
        out["cap_frac"][a:b] = caps / np.maximum(n_tok, 1)
        out["all_cap"][a:b] = (caps == n_tok).astype(np.float32)
    return pd.DataFrame(out, columns=NEW_FEATURES), mismatch


def _bm25_sentences(question, context, idf, vocab):
    """Skor BM25 tiap kalimat passage terhadap pertanyaan (array sejajar `sentence_spans`)."""
    spans = sentence_spans(context)
    q_terms = {t for t in _WORD.findall(normalize_text(question)) if t in vocab}
    sents = [_WORD.findall(normalize_text(context[a:b])) for a, b in spans]
    lens = np.array([len(t) for t in sents], dtype=np.float64)
    avg = max(lens.mean(), 1.0) if len(lens) else 1.0
    scores = np.zeros(len(spans))
    for k, toks in enumerate(sents):
        if not toks:
            continue
        tf = {}
        for t in toks:
            if t in q_terms:
                tf[t] = tf.get(t, 0) + 1
        scores[k] = sum(idf[vocab[t]] * f * (BM25_K1 + 1) /
                        (f + BM25_K1 * (1 - BM25_B + BM25_B * lens[k] / avg)) for t, f in tf.items())
    return scores


def extra_feature_table(table, records, retriever):
    """DataFrame float32 berisi EXTRA_FEATURES (N6 dan N1), baris sejajar `table`.

    `retriever` = SentenceRetriever yang sama dengan pembuatan tabel (IDF dari train, tanpa label).
    """
    q = table["qidx"].to_numpy()
    st = table["start"].to_numpy()
    en = table["end"].to_numpy()
    sidx = table["sent_idx"].to_numpy()
    n = len(table)
    idf = retriever.vectorizer.idf_
    vocab = retriever.vectorizer.vocabulary_
    gi = np.zeros(n, dtype=np.int64)
    gj = np.zeros(n, dtype=np.int64)
    flags = {k: np.zeros(n, dtype=np.int8) for k in ("pc", "pd", "pf", "nc", "nd", "nf")}
    bm = np.zeros(n, dtype=np.float32)
    bm_ratio = np.zeros(n, dtype=np.float32)
    bm_rank = np.zeros(n, dtype=np.float32)

    bounds = np.flatnonzero(np.r_[True, q[1:] != q[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        rec = records[int(q[a])]
        ctx = rec["context"]
        toks = word_tokens(ctx, 0, len(ctx))
        ts = np.array([t[0] for t in toks])
        te = np.array([t[1] for t in toks])
        low = [ctx[t[0]:t[1]].lower() for t in toks]
        cap = np.array([ctx[t[0]].isupper() for t in toks], dtype=np.int8)
        dig = np.array([any(ch.isdigit() for ch in w) for w in low], dtype=np.int8)
        fun = np.array([w in FUNC_WORDS for w in low], dtype=np.int8)
        i = np.minimum(np.searchsorted(ts, st[a:b]), len(toks) - 1)
        j = np.minimum(np.searchsorted(te, en[a:b]), len(toks) - 1)
        gi[a:b], gj[a:b] = i, j
        pi, nj = np.maximum(i - 1, 0), np.minimum(j + 1, len(toks) - 1)
        flags["pc"][a:b], flags["pd"][a:b], flags["pf"][a:b] = cap[pi], dig[pi], fun[pi]
        flags["nc"][a:b], flags["nd"][a:b], flags["nf"][a:b] = cap[nj], dig[nj], fun[nj]
        # N1
        sc = _bm25_sentences(rec["question"], ctx, idf, vocab)
        top = sc.max() if len(sc) else 0.0
        rank = (-sc).argsort(kind="stable").argsort() + 1
        sl = sidx[a:b]
        bm[a:b] = sc[sl]
        bm_ratio[a:b] = sc[sl] / top if top > 0 else 0.0
        bm_rank[a:b] = rank[sl]

    key = q.astype(np.int64) * 100000 + sidx
    first = pd.Series(gi).groupby(key).transform("min").to_numpy()
    last = pd.Series(gj).groupby(key).transform("max").to_numpy()
    out = {
        "prev_cap_in": (flags["pc"] * (gi - 1 > first)).astype(np.float32),
        "next_cap": (flags["nc"] * (gj < last)).astype(np.float32),
        "prev_digit": (flags["pd"] * (gi > first)).astype(np.float32),
        "next_digit": (flags["nd"] * (gj < last)).astype(np.float32),
        "prev_func": (flags["pf"] * (gi > first)).astype(np.float32),
        "next_func": (flags["nf"] * (gj < last)).astype(np.float32),
        "bm25": bm, "bm25_ratio": bm_ratio, "bm25_rank": bm_rank,
    }
    return pd.DataFrame(out, columns=EXTRA_FEATURES)

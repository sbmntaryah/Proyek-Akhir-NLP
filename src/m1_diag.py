"""M1 Fase 1: validitas CV (skema fold), kemiripan passage antar fold, dan probe soal vs passage.

Dipakai notebook 02o. Modul baru; kode M1 lama (`m1_cv`, `m1_noans`, ...) tidak diubah.

Skema fold (semuanya 5 fold; `fold_schemes`):
- `per_soal`    : KFold acak per SOAL (seed). Passage yang sama bisa ada di fold latih dan fold uji (sengaja bocor, sebagai
                 pembanding atas).
- `per_passage`: GroupKFold per passage (context identik) = skema yang dipakai di E0-E9 (`m1_cv.fold_assignments`).
- `per_klaster`: GroupKFold per klaster passage. Dua passage dihubungkan jika cosine TF-IDF kata (IDF dari passage train)
                 >= THETA; klaster = komponen terhubung. Pendekatan untuk "artikel yang sama" (data tidak punya id artikel).

Probe soal vs passage (`probe`): bahasa heuristik (kata fungsi Indonesia vs Inggris, bukan detektor bahasa sungguhan),
porsi kata isi soal yang ada di passage, skor retrieval, dan peringkat kalimat gold.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold, KFold

from src.m1_cv import N_FOLDS
from src.m1_features import QW_TOKENS
from src.m1_retrieval import gold_rank, normalize_text, sentence_spans

THETA = 0.3            # ambang cosine antar passage untuk membentuk klaster (ditetapkan sebelum eksperimen)
THETAS_INFO = (0.2, 0.3, 0.5)
LOW_OVERLAP = 0.2      # "hampir tidak punya kata sama": porsi kata isi soal yang ada di passage <= 0,2

_WORD = re.compile(r"(?u)\b\w+\b")

# Kata fungsi (daftar buatan sendiri, heuristik): kata tanya Indonesia ikut ID_STOP karena soal hampir selalu memuatnya.
ID_STOP = set("""yang dan di ke dari untuk pada dengan adalah ini itu oleh sebagai dalam karena sehingga bahwa atau juga
tidak akan telah sudah dapat para antara satu dua lebih serta hingga sejak saat setelah sebelum bagi kepada tentang secara
mereka dia ia kami kita saya anda nya pun lah kah apa siapa kapan mana mengapa bagaimana berapa dimana kenapa apakah
bukan belum""".split())
EN_STOP = set("""the of and to in is was were are for on with as by at from that this which who what when where why how did
does do has have had be been it its his her their an or not but also after before between during""".split())


# ---------------------------------------------------------------- passage dan kemiripannya

def passages(records):
    """(pid per soal, list passage unik); urutan passage = urutan kemunculan."""
    ctxs = list(dict.fromkeys(x["context"] for x in records))
    idx = {c: i for i, c in enumerate(ctxs)}
    return np.array([idx[x["context"]] for x in records]), ctxs


def fit_passage_vectorizer(train_contexts):
    vec = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    vec.fit([normalize_text(c) for c in train_contexts])
    return vec


def passage_cosine(vec, a_contexts, b_contexts=None):
    """Matriks cosine (dense) antar passage; `b_contexts=None` -> a vs a dengan diagonal 1."""
    A = vec.transform([normalize_text(c) for c in a_contexts])
    B = A if b_contexts is None else vec.transform([normalize_text(c) for c in b_contexts])
    return (A @ B.T).toarray()


def passage_clusters(S, theta=THETA):
    """Label klaster per passage: komponen terhubung dari graf S >= theta (diagonal diabaikan)."""
    adj = csr_matrix((S >= theta) & ~np.eye(len(S), dtype=bool))
    return connected_components(adj, directed=False)[1]


def cluster_info(S, thetas=THETAS_INFO):
    """Ringkasan klaster tiap theta: jumlah klaster, passage yang punya tetangga, ukuran klaster terbesar."""
    rows = []
    for th in thetas:
        lab = passage_clusters(S, th)
        size = np.bincount(lab)
        rows.append({"theta": th, "klaster": int(len(size)), "passage_dalam_klaster_>1_%": round(100 * (size[lab] > 1).mean(), 1),
                     "klaster_terbesar": int(size.max())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- skema fold

def fold_schemes(records, S_train, theta=THETA, seed=0):
    """dict nama -> (fold per soal, grup untuk CV bersarang). `S_train` = cosine passage train (diagonal 1)."""
    n = len(records)
    pid, _ = passages(records)
    out = {}
    fold = np.empty(n, dtype=np.int8)
    for f, (_, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=seed).split(np.arange(n))):
        fold[te] = f
    out["per_soal"] = (fold, np.random.default_rng(seed).permutation(n))       # grup unik per soal
    out["per_passage"] = (_group_folds(pid), pid)
    cl = passage_clusters(S_train, theta)[pid]
    out["per_klaster"] = (_group_folds(cl), cl)
    return out


def _group_folds(groups):
    fold = np.full(len(groups), -1, dtype=np.int8)
    for f, (_, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.arange(len(groups)), groups=groups)):
        fold[te] = f
    return fold


def fold_sizes(fold):
    return np.bincount(fold, minlength=N_FOLDS)


def heldout_similarity(S_full, pid, fold):
    """Per soal: cosine maksimum passage-nya ke passage yang muncul di fold latih (fold lain).

    `S_full` = cosine passage train (diagonal 1: passage yang sama di fold latih memberi 1). Ini mengukur seberapa
    "dekat" data uji ke data latih di tiap skema fold."""
    best = np.zeros(len(pid))
    for f in range(N_FOLDS):
        te = np.flatnonzero(fold == f)
        present = np.flatnonzero(np.bincount(pid[fold != f], minlength=S_full.shape[0]) > 0)
        best[te] = S_full[np.ix_(pid[te], present)].max(axis=1)
    return best


def similarity_stats(values, thetas=THETAS_INFO):
    v = np.asarray(values)
    out = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
    for th in thetas:
        out[f">={th}_%"] = round(100 * float((v >= th).mean()), 1)
    return {k: (round(x, 3) if isinstance(x, float) else x) for k, x in out.items()}


# ---------------------------------------------------------------- bahasa, kata bersama, retrieval

def lang_guess(text):
    """'en' jika kata fungsi Inggris > Indonesia (dan >= 2), 'id' jika kata fungsi Indonesia >= Inggris (dan >= 1), selain itu 'unk'."""
    toks = _WORD.findall(text.lower())
    idc, enc = sum(t in ID_STOP for t in toks), sum(t in EN_STOP for t in toks)
    if enc > idc and enc >= 2:
        return "en"
    if idc >= enc and idc >= 1:
        return "id"
    return "unk"


def nonlatin_share(text):
    """Porsi huruf yang bukan aksara Latin (CJK, Arab, Kiril, Jawa, dst.)."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(not unicodedata.name(ch, "LATIN").startswith("LATIN") for ch in letters) / len(letters)


def probe(records, retriever, split):
    """Satu baris per soal: bahasa, kata bersama, skor retrieval, peringkat kalimat gold."""
    rows = []
    for x in records:
        q, ctx = x["question"], x["context"]
        q_set = {t for t in _WORD.findall(normalize_text(q)) if t not in QW_TOKENS}
        p_set = set(_WORD.findall(normalize_text(ctx)))
        hits = retriever.rank(q, ctx)
        imp = bool(x["is_impossible"])
        n_sent, rank = (len(hits), None) if imp else gold_rank(retriever, x)
        rows.append({
            "split": split, "id": x["id"], "impossible": imp,
            "q_content": len(q_set), "overlap": len(q_set & p_set) / len(q_set) if q_set else np.nan,
            "q_lang": lang_guess(q), "p_lang": lang_guess(ctx),
            "q_nonlatin": round(nonlatin_share(q), 3), "p_nonlatin": round(nonlatin_share(ctx), 3),
            "n_sent": len(sentence_spans(ctx)), "top_score": hits[0]["score"] if hits else 0.0,
            "gold_rank": rank if rank is not None else np.nan,
        })
    d = pd.DataFrame(rows)
    d["zero_score"] = d.top_score == 0
    return d


def short(text, n=220):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ..."

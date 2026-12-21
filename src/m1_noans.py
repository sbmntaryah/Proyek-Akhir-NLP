"""M1 keputusan no-answer: skor top-1 out-of-fold, fitur level soal, dan classifier kecil.

Dipakai notebook 02m. Semua perhitungan latih memakai train saja (CV per passage); validation tidak dipakai di sini.

Fitur level soal (satu baris per soal; definisi):
- skor ranker  : s1 (probabilitas kandidat top-1), s2 (kandidat urutan 2), top5 (rata-rata 5 skor teratas)
- retrieval    : sent_tfidf (skor TF-IDF kalimat teratas), sent_gap (selisih kalimat 1 dan 2), overlap_top (porsi kata
                 isi soal yang ada di kalimat teratas), overlap_max (idem untuk kalimat terbaik)
- soal vs passage:
    q_len        jumlah kata isi soal (kata tanya dibuang)
    q_miss_frac  porsi kata isi soal yang tidak muncul di seluruh passage
    q_cap_miss   jumlah kata berkapital di soal (selain kata pertama) yang tidak muncul di passage
    q_num_miss   jumlah angka di soal yang tidak muncul di passage
    has_neg      soal memuat tidak/bukan/belum/tanpa/tak
    n_sent       jumlah kalimat passage
    qword        kode kata tanya
"""
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.data_utils import QUESTION_WORDS, question_word
from src.m1_cv import N_FOLDS, rank_metrics
from src.m1_features import QW_TOKENS
from src.m1_retrieval import normalize_text, sentence_spans

_WORD = re.compile(r"(?u)\b\w+\b")
_NEG = {"tidak", "bukan", "belum", "tanpa", "tak"}
_QCODE = {w: i for i, w in enumerate(sorted(set(QUESTION_WORDS) | {"di mana", "lainnya"}))}
GRID = np.append(np.round(np.linspace(0, 1, 201), 3), 1.01)

SCORE_F = ["s1", "s2", "top5"]
RETR_F = ["sent_tfidf", "sent_gap", "overlap_top", "overlap_max"]
QP_F = ["q_len", "q_miss_frac", "q_cap_miss", "q_num_miss", "has_neg", "n_sent", "qword"]
FEATURE_SETS = {
    "A: s1 saja": ["s1"],
    "B: + sebaran skor ranker": SCORE_F,
    "C: + retrieval": SCORE_F + RETR_F,
    "D: + soal vs passage": SCORE_F + RETR_F + QP_F,
}


def question_features(records, retriever):
    """DataFrame fitur level soal non-ranker (RETR_F + QP_F), satu baris per record."""
    out = []
    for x in records:
        q_raw, ctx = x["question"], x["context"]
        q_tok = [t for t in _WORD.findall(normalize_text(q_raw)) if t not in QW_TOKENS]
        q_set = set(q_tok)
        p_set = set(_WORD.findall(normalize_text(ctx)))
        hits = retriever.rank(q_raw, ctx)
        ov = [len(q_set & set(_WORD.findall(normalize_text(h["text"])))) / max(len(q_set), 1) for h in hits]
        raw = _WORD.findall(q_raw)
        caps = [w.lower() for k, w in enumerate(raw) if k > 0 and w[:1].isupper()]
        nums = [w for w in raw if w.isdigit()]
        out.append({
            "sent_tfidf": hits[0]["score"] if hits else 0.0,
            "sent_gap": (hits[0]["score"] - hits[1]["score"]) if len(hits) > 1 else 0.0,
            "overlap_top": ov[0] if hits else 0.0,
            "overlap_max": max(ov) if hits else 0.0,
            "q_len": len(q_tok),
            "q_miss_frac": sum(t not in p_set for t in q_set) / max(len(q_set), 1),
            "q_cap_miss": sum(w not in p_set for w in caps),
            "q_num_miss": sum(w not in p_set for w in nums),
            "has_neg": int(bool(q_set & _NEG)),
            "n_sent": len(sentence_spans(ctx)),
            "qword": _QCODE.get(question_word(q_raw), _QCODE["lainnya"]),
        })
    return pd.DataFrame(out, columns=RETR_F + QP_F)


def question_table(table, rows, sc, records, golds, ans_q_fold, is_ans_row):
    """Satu baris per soal dari skor kandidat `sc` pada baris tabel `rows`.

    Kolom: s1, s2, top5, EM, F1 (top-1 untuk soal answerable `ans_q_fold`, 0 untuk unanswerable), top_start,
    top_end (offset kandidat top-1). Indeks = qidx. `is_ans_row` = penanda baris milik soal answerable.
    """
    q = table["qidx"].to_numpy()[rows]
    order = np.lexsort((-sc, q))
    qs = q[order]
    st = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    en = np.r_[st[1:], len(qs)]
    ss = sc[order]
    top_row = rows[order[st]]
    d = pd.DataFrame({"qidx": qs[st], "s1": ss[st],
                      "s2": [ss[s + 1] if e - s > 1 else 0.0 for s, e in zip(st, en)],
                      "top5": [ss[s:min(e, s + 5)].mean() for s, e in zip(st, en)],
                      "top_start": table["start"].to_numpy()[top_row],
                      "top_end": table["end"].to_numpy()[top_row]}).set_index("qidx")
    m = rank_metrics(table, rows[is_ans_row], sc[is_ans_row], records, ans_q_fold, golds)
    d["EM"], d["F1"] = 0.0, 0.0
    d.loc[m.qidx.to_numpy(), "EM"] = m.EM.to_numpy()
    d.loc[m.qidx.to_numpy(), "F1"] = m.F1.to_numpy()
    return d


def score_questions(table, X, columns, features, model, records, golds):
    """Skor semua soal di `table` dengan `model` yang sudah dilatih (dipakai untuk validation).

    Return DataFrame seperti `question_table`, satu baris per soal di `records` (soal tanpa kandidat bernilai 0).
    """
    Xc = X[:, [columns.index(f) for f in features]]
    rows = np.arange(len(table))
    sc = model.predict_proba(Xc)[:, 1]
    ans_q = np.array(sorted(golds))
    is_ans = np.isin(table["qidx"].to_numpy(), ans_q)
    d = question_table(table, rows, sc, records, golds, ans_q, is_ans)
    return d.reindex(range(len(records))).fillna(0.0)


def oof_top1(table, X, records, fold_of_q, features, train_rows, make_model, columns, golds):
    """Skor top-1 out-of-fold untuk SEMUA soal (answerable dan unanswerable).

    Latih ranker di fold latih (baris `train_rows`), beri skor semua kandidat tiap soal di fold uji.
    Return DataFrame indeks = qidx dengan kolom s1, s2, top5, EM, F1 (EM/F1 top-1 untuk soal answerable,
    0 untuk unanswerable). Soal tanpa kandidat bernilai 0.
    """
    cols = [columns.index(f) for f in features]
    Xc = X[:, cols]
    q = table["qidx"].to_numpy()
    y = table["label"].to_numpy()
    row_fold = fold_of_q[q]
    train_fold = row_fold[train_rows]
    ans_q = np.array(sorted(golds))
    ans_row = np.isin(q, ans_q)
    parts = []
    for f in range(N_FOLDS):
        model = make_model(features)
        tr = train_rows[train_fold != f]
        model.fit(Xc[tr], y[tr])
        te = np.flatnonzero(row_fold == f)
        sc = model.predict_proba(Xc[te])[:, 1]
        a = ans_row[te]
        d = question_table(table, te, sc, records, golds, ans_q[fold_of_q[ans_q] == f], a)
        parts.append(d)
    out = pd.concat(parts).sort_index()
    return out.reindex(range(len(records))).fillna(0.0)


def decision_scores(answer, em_a, f1_a, imp):
    """EM, F1, score = (EM + F1) / 2 (dalam %) jika `answer[i]` dijawab dengan top-1, selain itu dikosongkan."""
    em = np.where(answer, em_a, imp.astype(float)).mean() * 100
    f1 = np.where(answer, f1_a, imp.astype(float)).mean() * 100
    return em, f1, (em + f1) / 2


def best_threshold(p, em_a, f1_a, imp, idx):
    """tau pada GRID yang memaksimalkan EM pada soal `idx` (seri: F1 tertinggi); jawab jika p >= tau."""
    best, arg = (-1.0, -1.0), 0.0
    for t in GRID:
        em, f1, _ = decision_scores(p[idx] >= t, em_a[idx], f1_a[idx], imp[idx])
        if (em, f1) > best:
            best, arg = (em, f1), t
    return float(arg)


def threshold_cv(p, em_a, f1_a, imp, fold_of_q):
    """Threshold dipilih di fold latih, dipakai di fold uji. Return (answer, taus per fold)."""
    answer = np.zeros(len(p), dtype=bool)
    taus = []
    for f in range(N_FOLDS):
        tr, te = np.flatnonzero(fold_of_q != f), np.flatnonzero(fold_of_q == f)
        t = best_threshold(p, em_a, f1_a, imp, tr)
        taus.append(t)
        answer[te] = p[te] >= t
    return answer, taus


def _clf(seed=0, features=None):
    # classifier kecil: pohon dangkal, hiperparameter ditetapkan di awal (tidak dituning)
    cat = [f == "qword" for f in features] if features else None
    return HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05, random_state=seed,
                                          categorical_features=cat if cat and any(cat) else None)


def classifier_fit_predict(F_train, imp_train, F_new, features, seed=0):
    """Latih classifier P(answerable) pada seluruh `F_train` dan beri probabilitas untuk `F_new`."""
    m = _clf(seed, features)
    m.fit(F_train[features].to_numpy(dtype=np.float32), (~imp_train).astype(int))
    return m.predict_proba(F_new[features].to_numpy(dtype=np.float32))[:, 1]


def classifier_cv(F, features, imp, groups, fold_of_q, em_a, f1_a, seed=0, inner=4):
    """P(answerable) out-of-fold dengan classifier kecil di atas `features` dari DataFrame `F`.

    Untuk tiap fold luar: threshold dipilih dari P out-of-fold DALAM fold latih (GroupKFold `inner` per passage)
    sehingga tidak bias; classifier lalu dilatih ulang di seluruh fold latih dan dipakai di fold uji.
    Return (p, answer, taus): p = P(answerable) di fold uji, answer = keputusan menjawab.
    """
    Xf = F[features].to_numpy(dtype=np.float32)
    y = (~imp).astype(int)
    p = np.zeros(len(F))
    answer = np.zeros(len(F), dtype=bool)
    taus = []
    for f in range(N_FOLDS):
        tr, te = np.flatnonzero(fold_of_q != f), np.flatnonzero(fold_of_q == f)
        p_in = np.zeros(len(F))
        for a, b in GroupKFold(n_splits=inner).split(tr, groups=groups[tr]):
            m = _clf(seed, features)
            m.fit(Xf[tr[a]], y[tr[a]])
            p_in[tr[b]] = m.predict_proba(Xf[tr[b]])[:, 1]
        t = best_threshold(p_in, em_a, f1_a, imp, tr)
        m = _clf(seed, features)
        m.fit(Xf[tr], y[tr])
        p[te] = m.predict_proba(Xf[te])[:, 1]
        answer[te] = p[te] >= t
        taus.append(t)
    return p, answer, taus


def auc_answerable(score, imp):
    """AUC dengan answerable sebagai kelas positif."""
    return float(roc_auc_score(~imp, score))


def remap_categories(table, cats_from, cats_to):
    """Salinan `table` dengan kode fitur kategorikal dipetakan dari `cats_from` ke kode `cats_to`.

    `build_candidate_table` memberi kode menurut urutan kemunculan di data yang dibangun, jadi tabel validation
    harus dipetakan ke kode tabel train sebelum dipakai model latih. Nilai yang tidak ada di train diberi -1.
    Return (tabel, jumlah baris dengan kategori tak dikenal).
    """
    t = table.copy()
    unseen = 0
    for c, vals in cats_from.items():
        lut = {v: i for i, v in enumerate(cats_to[c])}
        arr = np.array([lut.get(v, -1) for v in vals], dtype=np.int16)
        t[c] = arr[t[c].to_numpy()]
        unseen += int((t[c] < 0).sum())
    return t, unseen

"""M1 tahap 3: span ranker (Logistic Regression) di atas fitur kandidat.

Fitur kategorikal di-one-hot, fitur numerik di-standardisasi, lalu Logistic Regression
memberi skor P(kandidat benar). Kandidat dengan skor tertinggi dipilih sebagai jawaban.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.m1_features import candidate_features
from src.m1_spans import candidate_spans

CAT_FEATURES = ["qword", "cand_type", "qword_type"]
NUM_FEATURES = [
    "sent_rank", "sent_score", "sent_score_ratio", "sent_idx", "q_overlap_sent",
    "cand_q_overlap", "window_q_overlap", "dist_q",
    "n_words", "rel_start", "has_digit", "has_year", "first_cap",
    "at_sent_start", "at_sent_end", "prev_punct", "next_punct", "first_func", "last_func",
]
FEATURES = CAT_FEATURES + NUM_FEATURES


def make_model(C=1.0, seed=0):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", StandardScaler(), NUM_FEATURES),
    ])
    clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_ranker(df, include_unanswerable=True, C=1.0, seed=0):
    """Latih ranker dari DataFrame keluaran m1_dataset (kolom FEATURES dan label)."""
    d = df if include_unanswerable else df[~df.is_impossible]
    model = make_model(C=C, seed=seed)
    model.fit(d[FEATURES], d["label"])
    return model


def candidate_table(x, retriever, k=3):
    """Semua kandidat soal `x` dan tabel fiturnya: (list kandidat, DataFrame[FEATURES])."""
    hits = retriever.rank(x["question"], x["context"], k=k)
    cands = candidate_spans(x["context"], hits)
    feats = candidate_features(x["question"], x["context"], hits, cands)
    return cands, pd.DataFrame(feats, columns=FEATURES)


def coefficients(model):
    """Koefisien Logistic Regression per fitur (setelah one-hot), urut naik."""
    names = model.named_steps["pre"].get_feature_names_out()
    return pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values()

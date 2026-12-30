"""M1 final: prediksi validation (cek reproduksi) dan test dengan konfigurasi yang sama dengan notebook 02n.

Konfigurasi (ditetapkan di E7/E8, dievaluasi sekali di 02n):
- retriever TF-IDF (IDF dari passage train), kandidat 1-30 kata di top-3 kalimat;
- ranker HGB default dengan 26 fitur = 22 baseline + cap_frac, all_cap, prev_cap_in, next_cap,
  dilatih di seluruh baris latih train (semua positif + 50 negatif acak per soal, seed 0);
- keputusan no-answer: classifier D (HGB kecil) di atas skor ranker + fitur retrieval + fitur soal vs passage,
  dilatih di skor top-1 out-of-fold train; tau dipilih dari P(answerable) out-of-fold train.
Validation dan test tidak dipakai untuk memilih apa pun. Validation hanya dinilai untuk memastikan hasil
02n tereproduksi (EM 38,54, F1 41,07).

Jalankan dari root repo:
    python -m src.m1_predict                  # validation (cek) + test jika data/raw/test.jsonl ada
Output: outputs/predictions/m1_final_<split>.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import m1_cv as C
from src import m1_newfeat as N
from src import m1_noans as NA
from src.baseline_empty import write_predictions
from src.data_utils import load_split
from src.evaluate import evaluate, read_predictions
from src.m1_ranker import FEATURES
from src.m1_retrieval import SentenceRetriever

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "outputs" / "predictions"
CACHE = ROOT / "data" / "processed" / "m1_train_full.pkl"
FINAL = FEATURES + ["cap_frac", "all_cap", "prev_cap_in", "next_cap"]
COLUMNS = FEATURES + N.NEW_FEATURES + N.EXTRA_FEATURES
D = NA.FEATURE_SETS["D: + soal vs passage"]
EXPECTED_VAL = {"EM": 38.54, "F1": 41.07}       # 02n, final 26 + classifier D
EXPECTED_TAU = 0.75


def matrix(table, records, retriever):
    newf, _ = N.new_feature_table(table, records)
    extra = N.extra_feature_table(table, records, retriever)
    return np.hstack([C.feature_matrix(table), newf.to_numpy(dtype=np.float32), extra.to_numpy(dtype=np.float32)])


def fit_train(retriever):
    train = load_split("train")
    t0 = time.time()
    if CACHE.exists():
        saved = pd.read_pickle(CACHE)
    else:
        print("membangun tabel kandidat train (sekali, lalu disimpan di data/processed/)", flush=True)
        table, categories = C.build_candidate_table(train, retriever)
        saved = {"table": table, "categories": categories}
        pd.to_pickle(saved, CACHE)
    table, categories = saved["table"], saved["categories"]
    print(f"train: {len(train)} soal, {len(table)} kandidat ({time.time() - t0:.0f} detik)", flush=True)

    X = matrix(table, train, retriever)
    imp = np.array([x["is_impossible"] for x in train])
    groups = pd.factorize(pd.Series([x["context"] for x in train]))[0]
    fold_of_q = C.fold_assignments(train)
    golds = C._golds(train)
    rows0 = C.sample_training_rows(table, n_neg=50, seed=0)
    y = table["label"].to_numpy()

    o = NA.oof_top1(table, X, train, fold_of_q, FINAL, rows0, C.make_hgb, COLUMNS, golds)
    F = pd.concat([o[NA.SCORE_F].reset_index(drop=True),
                   NA.question_features(train, retriever).reset_index(drop=True)], axis=1)
    em_a, f1_a = o.EM.to_numpy(), o.F1.to_numpy()
    p_oof, _, _ = NA.classifier_cv(F, D, imp, groups, fold_of_q, em_a, f1_a)
    tau = NA.best_threshold(p_oof, em_a, f1_a, imp, np.arange(len(train)))
    em_ans = 100 * o.EM[~imp].mean()
    print(f"EM top-1 answerable OOF train {em_ans:.2f} (E8: 25,96) | tau classifier D {tau} (02n: 0,750)", flush=True)
    assert abs(em_ans - 25.96) < 0.01, "ranker OOF tidak sama dengan E8"
    assert abs(tau - EXPECTED_TAU) < 1e-9, "tau tidak sama dengan 02n"

    cols = [COLUMNS.index(f) for f in FINAL]
    ranker = C.make_hgb(FINAL).fit(X[:, cols][rows0], y[rows0])
    return dict(F=F, imp=imp, tau=tau, ranker=ranker, categories=categories)


def score_unlabeled(table, X, model, n_records):
    """Seperti `NA.score_questions`, tetapi tanpa EM/F1 (untuk test tanpa gold).

    Urutan dan aturan seri sama dengan `NA.question_table`: skor menurun, seri -> kandidat lebih awal.
    """
    sc = model.predict_proba(X[:, [COLUMNS.index(f) for f in FINAL]])[:, 1]
    q = table["qidx"].to_numpy()
    order = np.lexsort((-sc, q))
    qs, ss = q[order], sc[order]
    st = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    en = np.r_[st[1:], len(qs)]
    top_row = order[st]
    d = pd.DataFrame({"qidx": qs[st], "s1": ss[st],
                      "s2": [ss[s + 1] if e - s > 1 else 0.0 for s, e in zip(st, en)],
                      "top5": [ss[s:min(e, s + 5)].mean() for s, e in zip(st, en)],
                      "top_start": table["start"].to_numpy()[top_row],
                      "top_end": table["end"].to_numpy()[top_row]}).set_index("qidx")
    return d.reindex(range(n_records)).fillna(0.0)


def predict(split, records, retriever, M):
    t0 = time.time()
    table, cats = C.build_candidate_table(records, retriever)
    table, unseen = NA.remap_categories(table, cats, M["categories"])
    X = matrix(table, records, retriever)
    X[:, :3][X[:, :3] < 0] = np.nan          # kategori tidak dikenal = missing (sama dengan 02n)
    golds = C._golds(records)
    if golds:
        sq = NA.score_questions(table, X, COLUMNS, FINAL, M["ranker"], records, golds)
        su = score_unlabeled(table, X, M["ranker"], len(records))
        cols = NA.SCORE_F + ["top_start", "top_end"]
        assert np.allclose(sq[cols].to_numpy(), su[cols].to_numpy()), "score_unlabeled beda dari score_questions"
    else:
        sq = score_unlabeled(table, X, M["ranker"], len(records))
    F = pd.concat([sq[NA.SCORE_F].reset_index(drop=True),
                   NA.question_features(records, retriever).reset_index(drop=True)], axis=1)
    p = NA.classifier_fit_predict(M["F"], M["imp"], F, D)
    answer = p >= M["tau"]
    preds = {x["id"]: (x["context"][int(sq.top_start[i]):int(sq.top_end[i])] if answer[i] else "")
             for i, x in enumerate(records)}
    path = PRED / f"m1_final_{split}.csv"
    write_predictions(preds, path)
    print(f"{split}: {len(records)} soal, {len(table)} kandidat, kategori tak dikenal {unseen}, "
          f"dijawab {100 * answer.mean():.2f}% -> {path.relative_to(ROOT)} ({time.time() - t0:.0f} detik)", flush=True)
    return path


def main():
    train = load_split("train")
    retriever = SentenceRetriever().fit([x["context"] for x in train])     # IDF dari train
    M = fit_train(retriever)

    val = load_split("validation")
    path = predict("validation", val, retriever, M)
    res = evaluate(val, read_predictions(path))
    print("validation:", res, flush=True)
    assert abs(res["EM"] - EXPECTED_VAL["EM"]) < 0.01 and abs(res["F1"] - EXPECTED_VAL["F1"]) < 0.01, \
        "validation tidak sama dengan 02n; prediksi test tidak dibuat"

    test_path = ROOT / "data" / "raw" / "test.jsonl"
    if not test_path.exists():
        print("data/raw/test.jsonl tidak ada: hanya validation")
        return
    test = load_split("test")
    for x in test:                       # test tanpa jawaban: label kandidat semua 0, tidak dipakai model
        x.setdefault("answers", [])
        x.setdefault("is_impossible", True)
    predict("test", test, retriever, M)


if __name__ == "__main__":
    sys.exit(main())

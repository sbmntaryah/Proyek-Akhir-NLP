"""M1 eksplorasi fitur: tabel kandidat lengkap, cross-validation per passage, ablation fitur.

Protokol: reports/experiments.md (bagian "M1 eksplorasi fitur: protokol evaluasi").

Alur:
1. `build_candidate_table`: fitur dan label SEMUA kandidat tiap soal (top-3 kalimat), dihitung sekali.
2. `sample_training_rows`: pilih baris latih (semua positif + n_neg negatif acak per soal) dengan
   urutan penarikan acak yang sama dengan `src/m1_dataset.py`, jadi seed 0 menghasilkan baris yang
   sama dengan `data/processed/m1_train_rows.pkl` (dicek lewat `compare_with_rows`).
3. `fold_assignments`: 5-fold GroupKFold per passage (tanpa shuffle, deterministik).
4. `run_cv`: latih ranker HGB di fold latih dengan subset fitur, evaluasi di fold uji dengan semua
   kandidat soal answerable (EM, F1, hit@3).
5. `permutation_importance`, `random_control`, `results_table`: analisis pendukung.

Modul ini tidak mengubah `m1_features`, `m1_dataset`, `m1_ranker`, atau `m1_eval`.
"""
import multiprocessing as mp
import random
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from src.evaluate import exact_match, f1, gold_answers
from src.m1_features import candidate_features
from src.m1_labels import gold_norm_set, is_gold
from src.m1_ranker import CAT_FEATURES, FEATURES
from src.m1_spans import candidate_spans

FEATURE_GROUPS = {
    "G1 tipe jawaban": ["qword", "cand_type", "qword_type"],
    "G2 skor retrieval": ["sent_rank", "sent_score", "sent_score_ratio"],
    "G3 posisi": ["sent_idx", "rel_start", "at_sent_start", "at_sent_end"],
    "G4 overlap leksikal": ["q_overlap_sent", "cand_q_overlap", "window_q_overlap", "dist_q"],
    "G5 panjang dan bentuk": ["n_words", "has_digit", "has_year", "first_cap"],
    "G6 tepi kandidat": ["prev_punct", "next_punct", "first_func", "last_func"],
}
assert sorted(sum(FEATURE_GROUPS.values(), [])) == sorted(FEATURES), "kelompok harus mencakup 22 fitur"

N_FOLDS = 5
META = ["qidx", "label", "start", "end"]
_FLOAT_COLS = ["sent_score", "sent_score_ratio", "q_overlap_sent", "cand_q_overlap",
               "window_q_overlap", "rel_start"]


# ---------------------------------------------------------------- tabel kandidat lengkap

_RETRIEVER = None


def _init_worker(retriever):
    global _RETRIEVER
    _RETRIEVER = retriever


def _chunk_rows(args):
    """Baris (fitur + label) semua kandidat untuk sekelompok soal: DataFrame dengan kolom META + FEATURES."""
    chunk, k = args
    rows = []
    for qidx, x in chunk:
        hits = _RETRIEVER.rank(x["question"], x["context"], k=k)
        cands = candidate_spans(x["context"], hits)
        gold = gold_norm_set(x)
        feats = candidate_features(x["question"], x["context"], hits, cands)
        for c, f in zip(cands, feats):
            rows.append({"qidx": qidx, "label": int(is_gold(c, gold)),
                         "start": c["start"], "end": c["end"], **f})
    return pd.DataFrame(rows, columns=META + FEATURES)


def build_candidate_table(records, retriever, k=3, workers=None, chunk_size=40, log_every=50):
    """Fitur dan label semua kandidat (top-k kalimat) untuk `records`.

    Return (table, categories). `qidx` = indeks soal di `records`; baris terurut menurut soal lalu
    urutan kandidat (sama dengan `candidate_spans`). Fitur kategorikal disimpan sebagai kode integer;
    `categories[nama]` = list nilai asli (indeks = kode).
    """
    chunks = [[(i, records[i]) for i in range(s, min(s + chunk_size, len(records)))]
              for s in range(0, len(records), chunk_size)]
    workers = workers or mp.cpu_count()
    maps = {c: {} for c in CAT_FEATURES}
    frames, t0 = [], time.time()
    with mp.Pool(workers, initializer=_init_worker, initargs=(retriever,)) as pool:
        for n, df in enumerate(pool.imap(_chunk_rows, [(c, k) for c in chunks]), 1):
            for c in CAT_FEATURES:
                m = maps[c]
                df[c] = df[c].map(lambda v, m=m: m.setdefault(v, len(m))).astype("int16")
            frames.append(df)
            if log_every and n % log_every == 0:
                print(f"  {min(n * chunk_size, len(records))}/{len(records)} soal, "
                      f"{sum(len(f) for f in frames)} baris, {time.time() - t0:.0f} detik", flush=True)
    table = pd.concat(frames, ignore_index=True)
    for c in _FLOAT_COLS:
        table[c] = table[c].astype("float32")
    for c in table.columns:
        if c in CAT_FEATURES or c in _FLOAT_COLS:
            continue
        table[c] = table[c].astype("int32" if c in ("qidx", "start", "end") else "int16")
    for c in ["label", "has_digit", "has_year", "first_cap", "at_sent_start", "at_sent_end",
              "prev_punct", "next_punct", "first_func", "last_func", "sent_rank"]:
        table[c] = table[c].astype("int8")
    categories = {c: sorted(m, key=m.get) for c, m in maps.items()}
    return table, categories


def feature_matrix(table):
    """Matriks float32 (baris x 22 fitur) dengan urutan kolom = FEATURES."""
    return table[FEATURES].to_numpy(dtype=np.float32)


# ---------------------------------------------------------------- baris latih dan fold

def sample_training_rows(table, n_neg=50, seed=0):
    """Indeks baris latih: semua positif + n_neg negatif acak per soal.

    Meniru `src/m1_dataset.build_dataset`: satu `random.Random(seed)` dipakai berurutan atas soal,
    `rng.sample` dipanggil hanya jika negatif > n_neg. Return array indeks (terurut).
    """
    rng = random.Random(seed)
    q = table["qidx"].to_numpy()
    y = table["label"].to_numpy()
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    ends = np.r_[starts[1:], len(q)]
    keep = []
    for s, e in zip(starts, ends):
        lab = y[s:e]
        pos = [int(i) for i in np.flatnonzero(lab == 1)]
        neg = [int(i) for i in np.flatnonzero(lab == 0)]
        if len(neg) > n_neg:
            neg = rng.sample(neg, n_neg)
        keep.append(s + np.array(sorted(pos + neg), dtype=np.int64))
    return np.concatenate(keep)


def labels_from_rows(table, old, qids):
    """Label kandidat di `table` menurut `old` (tabel latih lama): 1 jika (qid, start, end) positif di `old`.

    Dipakai untuk mereproduksi tabel latih yang dibuat dengan aturan label lama (sebelum normalisasi
    evaluasi diubah). `qids[i]` = id soal ke-i di `records`. Return array int8 sejajar dengan `table`.
    """
    idx = {q: i for i, q in enumerate(qids)}
    pos = old[old["label"] == 1]
    assert max(table["start"].max(), table["end"].max(), pos["end"].max()) < (1 << 21)
    key = lambda qi, s_, e_: (qi.astype(np.int64) << 42) | (s_.astype(np.int64) << 21) | e_.astype(np.int64)
    old_key = key(pos["qid"].map(idx).to_numpy(), pos["start"].to_numpy(), pos["end"].to_numpy())
    tab_key = key(table["qidx"].to_numpy(), table["start"].to_numpy(), table["end"].to_numpy())
    return np.isin(tab_key, old_key).astype(np.int8)


def compare_with_rows(table, categories, rows_idx, old):
    """Bandingkan baris terpilih dengan tabel lama (`m1_train_rows.pkl`). Return dict ringkasan."""
    new = table.iloc[rows_idx].reset_index(drop=True)
    out = {"baris_baru": len(new), "baris_lama": len(old)}
    if len(new) != len(old):
        return out
    out["label_sama"] = bool((new["label"].to_numpy() == old["label"].to_numpy()).all())
    out["start_end_sama"] = bool((new["start"].to_numpy() == old["start"].to_numpy()).all()
                                 and (new["end"].to_numpy() == old["end"].to_numpy()).all())
    bad = []
    for f in FEATURES:
        if f in CAT_FEATURES:
            ok = (np.array(categories[f], dtype=object)[new[f].to_numpy()] == old[f].to_numpy()).all()
        else:
            ok = np.allclose(new[f].to_numpy(dtype=np.float64), old[f].to_numpy(dtype=np.float64),
                             rtol=1e-5, atol=1e-6)
        if not ok:
            bad.append(f)
    out["fitur_beda"] = bad
    return out


def fold_assignments(records, n_splits=N_FOLDS):
    """Nomor fold (0..n_splits-1) per soal: GroupKFold per passage, tanpa shuffle."""
    groups = pd.factorize(pd.Series([x["context"] for x in records]))[0]
    fold = np.full(len(records), -1, dtype=np.int8)
    for f, (_, te) in enumerate(GroupKFold(n_splits=n_splits).split(np.arange(len(records)), groups=groups)):
        fold[te] = f
    return fold


# ---------------------------------------------------------------- model dan evaluasi

def make_hgb(features, seed=0):
    """HGB hiperparameter default (random_state = seed); fitur kategorikal sebagai kategori."""
    return HistGradientBoostingClassifier(
        categorical_features=[f in CAT_FEATURES for f in features], random_state=seed)


def _golds(records):
    return {i: gold_answers(x) for i, x in enumerate(records) if not x["is_impossible"]}


def rank_metrics(table, rows, scores, records, answerable_q, golds=None):
    """EM, F1, hit@3 (nilai 0/1 per soal) untuk soal answerable `answerable_q` pada baris `rows`.

    `scores` sejajar dengan `rows`; top-1 = skor tertinggi (seri: kandidat lebih awal). Soal tanpa
    kandidat bernilai 0. Return DataFrame [qidx, EM, F1, hit3].
    """
    golds = golds or _golds(records)
    q = table["qidx"].to_numpy()[rows]
    order = np.lexsort((-scores, q))                 # urut per soal, skor menurun, seri stabil
    q_sorted = q[order]
    starts = np.flatnonzero(np.r_[True, q_sorted[1:] != q_sorted[:-1]])
    ends = np.r_[starts[1:], len(q_sorted)]
    block = {int(q_sorted[s]): (s, e) for s, e in zip(starts, ends)}
    st, en = table["start"].to_numpy(), table["end"].to_numpy()
    out = []
    for qi in answerable_q:
        qi = int(qi)
        em = f1v = hit = 0.0
        if qi in block:
            s, e = block[qi]
            ctx, gl = records[qi]["context"], golds[qi]
            top = rows[order[s:min(s + 3, e)]]
            texts = [ctx[st[r]:en[r]] for r in top]
            em = float(max(exact_match(texts[0], g) for g in gl))
            f1v = float(max(f1(texts[0], g) for g in gl))
            hit = float(any(exact_match(t, g) for t in texts for g in gl))
        out.append((qi, em, f1v, hit))
    return pd.DataFrame(out, columns=["qidx", "EM", "F1", "hit3"])


def run_cv(table, X, records, fold_of_q, features, train_rows, model_seed=0, golds=None, name="",
           columns=None):
    """CV 5-fold: latih di fold latih (baris `train_rows`), evaluasi semua kandidat di fold uji.

    `X` = feature_matrix(table). Return (per_fold, per_soal): metrik tiap fold (%) dan hasil per
    soal answerable (untuk perbandingan berpasangan). `columns` = nama kolom `X` (default FEATURES);
    diisi jika `X` diperluas dengan fitur baru.
    """
    columns = list(columns) if columns is not None else FEATURES
    cols = [columns.index(f) for f in features]
    Xc = X[:, cols]
    q = table["qidx"].to_numpy()
    y = table["label"].to_numpy()
    row_fold = fold_of_q[q]
    train_fold = row_fold[train_rows]
    golds = golds or _golds(records)
    ans_q = np.array(sorted(golds))
    fold_ans = fold_of_q[ans_q]
    ans_row = np.isin(q, ans_q)
    per_fold, per_q = [], []
    for f in range(N_FOLDS):
        tr = train_rows[train_fold != f]
        model = make_hgb(features, seed=model_seed)
        model.fit(Xc[tr], y[tr])
        te = np.flatnonzero((row_fold == f) & ans_row)
        scores = model.predict_proba(Xc[te])[:, 1]
        m = rank_metrics(table, te, scores, records, ans_q[fold_ans == f], golds)
        m["fold"] = f
        per_q.append(m)
        per_fold.append({"fold": f, "soal": len(m), "EM": 100 * m.EM.mean(),
                         "F1": 100 * m.F1.mean(), "hit3": 100 * m.hit3.mean()})
    return pd.DataFrame(per_fold), pd.concat(per_q, ignore_index=True)


def summarize(per_fold):
    """Rata-rata dan simpangan baku (ddof = 1) antar fold untuk EM, F1, hit3."""
    return {**{k: per_fold[k].mean() for k in ("EM", "F1", "hit3")},
            **{f"{k}_sd": per_fold[k].std(ddof=1) for k in ("EM", "F1", "hit3")}}


def random_control(table, records, fold_of_q, seed=0, golds=None):
    """Acuan batas bawah: skor acak seragam per kandidat (tanpa model), protokol evaluasi sama."""
    golds = golds or _golds(records)
    ans_q = np.array(sorted(golds))
    fold_ans = fold_of_q[ans_q]
    rng = np.random.default_rng(seed)
    q = table["qidx"].to_numpy()
    row_fold = fold_of_q[q]
    rows_f = []
    for f in range(N_FOLDS):
        te = np.flatnonzero((row_fold == f) & np.isin(q, ans_q))
        m = rank_metrics(table, te, rng.random(len(te)), records, ans_q[fold_ans == f], golds)
        rows_f.append({"fold": f, "soal": len(m), "EM": 100 * m.EM.mean(),
                       "F1": 100 * m.F1.mean(), "hit3": 100 * m.hit3.mean()})
    return pd.DataFrame(rows_f)


def permutation_importance(table, X, records, fold_of_q, features, train_rows, sets,
                           n_repeats=5, model_seed=0, seed=0, golds=None):
    """Penurunan EM answerable (poin) jika kolom pada tiap himpunan di `sets` diacak di fold uji.

    `sets`: dict nama -> list fitur (satu fitur, atau satu kelompok yang diacak bersamaan dengan
    permutasi baris yang sama). Model dilatih sekali per fold dengan `features`. Return DataFrame
    [set, drop_mean, drop_sd, EM_base] (drop_mean = rata-rata atas fold dan pengulangan).
    """
    cols_all = [FEATURES.index(f) for f in features]
    Xc = X[:, cols_all]
    pos = {f: i for i, f in enumerate(features)}
    golds = golds or _golds(records)
    ans_q = np.array(sorted(golds))
    fold_ans = fold_of_q[ans_q]
    q = table["qidx"].to_numpy()
    y = table["label"].to_numpy()
    row_fold = fold_of_q[q]
    train_fold = row_fold[train_rows]
    ans_row = np.isin(q, ans_q)
    rng = np.random.default_rng(seed)
    drops = {name: [] for name in sets}
    base = []
    for f in range(N_FOLDS):
        tr = train_rows[train_fold != f]
        model = make_hgb(features, seed=model_seed)
        model.fit(Xc[tr], y[tr])
        te = np.flatnonzero((row_fold == f) & ans_row)
        Xte = Xc[te]
        qs = ans_q[fold_ans == f]
        em0 = rank_metrics(table, te, model.predict_proba(Xte)[:, 1], records, qs, golds).EM.mean() * 100
        base.append(em0)
        for name, feats in sets.items():
            idx = [pos[x] for x in feats]
            for _ in range(n_repeats):
                Xp = Xte.copy()
                Xp[:, idx] = Xte[rng.permutation(len(te))][:, idx]
                em = rank_metrics(table, te, model.predict_proba(Xp)[:, 1], records, qs, golds).EM.mean() * 100
                drops[name].append(em0 - em)
        print(f"  fold {f} selesai", flush=True)
    return pd.DataFrame([{"set": n, "drop_mean": np.mean(d), "drop_sd": np.std(d, ddof=1),
                          "EM_base": np.mean(base)} for n, d in drops.items()])


# ---------------------------------------------------------------- ringkasan hasil

def results_table(results, baseline, noise_range):
    """Tabel hasil dari dict nama -> (per_fold, per_soal).

    Kolom: konfigurasi, n_fitur (jika tersedia), EM/F1/hit@3 answerable rata-rata +- sd antar fold,
    selisih EM terhadap baseline, jumlah fold yang lebih baik dari baseline (EM), dan catatan
    ("tidak berbeda nyata" jika |selisih EM| <= noise_range).
    """
    base_fold = results[baseline][0].set_index("fold")
    rows = []
    for name, (pf, _) in results.items():
        s = summarize(pf)
        d_em = s["EM"] - summarize(results[baseline][0])["EM"]
        better = int((pf.set_index("fold")["EM"] > base_fold["EM"]).sum())
        rows.append({
            "konfigurasi": name,
            "EM_ans": f"{s['EM']:.2f} ± {s['EM_sd']:.2f}",
            "F1_ans": f"{s['F1']:.2f} ± {s['F1_sd']:.2f}",
            "hit@3": f"{s['hit3']:.2f} ± {s['hit3_sd']:.2f}",
            "selisih_EM": round(d_em, 2),
            "fold_lebih_baik": f"{better}/{N_FOLDS}",
            "catatan": ("baseline" if name == baseline else
                        "tidak berbeda nyata" if abs(d_em) <= noise_range else
                        "lebih baik" if d_em > 0 else "lebih buruk"),
        })
    return pd.DataFrame(rows)

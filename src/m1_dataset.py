"""M1 tahap 3: dataset latih ranker (kandidat berlabel + fitur) dengan negative sampling.

Per soal: ambil top-k kalimat -> kandidat span -> label (cocok EM dengan gold atau tidak)
-> simpan semua kandidat positif dan n_neg kandidat negatif acak -> hitung fitur.
Soal unanswerable hanya menyumbang kandidat negatif (label 0).

Jalankan:
    python -m src.m1_dataset train --limit 300          # uji cepat
    python -m src.m1_dataset train                      # seluruh train
Hasil: data/processed/m1_<split>_rows.pkl (folder data/ tidak di-commit).
"""
import argparse
import random
import time
from pathlib import Path

import pandas as pd

from src.data_utils import load_split
from src.m1_features import candidate_features
from src.m1_labels import gold_norm_set, is_gold
from src.m1_retrieval import SentenceRetriever
from src.m1_spans import candidate_spans

PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def question_rows(x, retriever, k=3, n_neg=None, rng=None):
    """Baris dataset untuk satu soal. n_neg=None -> simpan semua kandidat (tanpa sampling)."""
    hits = retriever.rank(x["question"], x["context"], k=k)
    cands = candidate_spans(x["context"], hits)
    gold = gold_norm_set(x)
    labels = [int(is_gold(c, gold)) for c in cands]

    pos = [i for i, y in enumerate(labels) if y]
    neg = [i for i, y in enumerate(labels) if not y]
    if n_neg is not None and len(neg) > n_neg:
        neg = rng.sample(neg, n_neg)
    keep = sorted(pos + neg)

    feats = candidate_features(x["question"], x["context"], hits, [cands[i] for i in keep])
    return [{"qid": x["id"], "is_impossible": x["is_impossible"], "label": labels[i],
             "text": cands[i]["text"], "start": cands[i]["start"], "end": cands[i]["end"], **f}
            for i, f in zip(keep, feats)]


def build_dataset(records, retriever, k=3, n_neg=50, seed=0, log_every=1000):
    rng = random.Random(seed)
    rows = []
    for n, x in enumerate(records, 1):
        rows.extend(question_rows(x, retriever, k=k, n_neg=n_neg, rng=rng))
        if n % log_every == 0:
            print(f"  {n}/{len(records)} soal, {len(rows)} baris", flush=True)
    return pd.DataFrame(rows)


def describe(df, n_questions):
    ans = df[~df.is_impossible]
    pos_per_q = ans.groupby("qid").label.sum()
    print("soal diproses        :", n_questions)
    print("baris                :", len(df))
    print("kandidat positif     :", int(df.label.sum()))
    print("rasio positif        : %.2f%%" % (100 * df.label.mean()))
    print("soal answerable      :", ans.qid.nunique())
    print("  tanpa kandidat positif:", int((pos_per_q == 0).sum()))
    print("kolom                :", df.shape[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="train")
    ap.add_argument("--limit", type=int, default=None, help="hanya N soal pertama (uji cepat)")
    ap.add_argument("--n-neg", type=int, default=50, help="negatif acak per soal")
    ap.add_argument("--k", type=int, default=3, help="jumlah kalimat teratas")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = load_split("train")
    retriever = SentenceRetriever().fit([x["context"] for x in train])   # IDF dari train
    records = load_split(args.split)[:args.limit]

    t0 = time.time()
    df = build_dataset(records, retriever, k=args.k, n_neg=args.n_neg, seed=args.seed)
    print("waktu: %.1f detik" % (time.time() - t0))
    describe(df, len(records))

    if args.limit is None:
        PROC_DIR.mkdir(parents=True, exist_ok=True)
        out = PROC_DIR / f"m1_{args.split}_rows.pkl"
        df.to_pickle(out)
        print("disimpan ke", out)

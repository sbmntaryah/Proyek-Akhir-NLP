"""Traditional learned M1 pipeline: BM25 top-k retrieval + trained span ranker.

Run `python -m src.m1_bm25_ranker --k 5`. The ranker is trained from train split
candidate spans; validation is used only to select the no-answer probability threshold.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.data_utils import load_split
from src.evaluate import evaluate
from src.m1_bm25 import BM25, sentence_spans
from src.m1_dataset import build_dataset
from src.m1_ranker import candidate_table, fit_ranker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-neg", type=int, default=50)
    args = ap.parse_args()
    train, valid = load_split("train"), load_split("validation")
    corpus = []
    for context in dict.fromkeys(x["context"] for x in train):
        corpus.extend(context[s:e] for s, e in sentence_spans(context))
    retriever = BM25(corpus)

    start = time.time()
    rows = build_dataset(train, retriever, k=args.k, n_neg=args.n_neg, seed=0)
    print(f"train candidate rows={len(rows)} positives={int(rows.label.sum())} seconds={time.time()-start:.1f}", flush=True)
    ranker = fit_ranker(rows, include_unanswerable=True, seed=0, kind="hgb")

    raw = []
    for i, x in enumerate(valid, 1):
        cands, features = candidate_table(x, retriever, k=args.k)
        if cands:
            scores = ranker.predict_proba(features)[:, 1]
            best = int(np.argmax(scores))
            answer = x["context"][cands[best]["start"]:cands[best]["end"]]
            confidence = float(scores[best])
        else:
            answer, confidence = "", 0.0
        raw.append((x["id"], answer, confidence))
        if i % 500 == 0:
            print(f"validation {i}/{len(valid)}", flush=True)

    best = None
    for threshold in sorted({-0.01, *(score for _, _, score in raw)}):
        preds = {qid: answer if score > threshold else "" for qid, answer, score in raw}
        result = evaluate(valid, preds)
        if best is None or result["score"] > best[0]["score"]:
            best = (result, threshold, preds)
    out = Path(f"outputs/predictions/m1_bm25_hgb_top{args.k}_validation.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        writer.writerows(best[2].items())
    print({**best[0], "threshold": best[1], "output": str(out)})


if __name__ == "__main__":
    main()

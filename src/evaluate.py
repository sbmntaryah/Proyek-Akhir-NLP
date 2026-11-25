"""Evaluasi lokal EM dan token-level F1 (gaya SQuAD 2.0).

Catatan: normalisasi di bawah mengikuti skrip SQuAD (huruf kecil, hapus tanda
baca, rapikan spasi). Normalisasi evaluator leaderboard resmi belum diketahui,
jadi skor lokal bisa sedikit berbeda dari skor leaderboard.

Pemakaian:
    python -m src.evaluate data/raw/validation.jsonl outputs/predictions/m1_val.csv
CSV prediksi berformat `id,answer` (answer kosong = unanswerable).
"""
import collections
import csv
import re
import string
import sys

from src.data_utils import load_jsonl


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def exact_match(pred, gold):
    return float(normalize(pred) == normalize(gold))


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:  # salah satu kosong: benar hanya jika keduanya kosong
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def gold_answers(x):
    return [a["text"] for a in x["answers"]] or [""]


def evaluate(records, preds):
    """records: list instance gold; preds: dict id -> jawaban. Return dict skor (%)."""
    em = f = 0.0
    for x in records:
        pred = preds.get(x["id"], "")
        golds = gold_answers(x)
        em += max(exact_match(pred, g) for g in golds)
        f += max(f1(pred, g) for g in golds)
    n = len(records)
    return {"EM": round(100 * em / n, 2), "F1": round(100 * f / n, 2), "n": n}


def read_predictions(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return {row["id"]: row["answer"] or "" for row in csv.DictReader(fh)}


if __name__ == "__main__":
    gold = load_jsonl(sys.argv[1])
    print(evaluate(gold, read_predictions(sys.argv[2])))

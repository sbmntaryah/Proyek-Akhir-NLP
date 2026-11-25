"""Fungsi bantu untuk membaca dataset MRC (format SQuAD-like, .jsonl)."""
import json
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

QUESTION_WORDS = [
    "apa", "apakah", "siapa", "siapakah", "kapan", "kapankah", "di mana",
    "dimana", "dimanakah", "ke mana", "dari mana", "mengapa", "kenapa",
    "bagaimana", "berapa", "berapakah", "manakah", "mana",
]
_QW_NORMAL = {
    "apakah": "apa", "siapakah": "siapa", "kapankah": "kapan",
    "dimana": "di mana", "dimanakah": "di mana", "berapakah": "berapa",
    "kenapa": "mengapa", "manakah": "mana",
}


def load_jsonl(path):
    """Baca file .jsonl menjadi list of dict."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(name, data_dir=DATA_DIR):
    """Baca split 'train' / 'validation' / 'test' dari data/raw/<name>.jsonl."""
    return load_jsonl(Path(data_dir) / f"{name}.jsonl")


def tokens(text):
    """Tokenisasi sederhana: kata/angka, huruf kecil."""
    return re.findall(r"\w+", text.lower())


def sentences(text):
    """Segmentasi kalimat sederhana berdasarkan . ! ? diikuti spasi."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def question_word(question):
    """Kata tanya pertama yang muncul di pertanyaan (sudah dinormalisasi)."""
    q = question.lower()
    best, pos = None, len(q) + 1
    for w in QUESTION_WORDS:
        m = re.search(r"\b" + w + r"\b", q)
        if m and m.start() < pos:
            best, pos = w, m.start()
    if best is None:
        return "lainnya"
    return _QW_NORMAL.get(best, best)


def to_dataframe(records):
    """Ubah list instance menjadi DataFrame satu baris per pertanyaan."""
    rows = []
    for x in records:
        answers = x.get("answers", [])
        first = answers[0] if answers else None
        rows.append({
            "id": x["id"],
            "context": x["context"],
            "question": x["question"],
            "is_impossible": x.get("is_impossible", False),
            "n_answers": len(answers),
            "answer": first["text"] if first else "",
            "answer_start": first["answer_start"] if first else -1,
        })
    return pd.DataFrame(rows)

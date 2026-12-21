"""Baseline nol: semua prediksi kosong (unanswerable).

Jalankan: python -m src.baseline_empty validation
Output: outputs/predictions/baseline_empty_<split>.csv (id,answer)
"""
import csv
import sys
from pathlib import Path

from src.data_utils import load_split

PRED_DIR = Path(__file__).resolve().parents[1] / "outputs" / "predictions"


def write_predictions(preds, path):
    """Simpan dict id -> jawaban ke CSV id,answer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "answer"])
        for id_, answer in preds.items():
            writer.writerow([id_, answer])


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "validation"
    records = load_split(split)
    out = PRED_DIR / f"baseline_empty_{split}.csv"
    write_predictions({x["id"]: "" for x in records}, out)
    print(f"Menulis {len(records)} prediksi kosong ke {out}")

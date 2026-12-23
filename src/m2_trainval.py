"""M2: training dengan tambahan data validation (untuk model final Test Phase).

Model final dilatih di train + validation sehingga tidak bisa dinilai di validation lagi. Untuk
mengukur dulu apakah tambahan data membantu, validation dibelah dua per passage (A/B): model dilatih
di train + A lalu dinilai di B, dibandingkan dengan model yang hanya dilatih di train pada B yang sama.

Pemakaian lokal (tanpa GPU):
    python -m src.m2_trainval split          # ringkasan belahan A/B
    python -m src.m2_trainval compare <csv_train_only> <csv_train_plus_A>
        # skor kedua CSV prediksi validation pada belahan B saja
"""
import hashlib
import json
import sys

from src.data_utils import load_split


def passage_half(context, salt="m2-trainval"):
    """'A' atau 'B' dari hash md5 context: deterministik, semua soal satu passage di belahan sama."""
    h = hashlib.md5((salt + context).encode("utf-8")).hexdigest()
    return "A" if int(h, 16) % 2 == 0 else "B"


def split_validation(records):
    """(A, B): soal validation dibelah per passage."""
    a = [x for x in records if passage_half(x["context"]) == "A"]
    b = [x for x in records if passage_half(x["context"]) == "B"]
    return a, b


def save_candidates(cands, path):
    """Simpan kandidat span (`m2_qa.span_candidates`) ke JSON: kunci (start, end) -> 'start:end'."""
    out = {i: {"null": c["null"], "spans": {f"{s}:{e}": v for (s, e), v in c["spans"].items()}}
           for i, c in cands.items()}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)


def load_candidates(path):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {i: {"null": c["null"],
                "spans": {tuple(int(v) for v in k.split(":")): s for k, s in c["spans"].items()}}
            for i, c in raw.items()}


def _summary(records, name):
    imp = sum(1 for x in records if x["is_impossible"])
    print(f"{name}: {len(records)} soal, {len({x['context'] for x in records})} passage, "
          f"unanswerable {imp} ({100 * imp / len(records):.1f}%)")


def compare(csv_paths):
    from src.evaluate import evaluate, read_predictions

    _, b = split_validation(load_split("validation"))
    _summary(b, "belahan B")
    for path in csv_paths:
        print(path, evaluate(b, read_predictions(path)))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "split"
    if cmd == "split":
        a, b = split_validation(load_split("validation"))
        _summary(a, "belahan A")
        _summary(b, "belahan B")
        assert not ({x["context"] for x in a} & {x["context"] for x in b})
    elif cmd == "compare":
        compare(sys.argv[2:])
    else:
        sys.exit(f"perintah tidak dikenal: {cmd}")

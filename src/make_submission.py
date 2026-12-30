"""Buat ZIP submission Codabench dari CSV prediksi (id,answer).

Pemakaian:
    python -m src.make_submission --data data/raw/validation.jsonl \
        --pred outputs/predictions/<file>.csv --out submissions/<nama>_val.zip

Validasi sebelum menulis (berhenti jika ada yang gagal):
- header persis `id,answer`, tidak ada kolom lain, setiap baris tepat dua kolom;
- tidak ada id ganda, tidak ada id yang tidak ada di file data, semua id file data ada;
- setiap answer yang tidak kosong adalah substring persis context soalnya.
Keluaran: ZIP berisi satu file `submission.csv` di root (UTF-8, quoting CSV standar).
Hanya `id`, `question`, `context` dari file data yang dipakai, jadi aman untuk test.jsonl.
"""
import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

from src.data_utils import load_jsonl

HEADER = ["id", "answer"]
MAX_SHOW = 10


def read_prediction_rows(path):
    """Baris CSV prediksi apa adanya: (header, list baris)."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return None, []
    return rows[0], rows[1:]


def validate(records, header, rows):
    """List pesan kesalahan (kosong = lolos)."""
    errors = []
    if header != HEADER:
        errors.append(f"header harus persis {HEADER}, ditemukan {header!r}")
        return errors
    context = {x["id"]: x["context"] for x in records}
    seen = set()
    for n, row in enumerate(rows, start=2):           # nomor baris di file (1 = header)
        if len(row) != 2:
            errors.append(f"baris {n}: harus 2 kolom, ditemukan {len(row)}: {row!r}")
            continue
        id_, ans = row
        if id_ in seen:
            errors.append(f"baris {n}: id ganda {id_!r}")
        seen.add(id_)
        if id_ not in context:
            errors.append(f"baris {n}: id tidak ada di file data {id_!r}")
        elif ans and ans not in context[id_]:
            errors.append(f"baris {n}: answer bukan substring context ({id_}): {ans!r}")
    missing = [i for i in context if i not in seen]
    if missing:
        errors.append(f"{len(missing)} id file data tidak ada di prediksi, mis. {missing[:5]}")
    return errors


def write_zip(rows, out_path):
    """Tulis submission.csv (urutan baris sama dengan CSV prediksi) ke ZIP, di root."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")    # QUOTE_MINIMAL: koma/kutip di-quote
    writer.writerow(HEADER)
    writer.writerows(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("submission.csv", buf.getvalue().encode("utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="file .jsonl split (validation/test)")
    ap.add_argument("--pred", required=True, help="CSV prediksi id,answer")
    ap.add_argument("--out", required=True, help="path ZIP keluaran")
    a = ap.parse_args(argv)
    for path in (a.data, a.pred):
        if not Path(path).is_file():
            sys.exit(f"GAGAL: file tidak ditemukan: {path}")

    records = load_jsonl(a.data)
    header, rows = read_prediction_rows(a.pred)
    errors = validate(records, header, rows)
    if errors:
        print(f"GAGAL: {len(errors)} masalah")
        for e in errors[:MAX_SHOW]:
            print("  -", e)
        if len(errors) > MAX_SHOW:
            print(f"  ... dan {len(errors) - MAX_SHOW} lainnya")
        sys.exit(1)

    write_zip(rows, a.out)
    n = len(rows)
    n_empty = sum(1 for _, ans in rows if ans == "")
    print(f"OK -> {a.out}")
    print(f"baris: {n} (id di file data: {len(records)})")
    print(f"jawaban kosong: {n_empty} ({100 * n_empty / n:.2f}%) | "
          f"jawaban terisi: {n - n_empty} ({100 * (n - n_empty) / n:.2f}%)")


if __name__ == "__main__":
    main()

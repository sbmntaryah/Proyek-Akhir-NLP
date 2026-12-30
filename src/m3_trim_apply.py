"""Terapkan aturan batas jawaban R (Fase 34, `outputs/m3_trim/trim_rules.csv`, dari train saja) ke CSV prediksi test.

    python -m src.m3_trim_apply <masuk.csv> <keluar.csv>

Hanya jawaban soal >= 7 kata yang dipotong: maksimal 2 kata per sisi, minimal 1 kata tersisa (fungsi `trim` = notebook 68)."""
import sys

import pandas as pd

from src.baseline_empty import write_predictions
from src.data_utils import load_jsonl
from src.m1_spans import word_tokens

RULES = "outputs/m3_trim/trim_rules.csv"
MAXW = 2


def load_rules(path=RULES):
    r = pd.read_csv(path, keep_default_na=False, dtype=str)
    return set(r[r.sisi == "awal"].kata), set(r[r.sisi == "akhir"].kata)


def trim(ans, left, right):
    t = word_tokens(ans, 0, len(ans)) if ans else []
    if len(t) < 2:
        return ans
    i, j, dl, dr = 0, len(t) - 1, 0, 0
    while dl < MAXW and i < j and ans[t[i][0]:t[i][1]].lower() in left:
        i, dl = i + 1, dl + 1
    while dr < MAXW and j > i and ans[t[j][0]:t[j][1]].lower() in right:
        j, dr = j - 1, dr + 1
    return ans[(t[i][0] if dl else 0):(t[j][1] if dr else len(ans))]


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    left, right = load_rules()
    test = {x["id"]: x for x in load_jsonl("data/raw/test.jsonl")}
    pred = pd.read_csv(src, keep_default_na=False, dtype=str).set_index("id")["answer"].to_dict()
    new = {i: trim(a, left, right) if len(test[i]["question"].split()) >= 7 else a for i, a in pred.items()}
    write_predictions(new, dst)
    print("jawaban berubah:", sum(new[i] != pred[i] for i in pred))

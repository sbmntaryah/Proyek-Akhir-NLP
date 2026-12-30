"""Fase 50: aturan Fase 48 (`src/m3_qwen36.py`) dengan dasar file K5 Madeline.

    python -m src.m3_qwen36_k5 <m3_k5_test.csv>      (asal: branch madeline, outputs/m3_k_build/files/)"""
import sys

from src import make_submission
from src.baseline_empty import write_predictions
from src.data_utils import load_jsonl
from src.evaluate import normalize
from src.m3_qwen36 import choose
from src.m3_qwen36_build import OUT, load, others, read

if __name__ == "__main__":
    test = {x["id"]: x for x in load_jsonl("data/raw/test.jsonl")}
    k5, oa3, q = (dict(read(p)["answer"]) for p in (sys.argv[1], "outputs/m3_oa3_build/files/m3_oa3_test.csv", f"{OUT}/files/m3_oa3q36_test.csv"))
    assert set(k5) == set(test)
    new = dict(k5)
    for i, r in load("test_ge7").items():
        a = choose(k5[i], others(r), r[3])
        if normalize(a) != normalize(k5[i]):
            new[i] = a
    assert all(a in test[i]["context"] for i, a in new.items())
    beda = lambda a, b: [i for i in a if normalize(a[i]) != normalize(b[i])]
    print("K5 vs OA3", len(beda(k5, oa3)), "| baru vs K5", len(beda(new, k5)), "| baru vs Fase 48", len(beda(new, q)))
    for i in beda(new, q):
        print("  ", test[i]["question"][:75], "|", repr(q[i][:60]), "->", repr(new[i][:60]))
    write_predictions(new, f"{OUT}/files/m3_k5q36_test.csv")
    make_submission.main(["--data", "data/raw/test.jsonl", "--pred", f"{OUT}/files/m3_k5q36_test.csv", "--out", "submissions/m3_k5q36_test.zip"])

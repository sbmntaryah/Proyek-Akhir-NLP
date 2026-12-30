"""Fase 51: aturan Fase 48 dengan dua seed Qwen3.6 (bobot 1 masing-masing), dasar OA3.

    python -m src.m3_qwen36_seeds <seed1_a.csv> <seed1_b.csv> [nama_keluaran]"""
import sys

import pandas as pd

from src import make_submission
from src.baseline_empty import write_predictions
from src.data_utils import load_jsonl
from src.evaluate import normalize
from src.m3_qwen36 import sim
from src.m3_qwen36_build import OUT, load, others, read
from src.m3_selfcons import INVALID


def choose2(base, old, news):
    """Seperti `m3_qwen36.choose`, tetapi tiap seed Qwen3.6 berbobot 1; seri -> jawaban dasar."""
    ops = [a for a in old if a is not None] + [a for a, _ in news]
    val = lambda c: round(sum(sim(c, a) for a in ops), 9)
    best = max(ops[:len(ops) - len(news)] + [a for a, _ in news], key=val)
    return best if val(best) > val(base) else base


if __name__ == "__main__":
    test = {x["id"]: x for x in load_jsonl("data/raw/test.jsonl")}
    oa3, q = (dict(read(p)["answer"]) for p in ("outputs/m3_oa3_build/files/m3_oa3_test.csv", f"{OUT}/files/m3_oa3q36_test.csv"))
    s1 = pd.concat([read(p) for p in sys.argv[1:3]])
    assert s1.index.is_unique
    name = sys.argv[3] if len(sys.argv) > 3 else "m3_oa3q36s2_test"
    rt, new, same, n = load("test_ge7"), dict(q), 0, 0
    for i in s1.index:
        r = rt[i]
        if s1.at[i, "jenis"] in INVALID or r[3][1] in INVALID:
            continue
        n, same = n + 1, same + (normalize(s1.at[i, "answer"]) == normalize(r[3][0]))
        a = choose2(oa3[i], others(r), [r[3], (s1.at[i, "answer"], s1.at[i, "jenis"])])
        if normalize(a) != normalize(q[i]):
            new[i] = a
    assert set(new) == set(test) and all(a in test[i]["context"] for i, a in new.items())
    ch = [i for i in new if normalize(new[i]) != normalize(q[i])]
    print(f"seed 1 sah {n} dari {len(s1)} | jawaban sama dengan seed 0: {same}")
    print(f"beda dari Fase 48: {len(ch)} | kembali ke OA3 {sum(normalize(new[i]) == normalize(oa3[i]) for i in ch)} | "
          f"kosong->jawab {sum(not q[i] for i in ch)} | jawab->kosong {sum(not new[i] for i in ch)}")
    for i in ch:
        print("  ", test[i]["question"][:70], "|", repr(q[i][:55]), "->", repr(new[i][:55]))
    write_predictions(new, f"{OUT}/files/{name}.csv")
    make_submission.main(["--data", "data/raw/test.jsonl", "--pred", f"{OUT}/files/{name}.csv", "--out", f"submissions/{name}.zip"])

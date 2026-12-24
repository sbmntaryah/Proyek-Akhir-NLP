"""Fase 48: gabungkan suara Qwen3.6-27B thinking dengan file OA3; gerbang validation lalu file test (tanpa label test).

    python -m src.m3_qwen36_build

Aturan: `src/m3_qwen36.py` dan `reports/experiments.md`, Fase 48."""
import os
import sys

import numpy as np
import pandas as pd

from src import make_submission
from src.baseline_empty import write_predictions
from src.data_utils import load_jsonl
from src.evaluate import exact_match, f1, gold_answers, normalize
from src.m3_qwen36 import choose, sim
from src.m3_selfcons import INVALID, aggregate
from src.m3_think32 import decide
from src.paired_bootstrap import fmt, paired_bootstrap, verdict

LLM = {"14B": "outputs/m3_qwen14b/qwen3_14b", "8B": "outputs/m3_qwen8b/qwen3_8b",
       "tipe": "outputs/m3_prompts/qwen3_14b_tipe", "Q25": "outputs/m3_qwen25_14b/qwen25_14b_fs2"}
OUT = "outputs/m3_qwen36"
read = lambda p: pd.read_csv(p, keep_default_na=False, dtype=str).set_index("id")
pair = lambda d, i: (d.at[i, "answer"], d.at[i, "jenis"])


def vote4(llm):
    """Voting 4 LLM: kosong bila >= 3 dari 4 kosong, selain itu span MBR."""
    a = aggregate([(x, "persis") for x in llm])
    return "" if sum(not normalize(x) for x in llm) >= 3 else (a or aggregate([(x, "persis") for x in llm if normalize(x)]))


def load(split):
    d = [read(f"outputs/m3_qwen3_think/qwen3_14b_think_{split}_rows.csv")] + \
        [read(f"outputs/m3_selfcons/{split}_seed{s}_rows.csv") for s in (1, 2, 3, 4)]
    big = [read(f"outputs/m3_think32/{split}_rows.csv")]
    if split == "test_ge7":
        d += [read(f"outputs/m3_qwen3_think_seeds/qwen3_14b_think_seed{s}_test_ge7_rows.csv") for s in (1, 2, 3, 4)]
        big += [read("outputs/m3_qwen3_32b_arbiter/qwen3_32b_think_arbiter_test_rows.csv")] + \
            [read(f"outputs/m3_qwen3_32b_arbiter_seeds/qwen3_32b_think_arbiter_seed{s}_test_rows.csv") for s in (1, 2)]
    lm = [{**read(f"{p}_test_long_rows.csv")["answer"], **read(f"outputs/m3_vote_short/{k}_b1_78_rows.csv")["answer"]}
          if split == "test_ge7" else dict(read(f"{p}_validation_set_rows.csv")["answer"]) for k, p in LLM.items()]
    new = read(f"{OUT}/{split}_rows.csv")
    rec = {}
    for i in d[0].index:
        s, b = [pair(x, i) for x in d], [pair(x, i) for x in big if i in x.index]
        rec[i] = (s, [m[i] for m in lm], b, pair(new, i) if i in new.index else None)
    print(split, "| Qwen3.6:", new.jenis.value_counts().to_dict(), "| dipaksa", (new.dipaksa == "1").sum(), "dari", len(new))
    return rec


others = lambda r: [aggregate(r[0]), vote4(r[1]), aggregate(r[2])]


if __name__ == "__main__":
    val = {x["id"]: x for x in load_jsonl("data/raw/validation.jsonl")}
    rv = load("validation_set")
    ids = [i for i in rv if rv[i][3]]
    sc = lambda i, a: 50 * (max(exact_match(a, g) for g in gold_answers(val[i])) + max(f1(a, g) for g in gold_answers(val[i])))
    base = {i: decide(rv[i][0], rv[i][1], rv[i][2][0] if rv[i][2] else None) or "" for i in rv}
    V = {"dasar C (Fase 40)": base, "aturan Fase 48": {i: choose(base[i], others(rv[i]), rv[i][3]) for i in rv},
         "Qwen3.6 sendiri": {i: rv[i][3][0] for i in ids}, "14B seed 0": {i: rv[i][0][0][0] for i in rv},
         "32B": {i: rv[i][2][0][0] if rv[i][2] else base[i] for i in rv}}
    ok = [i for i in ids if val[i]["answers"]]
    for k, p in V.items():
        full = f"440 baris {np.mean([sc(i, p[i]) for i in rv]):.2f} | " if len(p) == len(rv) else ""
        print(f"{k:18s} {full}{len(ids)} soal belum bulat {np.mean([sc(i, p[i]) for i in ids]):.2f} | berjawaban "
              f"{np.mean([sc(i, p[i]) for i in ok]):.2f} | kosong {100 * np.mean([not p[i] for i in ids]):.1f}%")
    a, b = (np.array([sc(i, V[k][i]) for i in rv]) for k in ("aturan Fase 48", "dasar C (Fase 40)"))
    r = paired_bootstrap(a, b)
    print("Fase 48 vs C:", fmt(r), verdict(r, 0.5), "| naik", (a > b).sum(), "turun", (a < b).sum())

    test = {x["id"]: x for x in load_jsonl("data/raw/test.jsonl")}
    oa3 = dict(read("outputs/m3_oa3_build/files/m3_oa3_test.csv")["answer"])
    rt, new = load("test_ge7"), dict(oa3)
    for i, r in rt.items():
        new[i] = choose(oa3[i], others(r), r[3])
    ch = [i for i in oa3 if normalize(new[i]) != normalize(oa3[i])]
    new = {i: new[i] if i in set(ch) else oa3[i] for i in oa3}
    assert all(a in test[i]["context"] for i, a in new.items())
    print(f"test: berubah dari OA3 {len(ch)} | kosong->jawab {sum(not oa3[i] for i in ch)} | jawab->kosong {sum(not new[i] for i in ch)}"
          f" | tanpa irisan kata {sum(bool(oa3[i] and new[i]) and sim(oa3[i], new[i]) == 0 for i in ch)}")
    os.makedirs(f"{OUT}/files", exist_ok=True)
    pd.DataFrame([{"id": i, "soal": test[i]["question"], "oa3": oa3[i], "baru": new[i], "qwen36": rt[i][3][0]} for i in ch]).to_csv(
        f"{OUT}/files/perubahan.csv", index=False)
    if a.mean() < b.mean():
        sys.exit("GERBANG GAGAL: validation di bawah dasar, file test tidak dibuat")
    write_predictions(new, f"{OUT}/files/m3_oa3q36_test.csv")
    make_submission.main(["--data", "data/raw/test.jsonl", "--pred", f"{OUT}/files/m3_oa3q36_test.csv", "--out", "submissions/m3_oa3q36_test.zip"])

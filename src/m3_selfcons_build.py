"""Fase 39: gabungkan 5 sampel Qwen3-14B thinking, nilai varian A dan B di validation (440 baris), bangun satu file test.

    python -m src.m3_selfcons_build [folder keluaran Fase 37, bawaan outputs/m3_qwen3_think]

Aturan: `reports/experiments.md`, Fase 39. Tanpa label test."""
import sys

import numpy as np
import pandas as pd

from src import make_submission
from src.baseline_empty import write_predictions
from src.data_utils import load_jsonl
from src.evaluate import exact_match, f1, gold_answers, normalize
from src.m3_selfcons import aggregate
from src.paired_bootstrap import fmt, paired_bootstrap, verdict

THINK0 = sys.argv[1] if len(sys.argv) > 1 else "outputs/m3_qwen3_think"
SC = "outputs/m3_selfcons"
LLM = {"14B": "outputs/m3_qwen14b/qwen3_14b", "8B": "outputs/m3_qwen8b/qwen3_8b",
       "tipe": "outputs/m3_prompts/qwen3_14b_tipe", "Q25": "outputs/m3_qwen25_14b/qwen25_14b_fs2"}


def read(path):
    return pd.read_csv(path, keep_default_na=False, dtype=str).set_index("id")


def samples(split):
    d = [read(f"{THINK0}/qwen3_14b_think_{split}_rows.csv")] + [read(f"{SC}/{split}_seed{s}_rows.csv") for s in (1, 2, 3, 4)]
    ids = list(d[0].index)
    assert all(x.index.is_unique and set(x.index) == set(ids) for x in d)
    return ids, {i: [(x.at[i, "answer"], x.at[i, "jenis"]) for x in d] for i in ids}


val = {x["id"]: x for x in load_jsonl("data/raw/validation.jsonl")}
test = {x["id"]: x for x in load_jsonl("data/raw/test.jsonl")}
vi, vs = samples("validation_set")
ti, ts = samples("test_ge7")
assert len(vi) == 440 and len(ti) == 1253 and all(len(test[i]["question"].split()) >= 7 for i in ti)
lv = {k: read(f"{p}_validation_set_rows.csv")["answer"].to_dict() for k, p in LLM.items()}
lt = {k: {**read(f"{p}_test_long_rows.csv")["answer"].to_dict(),
          **read(f"outputs/m3_vote_short/{k}_b1_78_rows.csv")["answer"].to_dict()} for k, p in LLM.items()}
base = read(f"{THINK0}/files/m3_think14b_q7_test.csv")["answer"].to_dict()
assert set(base) == set(test)


def sc(i, a):
    g = gold_answers(val[i])
    return 50 * (max(exact_match(a, x) for x in g) + max(f1(a, x) for x in g))


V = {f"seed {s}": {i: vs[i][s][0] for i in vi} for s in range(5)}
V["A"] = {i: aggregate(vs[i]) or "" for i in vi}
V["B"] = {i: aggregate(vs[i], [lv[k][i] for k in LLM]) or "" for i in vi}
P = {k: np.array([sc(i, p[i]) for i in vi]) for k, p in V.items()}
ans = np.array([bool(val[i]["answers"]) for i in vi])
print("validation 440 | semua / berjawaban / tak terjawab / kosong %")
for k, p in P.items():
    print(f"  {k:7s} {p.mean():.2f} / {p[ans].mean():.2f} / {p[~ans].mean():.2f} / {100 * np.mean([not V[k][i] for i in vi]):.1f}")
for a, b in (("A", "seed 0"), ("B", "seed 0"), ("B", "A")):
    r = paired_bootstrap(P[a], P[b])
    print(f"  {a} vs {b}: {fmt(r)} {verdict(r, 0.5)}")
e = np.array([sum(not normalize(a) for a, _ in ts[i]) for i in ti])
print("test: jumlah sampel kosong (0-5) per soal:", np.bincount(e, minlength=6).tolist())

T = {}
for name, extra in (("A", False), ("B", True)):
    p = dict(base)
    for i in ti:
        r = aggregate(ts[i], [lt[k][i] for k in LLM] if extra else ())
        if r is not None:
            p[i] = r
    T[name] = p
    ch = [i for i in base if normalize(p[i]) != normalize(base[i])]
    print(f"test {name}: berubah dari 81,28: {len(ch)} | kosong->jawab {sum(not normalize(base[i]) for i in ch)} | "
          f"jawab->kosong {sum(not normalize(p[i]) for i in ch)} | kosong total {sum(not a for a in p.values())}")

best = "B" if P["B"].mean() > P["A"].mean() else "A"
if P[best].mean() <= P["seed 0"].mean():
    sys.exit("tidak di atas satu sampel: file test tidak dibuat")
name = f"m3_selfcons{best}_test"
write_predictions(T[best], f"{SC}/files/{name}.csv")
print("dipilih:", best)
make_submission.main(["--data", "data/raw/test.jsonl", "--pred", f"{SC}/files/{name}.csv", "--out", f"submissions/{name}.zip"])

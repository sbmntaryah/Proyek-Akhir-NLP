"""Fase 40: gabungkan Qwen3-32B thinking (soal yang diperdebatkan) dengan Fase 39, nilai di validation, bangun file test.

    python -m src.m3_think32_build

Aturan: `src/m3_think32.py` dan `reports/experiments.md`, Fase 40. Versi trim (aturan R) juga ditulis; pemakaiannya
bergantung pada skor test `m3_selfconsB_trim_test`. Tanpa label test."""
import sys

import numpy as np
import pandas as pd

from src import make_submission
from src.baseline_empty import write_predictions
from src.data_utils import load_jsonl
from src.evaluate import exact_match, f1, gold_answers, normalize
from src.m3_selfcons import aggregate
from src.m3_think32 import decide, disputed
from src.m3_trim_apply import load_rules, trim
from src.paired_bootstrap import fmt, paired_bootstrap, verdict

LLM = {"14B": "outputs/m3_qwen14b/qwen3_14b", "8B": "outputs/m3_qwen8b/qwen3_8b",
       "tipe": "outputs/m3_prompts/qwen3_14b_tipe", "Q25": "outputs/m3_qwen25_14b/qwen25_14b_fs2"}
OUT = "outputs/m3_think32"


def read(path):
    return pd.read_csv(path, keep_default_na=False, dtype=str).set_index("id")


def load(split):
    d = [read(f"outputs/m3_qwen3_think/qwen3_14b_think_{split}_rows.csv")] + \
        [read(f"outputs/m3_selfcons/{split}_seed{s}_rows.csv") for s in (1, 2, 3, 4)]
    lm = []
    for k, p in LLM.items():
        if split == "test_ge7":
            lm.append({**read(f"{p}_test_long_rows.csv")["answer"], **read(f"outputs/m3_vote_short/{k}_b1_78_rows.csv")["answer"]})
        else:
            lm.append(dict(read(f"{p}_validation_set_rows.csv")["answer"]))
    b = read(f"{OUT}/{split}_rows.csv")
    big = {i: (b.at[i, "answer"], b.at[i, "jenis"]) for i in b.index}
    rec = {i: ([(x.at[i, "answer"], x.at[i, "jenis"]) for x in d], [m[i] for m in lm], big.get(i)) for i in d[0].index}
    assert all((r[2] is not None) == disputed(r[0], r[1]) for r in rec.values()), "cakupan 32B tidak sama dengan soal yang diperdebatkan"
    print(split, "| 32B:", b.jenis.value_counts().to_dict())
    return rec


left, right = load_rules()
val = {x["id"]: x for x in load_jsonl("data/raw/validation.jsonl")}
test = {x["id"]: x for x in load_jsonl("data/raw/test.jsonl")}
rv, rt = load("validation_set"), load("test_ge7")
ids = list(rv)


def sc(i, a):
    g = gold_answers(val[i])
    return 50 * (max(exact_match(a, x) for x in g) + max(f1(a, x) for x in g))


V = {"B (Fase 39)": {i: aggregate(*rv[i][:2]) or "" for i in ids}, "C (B + 32B)": {i: decide(*rv[i]) or "" for i in ids}}
for k in list(V):
    V[k + " + R"] = {i: trim(a, left, right) for i, a in V[k].items()}
P = {k: np.array([sc(i, p[i]) for i in ids]) for k, p in V.items()}
ans = np.array([bool(val[i]["answers"]) for i in ids])
print("validation 440 | semua / berjawaban / tak terjawab / kosong %")
for k, p in P.items():
    print(f"  {k:16s} {p.mean():.2f} / {p[ans].mean():.2f} / {p[~ans].mean():.2f} / {100 * np.mean([not V[k][i] for i in ids]):.1f}")
sub = [i for i in ids if rv[i][2]]
for k, q in (("32B sendiri", {i: rv[i][2][0] for i in sub}), ("14B seed 0", {i: rv[i][0][0][0] for i in sub}), ("B", V["B (Fase 39)"])):
    print(f"  245 soal diperdebatkan, {k}: {np.mean([sc(i, q[i]) for i in sub]):.2f}")
for a, b in (("C (B + 32B)", "B (Fase 39)"), ("C (B + 32B) + R", "B (Fase 39) + R")):
    r = paired_bootstrap(P[a], P[b])
    print(f"  {a} vs {b}: {fmt(r)} {verdict(r, 0.5)} | naik {(P[a] > P[b]).sum()} turun {(P[a] < P[b]).sum()}")

base = dict(read("outputs/m3_selfcons/files/m3_selfconsB_test.csv")["answer"])
C = dict(base)
for i, r in rt.items():
    a = decide(*r)
    if a is not None:
        C[i] = a
ch = [i for i in base if normalize(C[i]) != normalize(base[i])]
print(f"test C: berubah dari 82,40: {len(ch)} | kosong->jawab {sum(not normalize(base[i]) for i in ch)} | "
      f"jawab->kosong {sum(not normalize(C[i]) for i in ch)} | kosong total {sum(not a for a in C.values())}")
if P["C (B + 32B)"].mean() < P["B (Fase 39)"].mean():
    sys.exit("GERBANG GAGAL: validation di bawah B, file test tidak dibuat")
CR = {i: trim(a, left, right) if len(test[i]["question"].split()) >= 7 else a for i, a in C.items()}
for name, p in (("m3_think32_test", C), ("m3_think32_trim_test", CR)):
    write_predictions(p, f"{OUT}/files/{name}.csv")
    make_submission.main(["--data", "data/raw/test.jsonl", "--pred", f"{OUT}/files/{name}.csv", "--out", f"submissions/{name}.zip"])

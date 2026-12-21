"""Analisis kesalahan prediksi M2 (atau model apa pun) dari CSV `id,answer`.

Pemakaian:
    python -m src.m2_errors data/raw/validation.jsonl outputs/predictions/m2_large_validation_thr0.csv \
        --compare outputs/predictions/m2_validation_thr0.csv --examples 3

Kategori per soal:
- benar                      : EM = 1 (termasuk unanswerable yang dikosongkan);
- unans_dijawab              : soal unanswerable tetapi model memberi jawaban;
- ans_dikosongkan            : soal answerable tetapi model mengosongkan;
- ans_terlalu_panjang        : jawaban memuat seluruh token gold ditambah token lain;
- ans_terlalu_pendek         : seluruh token jawaban ada di gold, tetapi kurang lengkap;
- ans_beririsan_lain         : sebagian token sama (F1 > 0), bukan dua kasus di atas;
- ans_salah_total            : tidak ada token yang sama dengan gold (F1 = 0).
Gold pembanding = alias dengan F1 tertinggi. Dengan --compare: tabel kesepakatan dua model
(berguna untuk menilai potensi ensemble).
"""
import argparse
import collections
import random

import pandas as pd

from src.data_utils import load_jsonl, question_word
from src.evaluate import exact_match, f1, gold_answers, normalize, read_predictions

ORDER = ["benar", "unans_dijawab", "ans_dikosongkan", "ans_terlalu_panjang",
         "ans_terlalu_pendek", "ans_beririsan_lain", "ans_salah_total"]


def categorize(pred, golds, impossible):
    if max(exact_match(pred, g) for g in golds) == 1.0:
        return "benar"
    if impossible:
        return "unans_dijawab"
    if pred == "":
        return "ans_dikosongkan"
    gold = max(golds, key=lambda g: f1(pred, g))
    if f1(pred, gold) == 0.0:
        return "ans_salah_total"
    p = collections.Counter(normalize(pred).split())
    g = collections.Counter(normalize(gold).split())
    if not (g - p):
        return "ans_terlalu_panjang"
    if not (p - g):
        return "ans_terlalu_pendek"
    return "ans_beririsan_lain"


def table(records, preds):
    rows = []
    for x in records:
        golds = gold_answers(x)
        pred = preds.get(x["id"], "")
        impossible = golds == [""]
        rows.append({
            "id": x["id"], "question": x["question"], "pred": pred, "gold": golds[0],
            "impossible": impossible, "qword": question_word(x["question"]),
            "gold_len": len(normalize(golds[0]).split()),
            "em": max(exact_match(pred, g) for g in golds),
            "f1": max(f1(pred, g) for g in golds),
            "kategori": categorize(pred, golds, impossible),
        })
    return pd.DataFrame(rows)


def report(df, n_examples, seed):
    n = len(df)
    print(f"== Kategori (n = {n})")
    counts = df["kategori"].value_counts().reindex(ORDER, fill_value=0)
    print(pd.DataFrame({"soal": counts, "persen": (100 * counts / n).round(2)}).to_string())

    print("\n== Per kata tanya (EM/F1 %, hanya kata tanya dengan >= 30 soal)")
    g = df.groupby("qword").agg(soal=("em", "size"), unans_pct=("impossible", "mean"),
                                EM=("em", "mean"), F1=("f1", "mean"))
    g = g[g["soal"] >= 30].sort_values("soal", ascending=False)
    g[["unans_pct", "EM", "F1"]] = (100 * g[["unans_pct", "EM", "F1"]]).round(2)
    print(g.to_string())

    print("\n== Answerable per panjang jawaban gold (token)")
    ans = df[~df["impossible"]].copy()
    ans["panjang"] = pd.cut(ans["gold_len"], [0, 1, 3, 6, 10, 1000],
                            labels=["1", "2-3", "4-6", "7-10", ">10"])
    g = ans.groupby("panjang", observed=False).agg(soal=("em", "size"), EM=("em", "mean"),
                                                   F1=("f1", "mean"),
                                                   dikosongkan=("pred", lambda s: (s == "").mean()))
    g[["EM", "F1", "dikosongkan"]] = (100 * g[["EM", "F1", "dikosongkan"]]).round(2)
    print(g.to_string())

    if n_examples:
        rng = random.Random(seed)
        print(f"\n== Contoh (random seed {seed})")
        for cat in ORDER[1:]:
            sub = df[df["kategori"] == cat]
            if sub.empty:
                continue
            print(f"\n-- {cat}")
            for i in rng.sample(range(len(sub)), min(n_examples, len(sub))):
                r = sub.iloc[i]
                print(f"  Q: {r['question']}\n     pred: {r['pred']!r} | gold: {r['gold']!r}")


def compare(df_a, df_b, name_a, name_b):
    m = df_a[["id", "em", "impossible"]].merge(df_b[["id", "em"]], on="id", suffixes=("_a", "_b"))
    a, b = m["em_a"] == 1, m["em_b"] == 1
    n = len(m)
    rows = {
        "keduanya benar": (a & b).sum(),
        f"hanya {name_a} benar": (a & ~b).sum(),
        f"hanya {name_b} benar": (~a & b).sum(),
        "keduanya salah": (~a & ~b).sum(),
    }
    print(f"\n== Kesepakatan EM: {name_a} vs {name_b} (n = {n})")
    for k, v in rows.items():
        print(f"  {k:<28} {v:5d} ({100 * v / n:.2f}%)")
    print(f"  batas atas 'pilih yang benar' (oracle, bukan skor nyata): EM {100 * (a | b).mean():.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("pred")
    ap.add_argument("--compare", help="CSV prediksi model kedua")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    records = load_jsonl(a.data)
    df = table(records, read_predictions(a.pred))
    report(df, a.examples, a.seed)
    if a.compare:
        compare(df, table(records, read_predictions(a.compare)), "utama", "pembanding")


if __name__ == "__main__":
    main()

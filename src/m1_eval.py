"""M1: evaluasi ranker per soal (EM, F1, hit@k, kategori kesalahan top-1).

Kategori top-1 memakai offset karakter prediksi vs gold di context asli:
exact | di_dalam_gold | memuat_gold | tumpang_tindih | kalimat_gold | kalimat_lain |
tanpa_kandidat | unanswerable (soal tanpa gold; kategori tidak berlaku).
"""
import numpy as np
import pandas as pd

from src.data_utils import question_word
from src.evaluate import exact_match, f1, gold_answers
from src.m1_ranker import candidate_table
from src.m1_retrieval import sentence_of, sentence_spans

RELASI = ["di_dalam_gold", "memuat_gold", "tumpang_tindih"]


def span_text(x, cand):
    """Teks jawaban yang dikeluarkan: potongan asli context[start:end].

    `cand["text"]` (dipakai untuk label dan fitur) sudah dibersihkan dari sitasi [n] sehingga
    bisa bukan substring context; jawaban submission wajib substring persis.
    """
    return x["context"][cand["start"]:cand["end"]]


def top1_category(x, cand):
    """Kategori prediksi top-1 `cand` (dict dari candidate_spans) untuk soal answerable `x`."""
    if max(exact_match(span_text(x, cand), g) for g in gold_answers(x)):
        return "exact"
    gold_spans = [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in x["answers"]]
    rel = set()
    for gs, ge in gold_spans:
        if cand["start"] >= gs and cand["end"] <= ge:
            rel.add("di_dalam_gold")
        elif cand["start"] <= gs and cand["end"] >= ge:
            rel.add("memuat_gold")
        elif cand["start"] < ge and gs < cand["end"]:
            rel.add("tumpang_tindih")
    kat = next((r for r in RELASI if r in rel), None)
    if kat:
        return kat
    spans = sentence_spans(x["context"])
    gold_sent = {sentence_of(spans, gs) for gs, _ in gold_spans}
    return "kalimat_gold" if cand["sent_idx"] in gold_sent else "kalimat_lain"


def evaluate_models(models, records, retriever, k=3, top_n=5, log_every=200):
    """Skor tiap model (dict nama -> model) pada `records`; satu baris per (model, soal).

    Kolom: model, id, kata_tanya, pred, pred_words, gold, gold_words, score (probabilitas
    kandidat top-1), EM, F1, hit@3, hit@5, kategori. Fitur dihitung sekali per soal.
    """
    rows = []
    for n, x in enumerate(records, 1):
        cands, X = candidate_table(x, retriever, k=k)
        golds = gold_answers(x)
        a0 = x["answers"][0]["text"] if x["answers"] else ""
        base = {"id": x["id"], "kata_tanya": question_word(x["question"]),
                "gold": a0, "gold_words": len(a0.split())}
        for name, m in models.items():
            if cands:
                s = m.predict_proba(X)[:, 1]
                order = np.argsort(-s, kind="stable")[:top_n]
                top = [cands[i] for i in order]
                score = float(s[order[0]])
            else:
                top, score = [], 0.0
            pred = span_text(x, top[0]) if top else ""
            if x["is_impossible"]:
                kat = "unanswerable"
            elif not top:
                kat = "tanpa_kandidat"
            else:
                kat = top1_category(x, top[0])
            rows.append({
                **base, "model": name, "pred": pred, "pred_words": len(pred.split()),
                "score": score,
                "EM": max(exact_match(pred, g) for g in golds),
                "F1": max(f1(pred, g) for g in golds),
                "hit@3": any(exact_match(span_text(x, c), g) for c in top[:3] for g in golds),
                "hit@5": any(exact_match(span_text(x, c), g) for c in top[:5] for g in golds),
                "kategori": kat,
            })
        if log_every and n % log_every == 0:
            print(n, "/", len(records), flush=True)
    return pd.DataFrame(rows)

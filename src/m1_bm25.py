"""M1 eksperimen alternatif: BM25 retrieval + aturan pemilihan span.

Pipeline tradisional mandiri yang tidak memakai model neural atau ranker terlatih.
BM25 mengambil tiga kalimat; kandidat span dinilai dengan overlap kata, kecocokan
tipe jawaban, panjang, dan peringkat kalimat. Jalankan `python -m src.m1_bm25`.
"""
import csv
import json
import math
import re
import sys
import argparse
import collections
import string
import unicodedata
from collections import Counter
from pathlib import Path

from src.m1_spans import candidate_spans, word_tokens

_YEAR = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_MONTHS = re.compile(r"\b(?:januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\b", re.I)
_QWORDS = {"apa", "apakah", "siapa", "siapakah", "kapan", "kapankah", "di", "mana", "dimana", "dimanakah", "ke", "dari", "mengapa", "kenapa", "bagaimana", "berapa", "berapakah", "manakah"}
_TOKEN = re.compile(r"\w+")


def tokens(text):
    return [t.lower() for t in _TOKEN.findall(text)]


def question_word(question):
    for q in ("di mana", "dari mana", "ke mana", "mengapa", "kenapa", "bagaimana", "berapa", "kapan", "siapa", "apa", "mana"):
        if re.search(r"\b" + q + r"\b", question.lower()):
            return "mengapa" if q == "kenapa" else q
    return "lainnya"


def load_split(name):
    with open(Path("data/raw") / (name + ".jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sentence_spans(context):
    boundary = re.compile(r"(?<=[.!?])((?:\[\d+\])*)\s+")
    spans, pos = [], len(context) - len(context.lstrip())
    for m in boundary.finditer(context):
        if m.end(1) > pos:
            spans.append((pos, m.end(1)))
        pos = m.end()
    end = len(context.rstrip())
    if end > pos:
        spans.append((pos, end))
    return spans


def normalize(text):
    text = text.casefold()
    return " ".join("".join(" " if ch in string.punctuation or unicodedata.category(ch).startswith("P") else ch for ch in text).split())


def evaluate(records, preds):
    em = f1 = 0.0
    for x in records:
        p = normalize(preds.get(x["id"], ""))
        golds = [normalize(a["text"]) for a in x.get("answers", [])] or [""]
        vals = []
        for g in golds:
            if not p or not g:
                vals.append((float(p == g), float(p == g)))
            else:
                pc, gc = collections.Counter(p.split()), collections.Counter(g.split())
                same = sum((pc & gc).values())
                vals.append((float(p == g), 2 * same / (len(p.split()) + len(g.split())) if same else 0.0))
        em += max(v[0] for v in vals)
        f1 += max(v[1] for v in vals)
    n = len(records)
    em, f1 = round(100 * em / n, 2), round(100 * f1 / n, 2)
    return {"EM": em, "F1": f1, "score": round((em + f1) / 2, 2), "n": n}


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        docs = [tokens(t) for t in corpus]
        self.n = len(docs)
        self.avgdl = sum(map(len, docs)) / max(self.n, 1)
        self.k1, self.b = k1, b
        self.df = Counter(term for doc in docs for term in set(doc))
        self.docs = [(Counter(doc), len(doc)) for doc in docs]

    def score(self, query, doc):
        counts, length = doc
        score = 0.0
        for term in set(query):
            tf = counts.get(term, 0)
            if not tf:
                continue
            idf = math.log(1 + (self.n - self.df.get(term, 0) + 0.5) / (self.df.get(term, 0) + 0.5))
            denom = tf + self.k1 * (1 - self.b + self.b * length / max(self.avgdl, 1))
            score += idf * tf * (self.k1 + 1) / denom
        return score

    def rank(self, question, context, k=3):
        spans = sentence_spans(context)
        q = [t for t in tokens(question) if t not in _QWORDS]
        scored = []
        for idx, (start, end) in enumerate(spans):
            text = context[start:end]
            scored.append((self.score(q, (Counter(tokens(text)), len(tokens(text)))), idx, start, end, text))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"idx": i, "start": s, "end": e, "text": t, "score": v}
                for v, i, s, e, t in scored[:k]]


def _candidate_score(question, cand, ranker="overlap", context_words=None):
    q = set(tokens(question)) - _QWORDS
    ct = tokens(cand["text"])
    overlap = sum(t in q for t in set(ct)) / max(len(q), 1)
    precision = sum(t in q for t in set(ct)) / max(len(set(ct)), 1)
    text = cand["text"]
    qw = question_word(question)
    type_bonus = 0.0
    numeric = bool(re.search(r"\d", text))
    if qw == "kapan" and (_YEAR.search(text) or _MONTHS.search(text)):
        type_bonus = 1.0
    elif qw == "berapa" and numeric:
        type_bonus = 0.8
    elif qw == "siapa" and text[:1].isupper():
        type_bonus = 0.3
    elif qw in {"apa", "mana", "di mana"} and text[:1].isupper():
        type_bonus = 0.15
    # Penalti panjang ringan menjaga jawaban berupa frasa pendek.
    score = 2.0 * overlap + 0.7 * precision + type_bonus - 0.025 * cand["n_words"] - 0.06 * (cand["sent_rank"] - 1)
    if ranker == "near" and context_words is not None:
        sent_toks, sent_words = context_words[cand["sent_idx"]]
        i, j = cand["tok_start"], cand["tok_end"]
        nearby = set().union(*sent_words[max(0, i - 5):i], *sent_words[j + 1:j + 6])
        outside = [p for p, words in enumerate(sent_words) if words & q and (p < i or p > j)]
        distance = min((i - p if p < i else p - j for p in outside), default=12)
        score += 0.9 * len(q & nearby) / max(len(q), 1) + 0.4 * max(0.0, 1.0 - distance / 12)
    return score


def predict_one(model, record, k=3, ranker="overlap"):
    hits = model.rank(record["question"], record["context"], k)
    cands = candidate_spans(record["context"], hits)
    if not cands:
        return "", 0.0, hits[0]["score"] if hits else 0.0
    context_words = None
    if ranker == "near":
        context_words = {}
        for h in hits:
            spans = word_tokens(record["context"], h["start"], h["end"])
            context_words[h["idx"]] = (spans, [set(tokens(record["context"][s:e])) for s, e in spans])
    best = max(cands, key=lambda c: _candidate_score(record["question"], c, ranker, context_words))
    return (record["context"][best["start"]:best["end"]],
            _candidate_score(record["question"], best, ranker, context_words), hits[0]["score"] if hits else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--gate", choices=("span", "bm25"), default="span")
    ap.add_argument("--ranker", choices=("overlap", "near"), default="overlap")
    args = ap.parse_args()
    train = load_split("train")
    valid = load_split("validation")
    corpus = []
    for context in dict.fromkeys(x["context"] for x in train):
        corpus.extend(context[s:e] for s, e in sentence_spans(context))
    model = BM25(corpus)
    hits_at_3 = covered = 0
    for x in valid:
        if x.get("is_impossible") or not x.get("answers"):
            continue
        spans = sentence_spans(x["context"])
        gold_sentences = {i for i, (start, end) in enumerate(spans)
                          if any(start <= a["answer_start"] < end for a in x["answers"])}
        if not gold_sentences:
            continue
        covered += 1
        retrieved = {h["idx"] for h in model.rank(x["question"], x["context"], k=args.k)}
        hits_at_3 += bool(gold_sentences & retrieved)
    raw = [(x["id"], *predict_one(model, x, k=args.k, ranker=args.ranker)) for x in valid]
    # Threshold dipilih di validation mengikuti praktik M1 lama; hasil tunning bersifat optimistis.
    gate_scores = [row[2] if args.gate == "span" else row[3] for row in raw]
    thresholds = sorted({-0.01, *gate_scores})
    best = None
    for threshold in thresholds:
        pred = {qid: row[1] if gate_score > threshold else ""
                for row, gate_score in zip(raw, gate_scores) for qid in [row[0]]}
        metrics = evaluate(valid, pred)
        if best is None or metrics["score"] > best[0]["score"]:
            best = (metrics, threshold, pred)
    out = Path(f"outputs/predictions/m1_bm25_top{args.k}_{args.ranker}_{args.gate}gate_validation.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        writer.writerows(best[2].items())
    print({**best[0], "ranker": args.ranker, "gate": args.gate, "threshold": best[1], f"sentence_recall@{args.k}": round(100 * hits_at_3 / max(covered, 1), 2),
           "output": str(out)})


if __name__ == "__main__":
    main()

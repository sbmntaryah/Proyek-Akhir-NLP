"""M1 perbaikan: negatif sulit saat melatih ranker + tuning hiperparameter HGB.

Masalah yang dituju (lihat reports/experiments.md, entri 2026-12-01 dan 2026-12-02): top-1 ranker
HGB hanya benar 18,95% di soal answerable validation; 25,7% kesalahan adalah batas span meleset dan
23,6% salah pilih kandidat di kalimat gold. Negatif latih lama diambil acak (50 per soal), sehingga
ranker jarang melihat kandidat yang hampir benar.

Strategi negatif (`neg`):
- "random": n_neg negatif acak per soal (sama dengan m1_dataset, pembanding);
- "hard": semua negatif yang beririsan dengan span gold + hingga `n_sent` negatif lain di kalimat gold
  + n_neg negatif acak dari sisanya. Soal unanswerable: n_neg negatif acak (tidak ada gold).

Tuning tanpa menyentuh validation: passage train dibelah 80/20 (hash md5 context). Model dilatih di
80%, dipilih dengan EM top-1 pada soal answerable 20% (dev). Model final dilatih ulang di seluruh train
dengan konfigurasi terpilih, lalu validation dinilai sekali.

Pemakaian:
    python -m src.m1_hard tables            # cache tabel kandidat lengkap dev + validation (lama)
    python -m src.m1_hard tune              # bandingkan strategi negatif + grid HGB di dev
    python -m src.m1_hard final <config>    # latih di seluruh train, nilai validation, tulis CSV
Cache di data/processed/ (tidak di-commit).
"""
import hashlib
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils import load_split
from src.evaluate import exact_match, f1, gold_answers
from src.m1_features import candidate_features
from src.m1_labels import gold_norm_set, is_gold
from src.m1_ranker import CAT_FEATURES, FEATURES, NUM_FEATURES
from src.m1_retrieval import SentenceRetriever, sentence_of, sentence_spans
from src.m1_spans import candidate_spans

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
K = 3


def is_dev(context, salt="m1-dev"):
    """True untuk ~20% passage train (dev tuning), deterministik per passage."""
    return int(hashlib.md5((salt + context).encode("utf-8")).hexdigest(), 16) % 5 == 0


def _gold_info(x):
    spans = [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in x["answers"]]
    sents = sentence_spans(x["context"])
    return spans, {sentence_of(sents, s) for s, _ in spans}


def question_rows(x, retriever, neg="random", n_neg=50, n_sent=30, rng=None, keep_all=False):
    """Baris (kandidat + fitur + label) untuk satu soal. keep_all=True: semua kandidat (evaluasi)."""
    hits = retriever.rank(x["question"], x["context"], k=K)
    cands = candidate_spans(x["context"], hits)
    gold = gold_norm_set(x)
    labels = [int(is_gold(c, gold)) for c in cands]
    if keep_all:
        keep = list(range(len(cands)))
    else:
        pos = [i for i, y in enumerate(labels) if y]
        negs = [i for i, y in enumerate(labels) if not y]
        chosen = []
        if neg == "hard" and x["answers"]:
            spans, gold_sents = _gold_info(x)
            overlap = [i for i in negs
                       if any(cands[i]["start"] < ge and gs < cands[i]["end"] for gs, ge in spans)]
            ov = set(overlap)
            in_sent = [i for i in negs if i not in ov and cands[i]["sent_idx"] in gold_sents]
            chosen = overlap + (rng.sample(in_sent, n_sent) if len(in_sent) > n_sent else in_sent)
        rest = [i for i in negs if i not in set(chosen)]
        chosen += rng.sample(rest, n_neg) if len(rest) > n_neg else rest
        keep = sorted(pos + chosen)
    feats = candidate_features(x["question"], x["context"], hits, [cands[i] for i in keep])
    return [{"qid": x["id"], "is_impossible": x["is_impossible"], "label": labels[i],
             "start": cands[i]["start"], "end": cands[i]["end"], **f}
            for i, f in zip(keep, feats)]


def build(records, retriever, log_every=1000, **kw):
    rng = random.Random(0)
    rows = []
    t0 = time.time()
    for n, x in enumerate(records, 1):
        rows.extend(question_rows(x, retriever, rng=rng, **kw))
        if log_every and n % log_every == 0:
            print(f"  {n}/{len(records)} soal, {len(rows)} baris, {time.time() - t0:.0f} detik",
                  flush=True)
    return pd.DataFrame(rows)


def make_hgb(seed=0, **params):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
        ("num", "passthrough", NUM_FEATURES),
    ])
    clf = HistGradientBoostingClassifier(categorical_features=list(range(len(CAT_FEATURES))),
                                         random_state=seed, **params)
    return Pipeline([("pre", pre), ("clf", clf)])


def top1(model, table):
    """DataFrame satu baris per soal: qid, start, end, score (kandidat skor tertinggi)."""
    t = table[["qid", "start", "end"]].copy()
    t["score"] = model.predict_proba(table[FEATURES])[:, 1]
    idx = t.groupby("qid", sort=False)["score"].idxmax()     # seri: indeks pertama (stabil)
    return t.loc[idx].set_index("qid")


def answerable_em(records, best):
    """EM/F1 top-1 pada soal answerable saja (tanpa keputusan no-answer)."""
    em = f = 0.0
    n = 0
    for x in records:
        if not x["answers"]:
            continue
        n += 1
        if x["id"] in best.index:
            r = best.loc[x["id"]]
            pred = x["context"][int(r["start"]):int(r["end"])]
            em += max(exact_match(pred, g) for g in gold_answers(x))
            f += max(f1(pred, g) for g in gold_answers(x))
    return 100 * em / n, 100 * f / n


def to_info(records, best):
    """Format info M2 (text, diff) supaya threshold dituning dengan fungsi m2_qa.

    diff = skor top-1 (probabilitas HGB); soal tanpa kandidat -> diff -inf."""
    info = {}
    for x in records:
        if x["id"] in best.index:
            r = best.loc[x["id"]]
            info[x["id"]] = {"text": x["context"][int(r["start"]):int(r["end"])],
                             "diff": float(r["score"])}
        else:
            info[x["id"]] = {"text": "", "diff": -np.inf}
    return info


# ---------------------------------------------------------------- perintah

def _retriever(train):
    return SentenceRetriever().fit([x["context"] for x in train])      # IDF dari train (sama M1)


def _split(train):
    fit = [x for x in train if not is_dev(x["context"])]
    dev = [x for x in train if is_dev(x["context"])]
    return fit, dev


def cmd_tables():
    PROC.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    ret = _retriever(train)
    _, dev = _split(train)
    for name, recs in [("dev", dev), ("validation", load_split("validation"))]:
        print(f"tabel kandidat lengkap {name}: {len(recs)} soal", flush=True)
        build(recs, ret, keep_all=True, log_every=500).to_pickle(PROC / f"m1h_{name}_all.pkl")


def _train_rows(recs, ret, neg, tag):
    path = PROC / f"m1h_{tag}_{neg}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    print(f"dataset latih {tag} neg={neg}: {len(recs)} soal", flush=True)
    df = build(recs, ret, neg=neg)
    df.to_pickle(path)
    return df


GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63], "max_iter": [200, 500],
        "min_samples_leaf": [20, 100]}


def cmd_tune():
    train = load_split("train")
    ret = _retriever(train)
    fit, dev = _split(train)
    dev_tab = pd.read_pickle(PROC / "m1h_dev_all.pkl")
    print(f"fit {len(fit)} soal | dev {len(dev)} soal ({sum(1 for x in dev if x['answers'])} answerable)")
    results = []
    for neg in ("random", "hard"):
        df = _train_rows(fit, ret, neg, "fit")
        print(f"neg={neg}: {len(df)} baris, positif {int(df.label.sum())}", flush=True)
        configs = [{}] + [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
        for params in configs:
            t0 = time.time()
            m = make_hgb(**params).fit(df[FEATURES], df["label"])
            em, f = answerable_em(dev, top1(m, dev_tab))
            results.append({"neg": neg, **({"params": "default"} if not params else params),
                            "EM_dev_ans": round(em, 2), "F1_dev_ans": round(f, 2),
                            "detik": round(time.time() - t0, 1)})
            print(results[-1], flush=True)
    out = pd.DataFrame(results)
    out.to_csv(PROC / "m1h_tune.csv", index=False)
    print(out.sort_values(["EM_dev_ans", "F1_dev_ans"], ascending=False).head(10).to_string())


def cmd_final(config_json):
    from src import m2_qa as M2
    from src.baseline_empty import write_predictions

    cfg = json.loads(config_json)
    neg = cfg.pop("neg")
    train = load_split("train")
    ret = _retriever(train)
    val = load_split("validation")
    df = _train_rows(train, ret, neg, "train")
    print(f"latih seluruh train neg={neg}: {len(df)} baris | params {cfg or 'default'}", flush=True)
    m = make_hgb(**cfg).fit(df[FEATURES], df["label"])
    best = top1(m, pd.read_pickle(PROC / "m1h_validation_all.pkl"))
    em, f = answerable_em(val, best)
    print(f"validation answerable top-1: EM {em:.2f} F1 {f:.2f}")
    info = to_info(val, best)
    tab = M2.outcome_table(val, info)
    thr = M2.best_threshold(tab)
    cv, thrs = M2.cv_threshold(tab)
    rows = {"selalu menjawab": M2.scores_at(tab, -np.inf), f"tau {thr:.4f} (dituning)": M2.scores_at(tab, thr),
            "CV 5-fold": cv}
    print(pd.DataFrame(rows).T.drop(columns="threshold").astype(float).round(2).to_string())
    print("tau per fold:", [round(t, 4) for t in thrs])
    tag = f"m1h_{neg}" + ("_" + "_".join(f"{k}{v}" for k, v in sorted(cfg.items())) if cfg else "_default")
    out = Path(__file__).resolve().parents[1] / "outputs" / "predictions" / f"{tag}_validation.csv"
    write_predictions(M2.apply_threshold(info, thr), out)
    print("CSV:", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "tables":
        cmd_tables()
    elif cmd == "tune":
        cmd_tune()
    elif cmd == "final":
        cmd_final(sys.argv[2] if len(sys.argv) > 2 else '{"neg": "hard"}')
    else:
        sys.exit(__doc__)

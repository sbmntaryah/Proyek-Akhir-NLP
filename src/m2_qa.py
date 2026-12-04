"""M2: extractive QA ala SQuAD 2.0 dengan PLM (XLM-R / IndoBERT) end-to-end.

Isi:
- preprocessing: pertanyaan + context ditokenisasi bersama (max_length 384, doc_stride 128,
  offset mapping); passage panjang dipecah jadi beberapa window yang saling tumpang tindih.
  Label start/end = posisi token jawaban; jika soal unanswerable atau jawaban tidak utuh di
  window tersebut, label = posisi token [CLS] (indeks 0).
- postprocessing: dari semua window satu soal, ambil n-best start/end yang valid (di dalam
  context, start <= end, panjang <= max_answer_tokens), skor span = logit start + logit end.
  Skor null = logit start[CLS] + logit end[CLS] (minimum antar window). Jawab span terbaik jika
  skor_span - skor_null > threshold, selain itu jawaban kosong.
- jawaban selalu diambil sebagai potongan context[start_char:end_char], jadi selalu substring
  persis dari context (atau string kosong).

Pemakaian (CLI):
    python -m src.m2_qa check --model deepset/xlm-roberta-base-squad2 [--split validation]
    python -m src.m2_qa predict data/raw/validation.jsonl --model <nama/folder> \
        --out outputs/predictions/m2_validation.csv [--threshold 0] [--limit N]
"""
import argparse
import collections
import time

import numpy as np

from src.data_utils import load_jsonl, load_split

MAX_LENGTH = 384
DOC_STRIDE = 128
N_BEST = 20
MAX_ANSWER_TOKENS = 50


# ---------------------------------------------------------------- preprocessing

def _encode(records, tokenizer, max_length, doc_stride):
    # spasi di awal pertanyaan dibuang: pada beberapa tokenizer spasi ikut jadi token
    questions = [x["question"].strip() for x in records]
    contexts = [x["context"] for x in records]
    return tokenizer(
        questions, contexts,
        truncation="only_second", max_length=max_length, stride=doc_stride,
        return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
    )


def _context_bounds(seq_ids):
    """Indeks token pertama dan terakhir yang termasuk context (sequence id 1)."""
    idx = [i for i, s in enumerate(seq_ids) if s == 1]
    return idx[0], idx[-1]


def prepare_train_features(records, tokenizer, max_length=MAX_LENGTH, doc_stride=DOC_STRIDE):
    """Fitur latih: input_ids, attention_mask, (token_type_ids), start_positions, end_positions.

    Jawaban yang dipakai = answers[0]. Indeks [CLS] = 0 (token pertama pada BERT dan XLM-R).
    """
    enc = _encode(records, tokenizer, max_length, doc_stride)
    sample_map = enc.pop("overflow_to_sample_mapping")
    offsets_all = enc.pop("offset_mapping")
    starts, ends = [], []
    for i, offsets in enumerate(offsets_all):
        cls = enc["input_ids"][i].index(tokenizer.cls_token_id)
        x = records[sample_map[i]]
        if x.get("is_impossible") or not x.get("answers"):
            starts.append(cls)
            ends.append(cls)
            continue
        a = x["answers"][0]
        s_char, e_char = a["answer_start"], a["answer_start"] + len(a["text"])
        c0, c1 = _context_bounds(enc.sequence_ids(i))
        if not (offsets[c0][0] <= s_char and offsets[c1][1] >= e_char):
            # jawaban tidak utuh di window ini -> dilatih sebagai "tidak ada jawaban di sini"
            starts.append(cls)
            ends.append(cls)
            continue
        ts = c0
        while ts <= c1 and offsets[ts][0] <= s_char:
            ts += 1
        te = c1
        while te >= c0 and offsets[te][1] >= e_char:
            te -= 1
        starts.append(ts - 1)
        ends.append(te + 1)
    enc["start_positions"] = starts
    enc["end_positions"] = ends
    return enc


def prepare_eval_features(records, tokenizer, max_length=MAX_LENGTH, doc_stride=DOC_STRIDE):
    """Fitur evaluasi. Selain input model, menyimpan `example_idx` (indeks soal di `records`)
    dan `offset_mapping` dengan None untuk token yang bukan context."""
    enc = _encode(records, tokenizer, max_length, doc_stride)
    sample_map = enc.pop("overflow_to_sample_mapping")
    enc["example_idx"] = list(sample_map)
    enc["offset_mapping"] = [
        [o if s == 1 else None for o, s in zip(offsets, enc.sequence_ids(i))]
        for i, offsets in enumerate(enc["offset_mapping"])
    ]
    return enc


MODEL_INPUTS = ("input_ids", "attention_mask", "token_type_ids")


class FeatureDataset:
    """Dataset sederhana (kompatibel torch DataLoader / HF Trainer) dari hasil prepare_*."""

    def __init__(self, enc, keys):
        self.data = {k: enc[k] for k in keys if k in enc}
        self.n = len(enc["input_ids"])

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import torch
        return {k: torch.tensor(v[i]) for k, v in self.data.items()}


def train_dataset(records, tokenizer, **kw):
    enc = prepare_train_features(records, tokenizer, **kw)
    return FeatureDataset(enc, MODEL_INPUTS + ("start_positions", "end_positions"))


# ---------------------------------------------------------------- inference

def predict_logits(model, enc, batch_size=32, device=None):
    """Logit start/end untuk semua window: dua array (n_window, max_length)."""
    import torch
    from torch.utils.data import DataLoader

    device = device or next(model.parameters()).device
    loader = DataLoader(FeatureDataset(enc, MODEL_INPUTS), batch_size=batch_size)
    model.eval()
    starts, ends = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(**{k: v.to(device) for k, v in batch.items()})
            starts.append(out.start_logits.float().cpu().numpy())
            ends.append(out.end_logits.float().cpu().numpy())
    return np.concatenate(starts), np.concatenate(ends)


# ---------------------------------------------------------------- postprocessing

def postprocess(records, enc, start_logits, end_logits, n_best=N_BEST,
                max_answer_tokens=MAX_ANSWER_TOKENS):
    """Kandidat terbaik per soal.

    Return dict id -> {"text", "start", "span_score", "null_score", "diff"} dengan
    diff = span_score - null_score. "text" = context[start:end] (bisa "" jika tidak ada span valid).
    """
    by_example = collections.defaultdict(list)
    for f, ex in enumerate(enc["example_idx"]):
        by_example[ex].append(f)

    out = {}
    for ex, x in enumerate(records):
        context = x["context"]
        best = (-np.inf, 0, 0)            # (skor, char_start, char_end)
        null = np.inf
        for f in by_example.get(ex, []):
            sl, el = start_logits[f], end_logits[f]
            offsets = enc["offset_mapping"][f]
            cls = 0                            # token pertama tiap window = [CLS] / <s>
            null = min(null, sl[cls] + el[cls])
            top_s = np.argsort(sl)[::-1][:n_best]
            top_e = np.argsort(el)[::-1][:n_best]
            for s in top_s:
                if offsets[s] is None:
                    continue
                for e in top_e:
                    if offsets[e] is None or e < s or e - s + 1 > max_answer_tokens:
                        continue
                    score = sl[s] + el[e]
                    if score > best[0]:
                        best = (score, offsets[s][0], offsets[e][1])
        span_score, cs, ce = best
        raw = context[cs:ce]
        text = raw.strip()                     # potongan yang sama tanpa spasi tepi
        start = cs + (len(raw) - len(raw.lstrip()))
        out[x["id"]] = {
            "text": text, "start": start if text else -1,
            "span_score": float(span_score), "null_score": float(null),
            "diff": float(span_score - null) if text else -np.inf,
        }
    return out


def span_candidates(records, enc, start_logits, end_logits, n_best=N_BEST,
                    max_answer_tokens=MAX_ANSWER_TOKENS, keep=N_BEST):
    """Kandidat span per soal dalam koordinat karakter, untuk ensemble antar tokenizer.

    Return dict id -> {"null": skor null, "spans": {(char_start, char_end): skor}}. Span sudah
    tanpa spasi tepi; jika beberapa span token jatuh ke span karakter yang sama, diambil skor
    tertinggi. Hanya `keep` span dengan skor tertinggi yang disimpan.
    """
    by_example = collections.defaultdict(list)
    for f, ex in enumerate(enc["example_idx"]):
        by_example[ex].append(f)

    out = {}
    for ex, x in enumerate(records):
        context = x["context"]
        spans, null = {}, np.inf
        for f in by_example.get(ex, []):
            sl, el = start_logits[f], end_logits[f]
            offsets = enc["offset_mapping"][f]
            null = min(null, sl[0] + el[0])
            top_s = np.argsort(sl)[::-1][:n_best]
            top_e = np.argsort(el)[::-1][:n_best]
            for s in top_s:
                if offsets[s] is None:
                    continue
                for e in top_e:
                    if offsets[e] is None or e < s or e - s + 1 > max_answer_tokens:
                        continue
                    cs, ce = offsets[s][0], offsets[e][1]
                    raw = context[cs:ce]
                    if not raw.strip():
                        continue
                    cs += len(raw) - len(raw.lstrip())
                    ce -= len(raw) - len(raw.rstrip())
                    score = float(sl[s] + el[e])
                    if score > spans.get((cs, ce), -np.inf):
                        spans[(cs, ce)] = score
        top = sorted(spans.items(), key=lambda kv: -kv[1])[:keep]
        out[x["id"]] = {"null": float(null), "spans": dict(top)}
    return out


def ensemble_spans(records, cands, weights):
    """Ensemble beberapa model (tokenizer boleh berbeda) di level span karakter.

    Per model, skor {null} + kandidat span diubah jadi probabilitas (softmax), lalu dirata-rata
    dengan bobot `weights` (dict nama -> bobot, sama dengan kunci `cands`). Span yang tidak ada
    di kandidat suatu model dianggap probabilitas 0 untuk model itu.
    Return format sama dengan `postprocess`: diff = log p(span terbaik) - log p(null).
    """
    total = sum(weights.values())
    out = {}
    for x in records:
        p_null, p_span = 0.0, collections.defaultdict(float)
        for name, w in weights.items():
            if w == 0:
                continue
            c = cands[name][x["id"]]
            keys = list(c["spans"])
            z = np.array([c["null"]] + [c["spans"][k] for k in keys])
            p = np.exp(z - z.max())
            p /= p.sum()
            p_null += w / total * p[0]
            for k, pk in zip(keys, p[1:]):
                p_span[k] += w / total * pk
        if p_span:
            (cs, ce), pb = max(p_span.items(), key=lambda kv: kv[1])
            text = x["context"][cs:ce]
            span_score = float(np.log(pb))
        else:
            cs, text, span_score = -1, "", -np.inf
        null_score = float(np.log(max(p_null, 1e-300)))
        out[x["id"]] = {
            "text": text, "start": cs if text else -1,
            "span_score": span_score, "null_score": null_score,
            "diff": span_score - null_score if text else -np.inf,
        }
    return out


def apply_threshold(info, threshold=0.0):
    """dict id -> jawaban: span jika diff > threshold, selain itu kosong."""
    return {i: (d["text"] if d["diff"] > threshold else "") for i, d in info.items()}


# ---------------------------------------------------------------- skor dan threshold

def outcome_table(records, info):
    """Satu baris per soal: diff, skor EM/F1 jika menjawab span, dan jika menjawab kosong.

    Dengan tabel ini skor untuk threshold apa pun bisa dihitung tanpa menormalisasi ulang.
    """
    import pandas as pd

    from src.evaluate import exact_match, f1, gold_answers

    rows = []
    for x in records:
        d, golds = info[x["id"]], gold_answers(x)
        rows.append({
            "id": x["id"], "context": x["context"],
            "impossible": bool(x.get("is_impossible")) or not x.get("answers"),
            "text": d["text"], "diff": d["diff"],
            "em_ans": max(exact_match(d["text"], g) for g in golds),
            "f1_ans": max(f1(d["text"], g) for g in golds),
            "em_empty": max(exact_match("", g) for g in golds),
            "f1_empty": max(f1("", g) for g in golds),
        })
    return pd.DataFrame(rows)


def scores_at(table, threshold, idx=None):
    """EM/F1 (%) pada `threshold`: semua soal, answerable saja, unanswerable saja,
    plus porsi soal yang dijawab. `idx` = subset baris (untuk cross-validation)."""
    t = table if idx is None else table.iloc[idx]
    ans = t["diff"].to_numpy() > threshold
    em = np.where(ans, t["em_ans"], t["em_empty"])
    f1 = np.where(ans, t["f1_ans"], t["f1_empty"])
    imp = t["impossible"].to_numpy()
    out = {"threshold": threshold, "dijawab_%": 100 * ans.mean()}
    for name, m in [("semua", np.ones_like(imp)), ("answerable", ~imp), ("unanswerable", imp)]:
        out[f"EM_{name}"] = 100 * em[m].mean() if m.any() else np.nan
        out[f"F1_{name}"] = 100 * f1[m].mean() if m.any() else np.nan
    return out


def best_threshold(table, idx=None):
    """Threshold dengan EM keseluruhan tertinggi (seri: F1 tertinggi, lalu yang paling dekat 0).
    Kandidat: 0 dan setiap nilai diff yang muncul (jawab jika diff > threshold)."""
    t = table if idx is None else table.iloc[idx]
    d = t["diff"].to_numpy()
    cands = np.unique(np.concatenate([[0.0], d[np.isfinite(d)], [-np.inf]]))
    best = max(cands, key=lambda c: (round(scores_at(table, c, idx)["EM_semua"], 6),
                                     round(scores_at(table, c, idx)["F1_semua"], 6), -abs(c)))
    return float(best)


def cv_threshold(table, n_splits=5):
    """Perkiraan tanpa bias tuning: GroupKFold per passage. Threshold dipilih dari fold lain
    lalu diterapkan ke fold uji. Return (skor gabungan, list threshold per fold)."""
    from sklearn.model_selection import GroupKFold

    import pandas as pd

    groups = pd.factorize(table["context"])[0]
    ans = np.zeros(len(table), dtype=bool)
    thrs = []
    for tr, te in GroupKFold(n_splits=n_splits).split(table, groups=groups):
        thr = best_threshold(table, tr)
        thrs.append(thr)
        ans[te] = table["diff"].to_numpy()[te] > thr
    t = table.assign(diff=np.where(ans, np.inf, -np.inf))
    out = scores_at(t, 0.0)
    out["threshold"] = None                # threshold berbeda per fold, lihat `thrs`
    return out, thrs


def cv_select(tables, threshold=0.0, n_splits=5):
    """Perkiraan tanpa bias untuk memilih satu konfigurasi dari beberapa (mis. bobot ensemble).

    `tables`: dict nama -> outcome_table (baris dan urutan soal sama). Per fold (GroupKFold per
    passage), konfigurasi dengan EM lalu F1 tertinggi di fold latih dipakai untuk fold uji.
    Return (skor gabungan, list nama terpilih per fold)."""
    from sklearn.model_selection import GroupKFold

    import pandas as pd

    names = list(tables)
    first = tables[names[0]]
    groups = pd.factorize(first["context"])[0]
    pick = np.empty(len(first), dtype=object)
    chosen = []
    for tr, te in GroupKFold(n_splits=n_splits).split(first, groups=groups):
        best = max(names, key=lambda n: (round(scores_at(tables[n], threshold, tr)["EM_semua"], 6),
                                         round(scores_at(tables[n], threshold, tr)["F1_semua"], 6)))
        chosen.append(best)
        pick[te] = best
    rows = [tables[n].iloc[i] for i, n in enumerate(pick)]
    out = scores_at(pd.DataFrame(rows).reset_index(drop=True), threshold)
    return out, chosen


# ---------------------------------------------------------------- predict / CLI

def load_model(name_or_path, device=None):
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    # num_labels=2 (start, end); config IndoBERT p1 bawaan menyimpan num_labels=5
    model = AutoModelForQuestionAnswering.from_pretrained(name_or_path, num_labels=2)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return tok, model.to(device)


def predict_records(records, tokenizer, model, batch_size=32):
    enc = prepare_eval_features(records, tokenizer)
    s, e = predict_logits(model, enc, batch_size=batch_size)
    return postprocess(records, enc, s, e)


def predict(jsonl_path, model_name, out_csv, threshold=0.0, limit=None, batch_size=32):
    """Prediksi file .jsonl lalu tulis CSV id,answer. Return info per soal (untuk tuning)."""
    from src.baseline_empty import write_predictions

    records = load_jsonl(jsonl_path)[:limit]
    tok, model = load_model(model_name)
    t0 = time.time()
    info = predict_records(records, tok, model, batch_size=batch_size)
    preds = apply_threshold(info, threshold)
    for x in records:                     # jaminan format: substring persis atau kosong
        assert preds[x["id"]] == "" or preds[x["id"]] in x["context"]
    write_predictions(preds, out_csv)
    print(f"{len(records)} soal, {time.time() - t0:.0f} detik -> {out_csv}")
    return info


def check(model_name, split="validation", limit=None, seed=0):
    """Tes kecil tanpa model QA (cukup tokenizer):
    1. (informasi) label start/end hasil preprocessing di-decode lewat offset lalu dibandingkan
       dengan teks gold, persis dan dengan normalisasi evaluator. Selisih muncul jika batas
       jawaban gold jatuh di tengah token; label lalu melebar ke token utuh. Ini batas atas
       yang hilang karena tokenisasi, bukan kesalahan kode.
    2. (syarat lulus) postprocessing dengan logit acak selalu menghasilkan substring persis
       dari context dan offset `start` menunjuk ke teks yang sama.
    """
    from transformers import AutoTokenizer

    from src.evaluate import exact_match

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    records = load_split(split)[:limit]
    enc = prepare_train_features(records, tok)
    ev = prepare_eval_features(records, tok)
    offsets_all, sample_map = ev["offset_mapping"], ev["example_idx"]
    n_win, n_pos, n_cls_ans, mismatch, mismatch_norm = len(enc["input_ids"]), 0, 0, [], 0
    for i in range(n_win):
        x = records[sample_map[i]]
        s, e = enc["start_positions"][i], enc["end_positions"][i]
        if s == 0:
            n_cls_ans += int(bool(x.get("answers")) and not x.get("is_impossible"))
            continue
        n_pos += 1
        o = offsets_all[i]
        got = x["context"][o[s][0]:o[e][1]]
        gold = x["answers"][0]["text"]
        if got != gold:
            mismatch.append((x["id"], gold, got))
            mismatch_norm += int(not exact_match(got.strip(), gold))
    print(f"soal {len(records)} | window {n_win} | window berlabel span {n_pos} | "
          f"window soal answerable berlabel [CLS] {n_cls_ans}")
    print(f"label span != gold: persis {len(mismatch)} | setelah normalisasi evaluator {mismatch_norm}")
    for m in mismatch[:5]:
        print("  ", m)

    rng = np.random.default_rng(seed)
    shape = (len(ev["input_ids"]), len(ev["input_ids"][0]))
    info = postprocess(records, ev, rng.normal(size=shape), rng.normal(size=shape))
    preds = apply_threshold(info, threshold=-np.inf)  # paksa selalu menjawab
    ctx = {x["id"]: x["context"] for x in records}
    bad = [i for i, p in preds.items() if p and p not in ctx[i]]
    bad_off = [i for i, d in info.items() if d["text"] and
               ctx[i][d["start"]:d["start"] + len(d["text"])] != d["text"]]
    print(f"logit acak: jawaban bukan substring {len(bad)} | offset tidak cocok {len(bad_off)} | "
          f"jawaban kosong {sum(p == '' for p in preds.values())}")
    return not bad and not bad_off


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    c.add_argument("--split", default="validation")
    c.add_argument("--limit", type=int)
    p = sub.add_parser("predict")
    p.add_argument("jsonl")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "check":
        print("OK" if check(a.model, a.split, a.limit) else "GAGAL")
    else:
        predict(a.jsonl, a.model, a.out, a.threshold, a.limit, a.batch_size)

"""M3: extractive QA dengan LLM generatif (prompting; dipakai notebook 08).

Alur per soal: prompt (instruksi + contoh opsional + konteks + pertanyaan) -> model menulis jawaban -> postprocessing
memetakan teks keluaran ke potongan persis dari context (atau kosong). Skor dihitung dengan src/evaluate.py, sama
dengan M1 dan M2.

Aturan postprocessing (`to_context_span`), diterapkan berurutan pada keluaran yang sudah dibersihkan (`clean_output`):

1. keluaran = penanda tidak ada jawaban (NO_ANSWER, tanpa memperhatikan huruf besar/kecil dan tanda baca di tepi),
   atau keluaran kosong                                          -> jawaban kosong        (jenis "kosong")
2. keluaran muncul persis (case-sensitive) di context            -> keluaran itu          (jenis "persis")
3. keluaran muncul di context jika huruf besar/kecil diabaikan   -> potongan asli context (jenis "beda_huruf")
4. selain itu: cari rentang kata context (token dipisah spasi, tanda baca tepi dibuang, sama dengan kandidat M1)
   dengan panjang n-2 .. n+2 kata (n = jumlah kata keluaran) yang F1 token-nya terhadap keluaran tertinggi
   (normalisasi evaluator; seri: rentang lebih pendek, lalu lebih awal).
   - jika F1 terbaik >= MIN_SIM (0,5)                            -> rentang itu           (jenis "mirip")
   - jika tidak                                                  -> jawaban kosong        (jenis "dibuang")
   MIN_SIM ditetapkan sebelum eksperimen (tidak dituning).

"Bukan substring persis" = jenis "beda_huruf", "mirip", atau "dibuang".
"""
import random
import time

from src.evaluate import exact_match, f1, gold_answers, normalize
from src.m1_spans import word_tokens

NO_ANSWER = "TIDAK ADA"
MIN_SIM = 0.5
MAX_NEW_TOKENS = 64
NON_EXACT = ("beda_huruf", "mirip", "dibuang")

SYSTEM = (
    "Kamu adalah sistem tanya-jawab ekstraktif bahasa Indonesia. Jawab pertanyaan HANYA dengan menyalin "
    "potongan teks persis dari konteks, sesingkat mungkin (kata atau frasa, bukan kalimat lengkap), tanpa "
    "penjelasan. Jika jawaban tidak ada di konteks, tulis persis: " + NO_ANSWER
)


def user_message(x):
    return f"Konteks:\n{x['context']}\n\nPertanyaan: {x['question']}"


def target_text(x):
    """Jawaban yang diharapkan untuk record `x` (dipakai untuk contoh few-shot dan nanti target LoRA)."""
    return x["answers"][0]["text"] if x["answers"] else NO_ANSWER


def build_messages(x, shots=()):
    """Pesan chat: system, lalu pasangan (user, assistant) untuk tiap contoh few-shot, lalu soal `x`."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        msgs += [{"role": "user", "content": user_message(s)},
                 {"role": "assistant", "content": target_text(s)}]
    msgs.append({"role": "user", "content": user_message(x)})
    return msgs


def few_shot_examples(train, n_answerable, n_unanswerable, seed=0, max_context_chars=600):
    """Contoh few-shot dari train: passage pendek, passage berbeda, urutan acak tetap (seed).

    Contoh tanpa jawaban diletakkan terakhir di antara contoh supaya penanda NO_ANSWER terlihat.
    """
    rng = random.Random(seed)
    pool = [x for x in train if len(x["context"]) <= max_context_chars]
    rng.shuffle(pool)
    out, seen = [], set()
    for want_imp, n in ((False, n_answerable), (True, n_unanswerable)):
        for x in pool:
            if len([o for o in out if o["is_impossible"] == want_imp]) >= n:
                break
            if x["is_impossible"] == want_imp and x["context"] not in seen:
                out.append(x)
                seen.add(x["context"])
    return out


def prompt_text(tokenizer, messages):
    """String prompt lewat chat template model; mode thinking dimatikan jika template mendukungnya."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def load_model(name, dtype="float16", device="cuda"):
    """Tokenizer (padding kiri untuk generasi batch) dan model causal LM (bagian teks saja untuk Qwen3.5)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device)
    model.eval()
    return tok, model


def generate(model, tok, prompts, batch_size=8, max_new_tokens=MAX_NEW_TOKENS, log_every=0):
    """Greedy decoding untuk tiap prompt. Prompt diurutkan menurut panjang (padding lebih sedikit), urutan hasil
    dikembalikan seperti input. Return (list teks keluaran, total detik)."""
    import torch

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for i, seq in zip(idx, new):
            out[i] = tok.decode(seq, skip_special_tokens=True)
        if log_every and (b // batch_size + 1) % log_every == 0:
            print(f"  {min(b + batch_size, len(order))}/{len(order)} | {time.time() - t0:.0f} detik", flush=True)
    return out, time.time() - t0


_EDGE = " \t\n\"'“”‘’`*.,;:"


def clean_output(text):
    """Baris pertama keluaran, tanpa awalan 'Jawaban:' dan tanpa tanda kutip/tanda baca di tepi."""
    text = (text or "").strip()
    text = text.split("\n")[0].strip()
    for prefix in ("Jawaban:", "jawaban:", "Jawab:"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.strip(_EDGE)


def is_no_answer(text):
    return normalize(text) in ("", normalize(NO_ANSWER))


def to_context_span(output, context, min_sim=MIN_SIM):
    """Petakan keluaran model ke potongan context. Return (jawaban, jenis); aturan di docstring modul."""
    out = clean_output(output)
    if is_no_answer(out):
        return "", "kosong"
    if out in context:
        return out, "persis"
    pos = context.casefold().find(out.casefold())
    if pos >= 0 and len(context.casefold()) == len(context):          # offset casefold aman
        return context[pos:pos + len(out)], "beda_huruf"
    toks = word_tokens(context, 0, len(context))
    n = max(1, len(normalize(out).split()))
    best, best_key = None, None
    for i in range(len(toks)):
        for L in range(max(1, n - 2), n + 3):
            j = i + L - 1
            if j >= len(toks):
                break
            span = context[toks[i][0]:toks[j][1]]
            score = f1(span, out)
            key = (score, -L, -i)
            if best_key is None or key > best_key:
                best, best_key = span, key
    if best is not None and best_key[0] >= min_sim:
        return best, "mirip"
    return "", "dibuang"


def score_rows(records, outputs, seconds=None):
    """Satu baris per soal: id, is_impossible, keluaran mentah, jawaban, jenis, EM, F1."""
    rows = []
    for x, o in zip(records, outputs):
        ans, kind = to_context_span(o, x["context"])
        golds = gold_answers(x)
        rows.append({"id": x["id"], "is_impossible": x["is_impossible"], "output": o, "answer": ans,
                     "jenis": kind, "EM": max(exact_match(ans, g) for g in golds),
                     "F1": max(f1(ans, g) for g in golds)})
    return rows


def summarize(rows, seconds=None):
    """Ringkasan (%): EM, F1, score, EM/F1 answerable, EM unanswerable, % bukan substring persis, dijawab, detik/soal."""
    import numpy as np
    import pandas as pd

    d = pd.DataFrame(rows)
    a, u = ~d.is_impossible, d.is_impossible
    em, f = 100 * d.EM.mean(), 100 * d.F1.mean()
    out = {"n": len(d), "EM": em, "F1": f, "score": (em + f) / 2,
           "EM_answerable": 100 * d.EM[a].mean(), "F1_answerable": 100 * d.F1[a].mean(),
           "EM_unanswerable": 100 * d.EM[u].mean() if u.any() else np.nan,
           "dijawab_%": 100 * (d.answer != "").mean(),
           "bukan_substring_%": 100 * d.jenis.isin(NON_EXACT).mean()}
    for k in ("kosong", "persis", "beda_huruf", "mirip", "dibuang"):
        out[f"jenis_{k}_%"] = 100 * (d.jenis == k).mean()
    if seconds is not None:
        out["detik_per_soal"] = seconds / len(d)
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}


def sample_ids(n_total, n, seed=0):
    """Indeks acak tetap (seed) untuk subset pemilihan prompt; terurut."""
    return sorted(random.Random(seed).sample(range(n_total), n))

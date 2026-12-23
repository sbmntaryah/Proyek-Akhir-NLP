"""M3: LLM instruct dengan prompting (zero-shot / few-shot) untuk extractive QA.

LLM generatif tidak dijamin menyalin teks persis, sedangkan submission mewajibkan setiap jawaban
berupa substring persis context. Modul ini berisi bagian yang bisa dites tanpa GPU:

- prompt (bahasa Indonesia) dan pesan chat untuk zero-shot / few-shot;
- pemilihan contoh few-shot dan sampel pilot dari TRAIN (deterministik, seed tetap);
- parsing keluaran model dan penyelarasan (alignment) ke span persis context;
- tabel skor per soal dan ringkasan (kolom sama dengan catatan M2).

Inferensi (vLLM atau transformers) ada di `notebooks/08_m3_llm_kaggle.ipynb`.

Cek lokal (tanpa GPU):
    python -m src.m3_llm check --split validation
    python -m src.m3_llm check --split validation --tokenizer Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import collections
import random
import re

from src.data_utils import load_split, question_word
from src.evaluate import exact_match, f1, gold_answers, normalize

NO_ANSWER = "TIDAK ADA"

SYSTEM_PROMPT = (
    "Kamu adalah sistem tanya jawab berbasis bacaan (machine reading comprehension). "
    "Jawab pertanyaan hanya berdasarkan teks yang diberikan, bukan pengetahuanmu sendiri."
)

SYSTEM_PROMPT_V2 = (
    "Kamu adalah sistem ekstraksi jawaban dari bacaan bahasa Indonesia. "
    "Jawab hanya berdasarkan teks dan pastikan hubungan yang ditanyakan benar-benar dinyatakan; "
    "kemunculan entitas terkait saja tidak cukup. Keluarkan tepat satu rentang teks kontigu yang "
    "paling pendek tetapi tetap lengkap menjawab pertanyaan. Jangan sertakan kalimat pengantar, "
    "subjek yang tidak ditanyakan, alasan, definisi tambahan, sinonim, atau alternatif. Jika "
    "keterangan diperlukan agar jawaban lengkap atau tidak ambigu, pertahankan keterangan itu. "
    "Untuk tanggal/tahun/angka, jangan tambahkan kata seperti 'pada tahun' kecuali memang ditanya. "
    "Untuk mengapa/bagaimana, salin klausa terkecil yang menjawab sebab/cara. Salin ejaan, "
    "kapitalisasi, dan tanda baca apa adanya; jangan beri penjelasan atau format tambahan. "
    f"Jika jawaban tidak ada, keluarkan persis {NO_ANSWER}."
)

USER_TEMPLATE = (
    "Teks:\n{context}\n\n"
    "Pertanyaan: {question}\n\n"
    "Aturan:\n"
    "1. Jawaban harus berupa potongan teks yang disalin PERSIS dari teks di atas "
    "(huruf, angka, dan ejaan sama), sesingkat mungkin tetapi lengkap.\n"
    "2. Jangan menulis kalimat lengkap, penjelasan, atau tanda baca tambahan.\n"
    f"3. Jika jawabannya tidak ada di teks, tulis persis: {NO_ANSWER}\n\n"
    "Jawaban:"
)


# ---------------------------------------------------------------- prompt

def user_message(context, question):
    return USER_TEMPLATE.format(context=context, question=question)


def shot_answer(x):
    """Jawaban contoh few-shot: gold answer pertama, atau NO_ANSWER untuk soal unanswerable."""
    if x.get("is_impossible") or not x.get("answers"):
        return NO_ANSWER
    return x["answers"][0]["text"]


def build_messages(x, shots=(), prompt_version="v1"):
    """Pesan chat untuk satu soal; v2 menekankan rentang inti terpendek yang tetap lengkap."""
    if prompt_version == "v1":
        system = SYSTEM_PROMPT
    elif prompt_version == "v2":
        system = SYSTEM_PROMPT_V2
    else:
        raise ValueError(f"prompt_version tidak dikenal: {prompt_version}")
    msgs = [{"role": "system", "content": system}]
    for s in shots:
        msgs.append({"role": "user", "content": user_message(s["context"], s["question"])})
        msgs.append({"role": "assistant", "content": shot_answer(s)})
    msgs.append({"role": "user", "content": user_message(x["context"], x["question"])})
    return msgs


def select_shots(train, n_answerable=3, n_unanswerable=2, max_words=80, seed=0):
    """Contoh few-shot dari train: passage pendek (<= max_words kata), passage berbeda-beda.

    Deterministik: kandidat diurutkan menurut id sebelum diambil acak dengan seed tetap.
    """
    rng = random.Random(seed)
    pool = sorted((x for x in train if len(x["context"].split()) <= max_words), key=lambda x: x["id"])
    ans = [x for x in pool if not x.get("is_impossible")]
    unans = [x for x in pool if x.get("is_impossible")]
    shots, used = [], set()
    for group, k in ((ans, n_answerable), (unans, n_unanswerable)):
        picked = []
        for x in rng.sample(group, len(group)):
            if len(picked) == k:
                break
            if x["context"] not in used:
                picked.append(x)
                used.add(x["context"])
        if len(picked) < k:
            raise ValueError(f"contoh few-shot kurang: dapat {len(picked)} dari {k}; naikkan max_words")
        shots += picked
    rng.shuffle(shots)
    return shots


def pilot_sample(train, n, exclude=(), seed=0):
    """Sampel acak n soal train untuk pilot, tanpa passage yang dipakai sebagai contoh few-shot."""
    banned = {x["context"] for x in exclude}
    pool = sorted((x for x in train if x["context"] not in banned), key=lambda x: x["id"])
    return random.Random(seed).sample(pool, n)


# ---------------------------------------------------------------- parsing dan alignment

_THINK = re.compile(r"<think>.*?</think>", re.S)
_PREFIX = re.compile(r"^\s*(jawaban|jawab|answer)\s*[:：]\s*", re.I)
_NO_ANS = re.compile(r"^(tidak ada|tidak dapat dijawab|tidak bisa dijawab|tidak disebutkan|"
                     r"tidak diketahui|tidak terdapat)\b", re.I)
_WRAP = " \t\n\"'`*“”‘’«»"
_EDGE = " \t\n\"'`*“”‘’«».,;:!?()[]"


def clean_output(raw):
    """Baris pertama yang tidak kosong, tanpa awalan 'Jawaban:' dan tanpa kutip/markdown di tepi."""
    text = _THINK.sub("", raw or "")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    return _PREFIX.sub("", lines[0]).strip(_WRAP)


def is_no_answer(text):
    return not text.strip() or bool(_NO_ANS.match(text.strip()))


def _trim(context, s, e):
    """Geser batas span agar tidak diawali/diakhiri spasi, kutip, atau tanda baca."""
    while s < e and context[s] in _EDGE:
        s += 1
    while e > s and context[e - 1] in _EDGE:
        e -= 1
    return s, e


def _best_fuzzy_span(text, context, slack=2):
    """Span context (berbasis kata) dengan F1 token tertinggi terhadap text.

    Panjang span yang dicoba: jumlah kata text +- slack. Seri: span paling awal.
    """
    n = len(normalize(text).split())
    if n == 0:
        return "", 0.0
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", context)]
    best, best_f1 = "", 0.0
    for length in range(max(1, n - slack), n + slack + 1):
        for i in range(len(words) - length + 1):
            s, e = _trim(context, words[i][0], words[i + length - 1][1])
            if s >= e:
                continue
            span = context[s:e]
            score = f1(span, text)
            if score > best_f1:
                best, best_f1 = span, score
    return best, best_f1


def align(raw, context, min_f1=0.5):
    """Ubah keluaran mentah LLM menjadi (jawaban, jenis). Jawaban selalu "" atau substring context.

    Jenis (berurutan):
    - tidak_ada: model menjawab tidak ada / keluaran kosong -> ""
    - persis: teks bersih ada persis di context
    - tanpa_tanda_baca: persis setelah tanda baca di ujung dibuang
    - beda_huruf: cocok jika huruf besar/kecil diabaikan (diambil potongan asli context)
    - mirip: span context dengan F1 token >= min_f1 (diambil potongan asli context)
    - gagal: tidak ada span yang cukup mirip -> ""
    """
    text = clean_output(raw)
    if is_no_answer(text):
        return "", "tidak_ada"
    if text in context:
        return text, "persis"
    stripped = text.strip(_EDGE)
    if stripped and stripped in context:
        return stripped, "tanpa_tanda_baca"
    if stripped:
        m = re.search(re.escape(stripped), context, re.I)
        if m:
            return context[m.start():m.end()], "beda_huruf"
    span, score = _best_fuzzy_span(text, context)
    if span and score >= min_f1:
        return span, "mirip"
    return "", "gagal"


# ---------------------------------------------------------------- skor

def score_rows(records, raw_outputs, min_f1=0.5):
    """Satu baris per soal: jawaban hasil alignment, jenis alignment, EM, F1 terhadap gold."""
    rows = []
    for x, raw in zip(records, raw_outputs, strict=True):
        ans, kind = align(raw, x["context"], min_f1=min_f1)
        golds = gold_answers(x)
        rows.append({
            "id": x["id"], "qword": question_word(x["question"]),
            "answerable": not x.get("is_impossible", False),
            "raw": raw, "answer": ans, "kind": kind,
            "em": max(exact_match(ans, g) for g in golds),
            "f1": max(f1(ans, g) for g in golds),
        })
    return rows


def summarize(rows):
    """Ringkasan dalam persen, kolom sama dengan tabel M2 di reports/experiments.md."""
    def mean(vals):
        vals = list(vals)
        return 100 * sum(vals) / len(vals) if vals else float("nan")

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    em, f = mean(r["em"] for r in rows), mean(r["f1"] for r in rows)
    return {
        "n": len(rows),
        "Dijawab (%)": mean(r["answer"] != "" for r in rows),
        "EM": em, "F1": f, "score": (em + f) / 2,
        "EM answerable": mean(r["em"] for r in ans),
        "F1 answerable": mean(r["f1"] for r in ans),
        "EM unanswerable": mean(r["em"] for r in unans),
    }


def count_tokens(tok, messages):
    """Jumlah token prompt chat. apply_chat_template(tokenize=True) di transformers 5 mengembalikan
    dict (input_ids, attention_mask), bukan list, jadi prompt di-render sebagai teks lalu ditokenisasi."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def kind_counts(rows):
    return collections.Counter(r["kind"] for r in rows)


# ---------------------------------------------------------------- cek lokal

def _check(split, tokenizer_name=None):
    records = load_split(split)
    answerable = [x for x in records if not x.get("is_impossible")]
    print(f"{split}: {len(records)} soal, {len(answerable)} answerable")

    # 1) gold answer apa adanya harus selalu lolos sebagai 'persis' dan EM 1.
    kinds = collections.Counter()
    for x in answerable:
        for g in gold_answers(x):
            ans, kind = align(g, x["context"])
            kinds[kind] += 1
            assert ans == "" or ans in x["context"]
    print("gold apa adanya:", dict(kinds))

    # 2) gangguan yang biasa muncul dari LLM: jawaban hasil alignment harus substring dan EM-nya dicatat.
    perturb = {
        "huruf kecil": lambda g: g.lower(),
        "titik di akhir": lambda g: g + ".",
        "awalan 'Jawaban:'": lambda g: "Jawaban: " + g,
        "dalam kutip": lambda g: f'"{g}"',
        "markdown tebal": lambda g: f"**{g}**",
        "tambah penjelasan baris 2": lambda g: g + "\nKarena disebutkan di teks.",
        "tambah 1 kata di depan": lambda g: "yaitu " + g,
    }
    for name, fn in perturb.items():
        em_sum, kinds = 0.0, collections.Counter()
        for x in answerable:
            g = gold_answers(x)[0]
            ans, kind = align(fn(g), x["context"])
            assert ans == "" or ans in x["context"], (name, x["id"], ans)
            em_sum += max(exact_match(ans, gg) for gg in gold_answers(x))
            kinds[kind] += 1
        print(f"{name:28s} EM {100 * em_sum / len(answerable):6.2f} | {dict(kinds)}")
    for out in (NO_ANSWER, "TIDAK ADA.", "Tidak ada di teks.", ""):
        assert align(out, "konteks apa saja") == ("", "tidak_ada"), out

    # 3) panjang prompt (karakter; token jika tokenizer diberikan).
    train = load_split("train")
    shots = select_shots(train)
    print("contoh few-shot:", [(s["id"], shot_answer(s)) for s in shots])
    for name, sh in (("zero-shot", ()), ("few-shot", shots)):
        lens = sorted(sum(len(m["content"]) for m in build_messages(x, sh)) for x in records)
        print(f"{name}: karakter prompt median {lens[len(lens) // 2]}, maks {lens[-1]}")
        if tokenizer_name:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer_name)
            ntok = sorted(count_tokens(tok, build_messages(x, sh)) for x in records)
            print(f"{name}: token prompt median {ntok[len(ntok) // 2]}, "
                  f"p99 {ntok[int(0.99 * (len(ntok) - 1))]}, maks {ntok[-1]}")
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--tokenizer", default=None)
    a = ap.parse_args()
    _check(a.split, a.tokenizer)

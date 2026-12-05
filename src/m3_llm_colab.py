"""M3: LLM instruct open-weight dengan prompting few-shot (end-to-end, tanpa fine-tuning).

Alur per soal:
1. Prompt chat = instruksi sistem + k contoh few-shot dari train (pasangan user/assistant)
   + soal (context dan pertanyaan). Model diminta menyalin jawaban persis dari context,
   atau menulis penanda `NULL` jika jawabannya tidak ada di context. `NULL` dipilih karena
   satu token di tokenizer Qwen dan tidak ada jawaban gold train yang diawali token itu
   (penanda "TIDAK ADA" diawali token "T", yang juga mengawali jawaban seperti "Tahun ...").
2. Generasi greedy. Peluang token pertama penanda pada langkah decoding pertama dicatat
   sebagai `p_noans`, yaitu keyakinan model bahwa soal tidak bisa dijawab.
3. Output dibersihkan (`parse_output`) lalu dipaskan ke substring persis context
   (`snap_to_context`), karena submission wajib berupa substring context.
4. `diff = log((1 - p_noans) / p_noans)`, jadi threshold bisa dituning dengan fungsi
   M2 (`src.m2_qa.outcome_table`, `best_threshold`, `cv_threshold`). Menjawab jika
   diff > threshold. Threshold hanya bisa menambah jawaban kosong: jika model menulis
   penanda, tidak ada span alternatif.

Bagian GPU (`load_llm`, `generate`) dijalankan di Colab/Kaggle lewat
`notebooks/08_m3_llm_colab.ipynb`. Bagian lain murni Python dan bisa dicek lokal:
    python -m src.m3_llm_colab check            # cek parse + snap dengan jawaban gold
    python -m src.m3_llm_colab prompt [n]       # cetak prompt soal validation ke-n
"""
import math
import random
import re
import sys
import time

from src.data_utils import load_split

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
NO_ANSWER = "NULL"
N_SHOTS = 4                 # setengah answerable, setengah unanswerable
SHOT_SEED = 42
SHOT_MAX_WORDS = 80         # contoh few-shot diambil dari context pendek supaya prompt hemat
MAX_NEW_TOKENS = 64         # p99 panjang jawaban gold 29 kata
SNAP_MIN_F1 = 0.5           # batas kemiripan token untuk snap fuzzy

SYSTEM_PROMPT = (
    "Kamu adalah sistem tanya jawab membaca (reading comprehension) bahasa Indonesia.\n"
    "Aturan:\n"
    "1. Jawab HANYA berdasarkan teks bacaan yang diberikan.\n"
    "2. Jawaban harus disalin PERSIS dari teks bacaan: potongan teks yang tepat menjawab "
    "pertanyaan, tanpa mengubah ejaan, huruf besar-kecil, atau tanda baca. Biasanya pendek "
    "(nama, angka, tanggal, frasa), tetapi untuk pertanyaan mengapa/bagaimana bisa berupa "
    "klausa.\n"
    "3. Jangan menulis kalimat lengkap, penjelasan, atau awalan seperti 'Jawaban:'.\n"
    f"4. Jika jawabannya tidak tertulis di teks bacaan, tulis persis: {NO_ANSWER}\n"
    "Banyak pertanyaan sengaja dibuat mirip dengan isi teks padahal jawabannya tidak ada; "
    "periksa dengan teliti apakah teks benar-benar menyebutkan jawabannya."
)


def user_message(context, question):
    return f"Teks bacaan:\n{context}\n\nPertanyaan: {question}"


def select_shots(train, k=N_SHOTS, seed=SHOT_SEED, max_words=SHOT_MAX_WORDS):
    """k contoh few-shot dari train (setengah answerable, setengah unanswerable), context pendek.

    Deterministik untuk seed yang sama. Diambil dari train saja, jadi tidak ada kebocoran
    dari validation/test."""
    short = [x for x in train if len(x["context"].split()) <= max_words]
    ans = [x for x in short if not x["is_impossible"] and x["answers"]]
    imp = [x for x in short if x["is_impossible"]]
    rng = random.Random(seed)
    n_imp = k // 2
    shots = rng.sample(ans, k - n_imp) + rng.sample(imp, n_imp)
    rng.shuffle(shots)
    return shots


def shot_answer(x):
    return x["answers"][0]["text"] if (x["answers"] and not x["is_impossible"]) else NO_ANSWER


def build_messages(record, shots):
    """Daftar pesan chat (format `apply_chat_template`) untuk satu soal."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots:
        msgs.append({"role": "user", "content": user_message(s["context"], s["question"])})
        msgs.append({"role": "assistant", "content": shot_answer(s)})
    msgs.append({"role": "user", "content": user_message(record["context"], record["question"])})
    return msgs


# ---------------------------------------------------------------- post-processing

_PREFIX = re.compile(r"^\s*(jawaban(nya)?|answer)\s*[:：-]\s*", re.I)
_QUOTES = "\"'“”‘’`«»"


def parse_output(text):
    """Bersihkan output mentah LLM. Return string jawaban, atau '' jika penanda no-answer."""
    t = text.strip()
    t = t.splitlines()[0].strip() if t else ""          # ambil baris pertama saja
    t = _PREFIX.sub("", t).strip()
    # Penanda hanya jika seluruh output = penanda (boleh beda huruf/tanda baca), bukan jika
    # penanda hanya muncul di dalam jawaban.
    if " ".join(re.findall(r"\w+", t.casefold())) == NO_ANSWER.casefold():
        return ""
    if len(t) >= 2 and t[0] in _QUOTES and t[-1] in _QUOTES:
        t = t[1:-1].strip()
    return t


def _word_spans(text):
    return [(m.start(), m.end(), m.group().casefold()) for m in re.finditer(r"\w+", text)]


def _is_word(ch):
    return ch.isalnum() or ch == "_"


def _find_aligned(hay, needle):
    """Posisi pertama `needle` di `hay` yang tidak memotong kata (mis. "ya" di dalam "kaya"
    ditolak). -1 jika tidak ada."""
    i = hay.find(needle)
    while i >= 0:
        j = i + len(needle)
        left_ok = i == 0 or not (_is_word(hay[i - 1]) and _is_word(needle[0]))
        right_ok = j == len(hay) or not (_is_word(hay[j]) and _is_word(needle[-1]))
        if left_ok and right_ok:
            return i
        i = hay.find(needle, i + 1)
    return -1


def snap_to_context(answer, context, min_f1=SNAP_MIN_F1):
    """Paskan jawaban ke substring persis context.

    1. substring persis yang tidak memotong kata -> dipakai apa adanya;
    2. sama, tetapi tanpa membedakan huruf besar-kecil -> potongan asli context;
    3. substring persis walaupun memotong kata (~1% jawaban gold validation memotong kata,
       mis. "704km" dari "704km2"), lalu versi tanpa beda huruf besar-kecil;
    4. jendela kata di context dengan token F1 tertinggi terhadap jawaban (>= min_f1),
       dipotong dari awal kata pertama sampai akhir kata terakhir;
    5. selain itu '' (dianggap tidak menjawab).
    Return (jawaban, cara) dengan cara di
    {'empty', 'exact', 'casefold', 'exact_partial', 'casefold_partial', 'fuzzy', 'drop'}."""
    from collections import Counter

    a = answer.strip()
    if not a:
        return "", "empty"
    same_len = len(context.casefold()) == len(context) and len(a.casefold()) == len(a)
    if _find_aligned(context, a) >= 0:
        return a, "exact"
    if same_len:                                   # offset casefold sama dengan context asli
        i = _find_aligned(context.casefold(), a.casefold())
        if i >= 0:
            return context[i:i + len(a)], "casefold"
    if a in context:
        return a, "exact_partial"
    if same_len:
        i = context.casefold().find(a.casefold())
        if i >= 0:
            return context[i:i + len(a)], "casefold_partial"

    target = [w for _, _, w in _word_spans(a)]
    words = _word_spans(context)
    if not target or not words:
        return "", "drop"
    tc, n = Counter(target), len(target)
    best, best_f1 = None, 0.0
    for L in range(max(1, n - 3), n + 4):                    # panjang jendela di sekitar n
        for s in range(0, len(words) - L + 1):
            win = Counter(w for _, _, w in words[s:s + L])
            same = sum((win & tc).values())
            if same == 0:
                continue
            p, r = same / L, same / n
            f = 2 * p * r / (p + r)
            if f > best_f1:
                best, best_f1 = (words[s][0], words[s + L - 1][1]), f
    if best is None or best_f1 < min_f1:
        return "", "drop"
    return context[best[0]:best[1]], "fuzzy"


# Aturan gaya span dari jawaban gold TRAIN (4.491 soal answerable), bukan dari validation:
# - tidak ada gold yang diawali "adalah"/"ialah"/"pada tahun"; "merupakan" 2, "pada" 5;
# - " ialah " tidak pernah muncul di dalam gold, " adalah " hanya 32 (0,7%), sedangkan 547 gold
#   dimulai tepat setelah "adalah " di context (definisi: "X adalah <gold>").
# Uji coba LLM (100 soal validation pertama) sering menyertakan "X adalah ..." / "Pada tahun ...".
_COPULA_SPLIT = re.compile(r"\s(?:adalah|ialah)\s", re.I)
_LEAD = re.compile(r"^(?:(?:adalah|ialah|merupakan)\s+|pada\s+tahun\s+|(?:pada|tahun)\s+(?=\d))",
                   re.I)


def trim_span(text):
    """Potong span ke gaya gold. Hasil tetap substring dari `text` (jadi tetap substring context)."""
    t = text
    parts = _COPULA_SPLIT.split(t, maxsplit=1)
    if len(parts) == 2 and parts[1].strip():
        t = parts[1]
    while True:
        m = _LEAD.match(t)
        if not m or not t[m.end():].strip():
            break
        t = t[m.end():]
    return t.strip()


def diff_from_p(p_noans, eps=1e-6):
    """Skor 'menjawab' seperti diff di M2: log-odds tidak menulis penanda no-answer."""
    p = min(max(p_noans, eps), 1 - eps)
    return math.log((1 - p) / p)


def to_info(records, raw, trim=True):
    """raw: dict id -> {'output', 'p_noans'} -> info M2: id -> {'text', 'diff', 'snap'}.

    `trim=False` mematikan `trim_span` (untuk ablation)."""
    info = {}
    for x in records:
        r = raw[x["id"]]
        text, how = snap_to_context(parse_output(r["output"]), x["context"])
        if trim and text:
            text = trim_span(text)
        info[x["id"]] = {"text": text, "diff": diff_from_p(r["p_noans"]), "snap": how}
    return info


# ---------------------------------------------------------------- GPU (Colab/Kaggle)

def load_llm(model_id=DEFAULT_MODEL, four_bit=True):
    """Tokenizer + model. 4-bit NF4 (bitsandbytes) supaya model 7B muat di GPU T4 16 GB."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"                       # wajib untuk generasi batch decoder-only
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"device_map": "auto"}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    else:
        kw["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    return tok, model


MAX_BATCH_TOKENS = 10000    # batas (jumlah soal x panjang prompt terpanjang) per batch


def make_batches(lengths, batch_size, max_batch_tokens=MAX_BATCH_TOKENS):
    """Kelompokkan indeks (urut panjang prompt) menjadi batch dengan <= batch_size soal dan
    <= max_batch_tokens token (dihitung dari prompt terpanjang di batch, karena padding).

    Run validation pertama kehabisan memori GPU T4 pada batch 8 prompt ~2.400 token
    (median prompt 1.118 token); batas token membuat prompt panjang diproses per batch kecil."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > batch_size or (len(cur) + 1) * lengths[i] > max_batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def _generate_batch(prompts, tok, model, marker_id, max_new_tokens):
    """Generasi satu batch; jika CUDA out of memory, batch dibelah dua lalu diulang."""
    import torch

    enc = gen = None
    try:
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 return_dict_in_generate=True, output_scores=True,
                                 pad_token_id=tok.pad_token_id)
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
        enc = gen = None
        torch.cuda.empty_cache()
        h = len(prompts) // 2
        print(f"  OOM pada batch {len(prompts)} -> dibelah {h} + {len(prompts) - h}", flush=True)
        return (_generate_batch(prompts[:h], tok, model, marker_id, max_new_tokens)
                + _generate_batch(prompts[h:], tok, model, marker_id, max_new_tokens))
    p_first = torch.softmax(gen.scores[0].float(), dim=-1)[:, marker_id].tolist()
    texts = tok.batch_decode(gen.sequences[:, enc["input_ids"].shape[1]:],
                             skip_special_tokens=True)
    del gen, enc
    return list(zip(texts, p_first))


def generate(records, tok, model, shots, batch_size=8, max_new_tokens=MAX_NEW_TOKENS,
             log_every=20, max_batch_tokens=MAX_BATCH_TOKENS):
    """Generasi greedy batch. Return dict id -> {'output', 'p_noans'}.

    Soal diurutkan berdasarkan panjang prompt supaya padding per batch sedikit; ukuran batch
    dibatasi `batch_size` soal dan `max_batch_tokens` token (lihat `make_batches`)."""
    marker_id = tok.encode(NO_ANSWER, add_special_tokens=False)[0]
    prompts = [tok.apply_chat_template(build_messages(x, shots), tokenize=False,
                                       add_generation_prompt=True) for x in records]
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    batches = make_batches(lengths, batch_size, max_batch_tokens)
    out, t0 = {}, time.time()
    n_batches = len(batches)
    for b, idx in enumerate(batches):
        res = _generate_batch([prompts[i] for i in idx], tok, model, marker_id, max_new_tokens)
        for i, (text, p) in zip(idx, res):
            out[records[i]["id"]] = {"output": text, "p_noans": p}
        if log_every and ((b + 1) % log_every == 0 or b + 1 == n_batches):
            el = time.time() - t0
            print(f"batch {b + 1}/{n_batches} | {el / 60:.1f} menit | "
                  f"sisa ~{el / (b + 1) * (n_batches - b - 1) / 60:.1f} menit", flush=True)
    return out


def generate_resumable(records, tok, model, shots, path, chunk=200, **kw):
    """Seperti `generate`, tetapi hasil ditambahkan ke file .jsonl per potongan `chunk` soal.

    Jika runtime Colab/Kaggle putus, jalankan ulang: soal yang sudah ada di `path` dilewati.
    Return dict id -> {'output', 'p_noans'} untuk semua `records`."""
    import json
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    done[r["id"]] = {"output": r["output"], "p_noans": r["p_noans"]}
    todo = [x for x in records if x["id"] not in done]
    print(f"{path.name}: {len(done)} sudah ada, {len(todo)} akan digenerate", flush=True)
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        res = generate(part, tok, model, shots, **kw)
        with open(path, "a", encoding="utf-8") as fh:
            for x in part:
                fh.write(json.dumps({"id": x["id"], **res[x["id"]]}, ensure_ascii=False) + "\n")
        done.update(res)
        print(f"  tersimpan {min(s + chunk, len(todo))}/{len(todo)}", flush=True)
    return {x["id"]: done[x["id"]] for x in records}


# ---------------------------------------------------------------- cek lokal

def check(split="validation"):
    """Cek post-processing tanpa GPU: jawaban gold (dan variasinya) harus kembali persis."""
    from src.evaluate import evaluate

    records = load_split(split)
    variants = {
        "gold apa adanya": lambda a: a,
        "huruf kecil": lambda a: a.lower(),
        "berkutip + awalan": lambda a: f'Jawaban: "{a}"',
        "tanpa tanda baca": lambda a: re.sub(r"[^\w\s]", " ", a),
    }
    for name, f in variants.items():
        raw = {x["id"]: {"output": f(x["answers"][0]["text"]) if x["answers"] else NO_ANSWER,
                         "p_noans": 0.5} for x in records}
        info = to_info(records, raw)
        bad = [x["id"] for x in records if info[x["id"]]["text"]
               and info[x["id"]]["text"] not in x["context"]]
        hows = {}
        for d in info.values():
            hows[d["snap"]] = hows.get(d["snap"], 0) + 1
        score = evaluate(records, {i: d["text"] for i, d in info.items()})
        print(f"{name:20s} {score} | snap {hows} | bukan substring: {len(bad)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        check()
    elif cmd == "prompt":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        shots = select_shots(load_split("train"))
        for m in build_messages(load_split("validation")[n], shots):
            print(f"[{m['role']}]\n{m['content']}\n")
    else:
        sys.exit(f"perintah tidak dikenal: {cmd}")

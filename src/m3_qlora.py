"""M3-ft: LLM instruct + QLoRA (supervised fine-tuning) di train, lalu inferensi zero-shot.

Beda dengan M3-b (`src/m3_llm_4bit.py`, few-shot tanpa training): model dilatih di `train.jsonl`
dengan adapter LoRA di atas bobot 4-bit (QLoRA). Prompt, penanda no-answer `NULL`, generasi,
`p_noans`, dan post-processing sama persis dengan M3-b, hanya tanpa contoh few-shot.

Contoh latih = prompt chat M3-b tanpa shot (instruksi sistem + context + pertanyaan) dengan
jawaban assistant = teks gold pertama, atau `NULL` untuk soal tanpa jawaban. Loss hanya di token
jawaban (+ token penutup giliran assistant). Satu epoch, batch efektif ~16 soal, AdamW, warmup
linear lalu cosine. Batas waktu training (`max_hours`): kecepatan diukur pada step awal; jika satu
epoch diperkirakan melebihi batas, jumlah step dipotong supaya muat (step sudah diacak, jadi yang
dibuang adalah subset acak) dan jadwal LR menyesuaikan. Porsi data yang dipakai dicatat.

Bagian GPU dijalankan di Kaggle lewat `notebooks/22_m3_qlora_kaggle.ipynb`. Cek cepat di CPU
dengan model kecil: lihat `smoke()` (python -m src.m3_qlora smoke).
"""
import json
import math
import random
import sys
import time
from pathlib import Path

from src import m3_llm_4bit as M

MODEL_ID = M.DEFAULT_MODEL
MAX_LEN = 2048              # prompt + jawaban; contoh yang lebih panjang dibuang (dicatat jumlahnya)
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 2e-4
WARMUP_FRAC = 0.03
EXAMPLES_PER_STEP = 16      # batch efektif (jumlah soal per langkah optimizer)
MICRO_TOKENS = 4096         # batas (soal x panjang terpanjang) per micro-batch
MICRO_MAX_ROWS = 16
SEED = 42


# ---------------------------------------------------------------- data

def answer_end_text(tok):
    """Teks yang ditulis template chat setelah jawaban assistant (Qwen: '<|im_end|>').

    Diturunkan dari template supaya cocok dengan token yang menghentikan generasi."""
    msgs = [{"role": "user", "content": "q"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": "JAWAB"}], tokenize=False)
    assert full.startswith(prompt), "template chat: prompt bukan awalan percakapan lengkap"
    rest = full[len(prompt):]
    assert rest.startswith("JAWAB"), "template chat menyisipkan teks sebelum jawaban"
    end = rest[len("JAWAB"):].strip()
    assert end, "template chat tidak menulis penutup giliran assistant"
    return end


def encode_example(x, tok, end_text):
    """(token prompt, token target) untuk satu soal. Prompt = prompt inferensi zero-shot M3-b."""
    prompt = tok.apply_chat_template(M.build_messages(x, []), tokenize=False,
                                     add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(M.shot_answer(x) + end_text, add_special_tokens=False)["input_ids"]
    return p, t


def encode_train(records, tok, max_len=MAX_LEN):
    end_text = answer_end_text(tok)
    data, dropped = [], 0
    for x in records:
        p, t = encode_example(x, tok, end_text)
        if len(p) + len(t) > max_len:
            dropped += 1
            continue
        data.append((p, t))
    return data, dropped, end_text


def plan_steps(data, seed=SEED, examples_per_step=EXAMPLES_PER_STEP,
               micro_tokens=MICRO_TOKENS, micro_max_rows=MICRO_MAX_ROWS):
    """Micro-batch (indeks soal berpanjang mirip, hemat padding) dikelompokkan jadi langkah
    optimizer berisi >= examples_per_step soal. Urutan micro-batch diacak (seed tetap)."""
    lengths = [len(p) + len(t) for p, t in data]
    order = sorted(range(len(data)), key=lambda i: lengths[i])
    micro, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > micro_max_rows or (len(cur) + 1) * lengths[i] > micro_tokens):
            micro.append(cur)
            cur = []
        cur.append(i)
    if cur:
        micro.append(cur)
    random.Random(seed).shuffle(micro)
    steps, cur, n = [], [], 0
    for mb in micro:
        cur.append(mb)
        n += len(mb)
        if n >= examples_per_step:
            steps.append(cur)
            cur, n = [], 0
    if cur:
        steps.append(cur)
    return steps


def collate(data, idx, pad_id):
    """Left padding (jawaban selalu di ujung kanan, sama seperti saat generasi).

    Return input_ids, attention_mask, position_ids, labels (B, K) untuk K posisi terakhir,
    dengan -100 di posisi yang bukan token jawaban."""
    import torch

    seqs = [data[i][0] + data[i][1] for i in idx]
    tl = [len(data[i][1]) for i in idx]
    T, K = max(map(len, seqs)), max(tl)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    lab = torch.full((len(seqs), K), -100, dtype=torch.long)
    for r, (s, n) in enumerate(zip(seqs, tl)):
        ids[r, T - len(s):] = torch.tensor(s)
        att[r, T - len(s):] = 1
        lab[r, K - n:] = torch.tensor(s[-n:])
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids, att, pos, lab


# ---------------------------------------------------------------- model

def load_for_training(model_id=MODEL_ID, four_bit=True, dtype=None, init_adapter=None):
    """Tokenizer + model dasar (4-bit NF4 di GPU) + adapter LoRA yang bisa dilatih.

    `init_adapter`: folder adapter hasil run sebelumnya, untuk melanjutkan training (bukan adapter baru)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if four_bit:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    else:                                           # cek CPU dengan model kecil
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype or torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        print("adapter awal:", init_adapter, flush=True)
    else:
        cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                         target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    for p in model.parameters():                     # adapter dilatih di fp32 (stabil dengan fp16 AMP)
        if p.requires_grad:
            p.data = p.data.float()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameter dilatih: {n_train / 1e6:.1f} juta", flush=True)
    return tok, model


def to_inference(model):
    """Matikan gradient checkpointing dan aktifkan cache untuk generasi."""
    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    model.config.use_cache = True
    return model


def _forward_answer_logits(model, ids, att, pos, K):
    """Logit untuk memprediksi K token terakhir (B, K, V), tanpa membuat logit semua posisi."""
    try:
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K + 1)
        return out.logits[:, :-1]
    except TypeError:                                # versi transformers tanpa logits_to_keep
        out = model(input_ids=ids, attention_mask=att, position_ids=pos)
        return out.logits[:, -K - 1:-1]


# ---------------------------------------------------------------- training

def train(model, tok, data, out_dir, lr=LR, warmup_frac=WARMUP_FRAC, max_hours=None,
          measure_steps=10, log_every=10, save_every=100, seed=SEED, max_steps=None,
          micro_tokens=MICRO_TOKENS, start_step=0):
    """Satu epoch SFT. Return dict ringkasan (step, porsi data, loss, waktu).

    `max_hours`: batas waktu training; diperiksa setelah `measure_steps` step (lihat docstring modul).
    `max_steps`: potong jumlah step (untuk uji coba).
    `micro_tokens`: batas token per micro-batch (kecilkan untuk model besar; batch efektif tetap).
    `start_step`: lewati step awal rencana (yang sudah dipakai run sebelumnya, dengan seed dan
    `micro_tokens` sama), untuk melanjutkan training di soal yang belum pernah dilihat."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(p for p in model.parameters() if p.requires_grad).device
    use_amp = device.type == "cuda"
    steps = plan_steps(data, seed=seed, micro_tokens=micro_tokens)
    skipped = sum(len(mb) for st in steps[:start_step] for mb in st)
    steps = steps[start_step:]
    if max_steps:
        steps = steps[:max_steps]
    n_planned = len(steps)
    state = {"total": len(steps)}

    def lr_at(s):
        w = max(1, int(round(warmup_frac * state["total"])))
        if s < w:
            return (s + 1) / w
        prog = (s - w) / max(1, state["total"] - w)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad_id = tok.pad_token_id
    model.train()
    log_path = out_dir / "train_log.jsonl"
    log_f = open(log_path, "w", encoding="utf-8")
    t0, run_loss, run_tok, n_bad, s = time.time(), 0.0, 0, 0, 0
    used_examples = 0
    while s < state["total"]:
        mbs = steps[s]
        n_tok = sum(len(data[i][1]) for mb in mbs for i in mb)
        step_loss = 0.0
        for mb in mbs:
            ids, att, pos, lab = (t.to(device) for t in collate(data, mb, pad_id))
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = _forward_answer_logits(model, ids, att, pos, lab.shape[1])
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), lab.reshape(-1),
                                   ignore_index=-100, reduction="sum") / n_tok
            scaler.scale(loss).backward()
            step_loss += loss.item()
        if not math.isfinite(step_loss):
            n_bad += 1
            if n_bad > 20:
                raise RuntimeError("loss tidak hingga di > 20 step: hentikan dan periksa (fp16 overflow?)")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        used_examples += sum(len(mb) for mb in mbs)
        if math.isfinite(step_loss):
            run_loss += step_loss * n_tok
            run_tok += n_tok
        s += 1
        el = time.time() - t0
        if s == measure_steps and max_hours:
            per = el / s
            need = per * n_planned / 3600
            if need > max_hours:
                new_total = max(s + 1, int(max_hours * 3600 / per))
                print(f"perkiraan 1 epoch {need:.2f} jam > batas {max_hours} jam: "
                      f"step dipotong {n_planned} -> {new_total}", flush=True)
                state["total"] = new_total
            else:
                print(f"perkiraan 1 epoch {need:.2f} jam (batas {max_hours} jam): semua step dipakai",
                      flush=True)
        rec = {"step": s, "loss": step_loss, "lr": sched.get_last_lr()[0], "menit": el / 60,
               "soal": used_examples}
        log_f.write(json.dumps(rec) + "\n")
        if s % log_every == 0 or s == state["total"]:
            avg = run_loss / max(1, run_tok)
            print(f"step {s}/{state['total']} | loss {avg:.4f} | lr {rec['lr']:.2e} | "
                  f"{el / 60:.1f} menit | sisa ~{el / s * (state['total'] - s) / 60:.1f} menit",
                  flush=True)
            run_loss, run_tok = 0.0, 0
            log_f.flush()
        if save_every and s % save_every == 0 and s < state["total"]:
            model.save_pretrained(out_dir / "adapter")
    log_f.close()
    model.save_pretrained(out_dir / "adapter")
    summary = {"step_direncanakan": n_planned, "step_dipakai": state["total"],
               "soal_dipakai": used_examples, "soal_tersedia": len(data),
               "porsi_data": used_examples / max(1, len(data)), "menit": (time.time() - t0) / 60,
               "step_loss_tidak_hingga": n_bad, "start_step": start_step, "soal_dilewati": skipped}
    json.dump(summary, open(out_dir / "train_summary.json", "w"), indent=2)
    print("training selesai:", summary, flush=True)
    return summary


# ---------------------------------------------------------------- cek CPU

def smoke(model_id="Qwen/Qwen2.5-0.5B-Instruct", n_train=48, n_val=8, steps=6):
    """Cek ujung ke ujung di CPU: encode, collate, beberapa step training (loss harus turun pada
    batch yang sama diulang), simpan adapter, generasi zero-shot, post-processing."""
    import tempfile

    import torch

    from src.data_utils import load_split

    train_recs = load_split("train")[:n_train]
    val_recs = load_split("validation")[:n_val]
    tok, model = load_for_training(model_id, four_bit=False)
    data, dropped, end_text = encode_train(train_recs, tok)
    print("penutup jawaban:", repr(end_text), "| dibuang:", dropped)
    p, t = data[0]
    print("ujung prompt:", repr(tok.decode(p[-6:])), "| target:", repr(tok.decode(t)))
    ids, att, pos, lab = collate(data, [0, 1, 2], tok.pad_token_id)
    for r in range(3):                               # label = token target persis, di ujung kanan
        got = [v for v in lab[r].tolist() if v != -100]
        assert got == data[r][1], (got, data[r][1])
        assert ids[r, -len(got):].tolist() == got
    # logit via logits_to_keep harus sama dengan logit penuh
    model.eval()
    with torch.no_grad():
        a = _forward_answer_logits(model, ids, att, pos, lab.shape[1])
        full = model(input_ids=ids, attention_mask=att, position_ids=pos).logits[:, -lab.shape[1] - 1:-1]
    print("selisih maks logits_to_keep vs penuh:", float((a - full).abs().max()))
    with tempfile.TemporaryDirectory() as d:
        # overfit satu langkah yang sama berulang: loss harus turun
        import torch.nn.functional as F
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=1e-4)
        model.train()
        losses = []
        for _ in range(steps):
            logits = _forward_answer_logits(model, ids, att, pos, lab.shape[1])
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), lab.reshape(-1),
                                   ignore_index=-100)
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(round(loss.item(), 4))
        print("loss overfit batch sama:", losses)
        assert losses[-1] < losses[0]
        summ = train(model, tok, data, d, max_steps=2, log_every=1, save_every=0)
        assert (Path(d) / "adapter" / "adapter_config.json").exists()
        print("isi adapter:", sorted(x.name for x in (Path(d) / "adapter").iterdir()))
    to_inference(model)
    raw = M.generate(val_recs, tok, model, [], batch_size=4, max_new_tokens=16, log_every=0)
    info = M.to_info(val_recs, raw, trim=False)
    for x in val_recs[:4]:
        print("-", x["question"][:50], "| out:", repr(raw[x["id"]]["output"][:40]),
              "| p_noans %.3f" % raw[x["id"]]["p_noans"], "| text:", repr(info[x["id"]]["text"][:40]))
    print("SMOKE OK")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "smoke":
        smoke()
    else:
        sys.exit(f"perintah tidak dikenal: {cmd}")

"""M3 Fase 37: Qwen3 dengan mode thinking (penalaran sebelum menjawab), dipakai notebook 150 dan 151.

Prompt, contoh few-shot (fs2), dan pemetaan ke potongan context SAMA dengan `src/m3_qwen35.py`
(Qwen3-14B fs2, Fase 12); satu-satunya perubahan adalah `enable_thinking=True` di chat template, sehingga model
menulis `<think> ... </think>` lalu jawaban.

Keluaran mentah dipecah oleh `split_thinking`:
- ada `</think>`  -> penalaran = teks sebelum penanda, jawaban = teks sesudahnya (lalu `to_context_span`);
- tidak ada `</think>` (penalaran terpotong oleh batas token) -> jenis "terpotong", jawaban kosong.
  Di file submission (notebook 151), soal "terpotong" atau "dibuang" memakai jawaban file dasar, bukan kosong.
"""
from src import m3_qwen35 as L

THINK_END = "</think>"


def prompt_text_thinking(tokenizer, messages):
    """String prompt lewat chat template dengan mode thinking aktif."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)


def split_thinking(text):
    """Return (penalaran, jawaban, selesai). `selesai` False bila `</think>` tidak ada (terpotong)."""
    text = text or ""
    if THINK_END not in text:
        return text.replace("<think>", "").strip(), "", False
    head, tail = text.rsplit(THINK_END, 1)
    return head.replace("<think>", "").strip(), tail.strip(), True


def to_answer(raw, context):
    """Keluaran mentah thinking -> (jawaban, jenis, penalaran). Jenis sama dengan `L.to_context_span`, ditambah
    "terpotong"."""
    reasoning, answer, done = split_thinking(raw)
    if not done:
        return "", "terpotong", reasoning
    ans, kind = L.to_context_span(answer, context)
    return ans, kind, reasoning

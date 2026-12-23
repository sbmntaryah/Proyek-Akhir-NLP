"""M2 final: latih satu anggota ensemble di train + validation penuh, lalu prediksi test.

Resep per model sama dengan ensemble 3 model (validation 81,85); yang berubah hanya data latih dan
pengambilan model di akhir epoch 3 (tidak ada validation tersisa untuk memilih epoch).

    python -m src.m2_full xl42 --out <folder>          # juga: xl13, mdb
    python -m src.m2_full xl42 --out <folder> --smoke <model kecil>   # tes pipeline di CPU
"""
import argparse
import json
import os
import time

MEMBERS = {
    "xl42": dict(model="deepset/xlm-roberta-large-squad2", lr=1.5e-5, batch=4, grad_acc=8, grad_ckpt=True, seed=42),
    "xl13": dict(model="deepset/xlm-roberta-large-squad2", lr=1.5e-5, batch=4, grad_acc=8, grad_ckpt=True, seed=13),
    "mdb": dict(model="timpal0l/mdeberta-v3-base-squad2", lr=3e-5, batch=8, grad_acc=4, grad_ckpt=False, seed=42),
}
EPOCHS = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("member", choices=list(MEMBERS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", help="model kecil: 32 soal, 1 epoch, tanpa fp16")
    a = ap.parse_args()

    import torch
    from transformers import (AutoModelForQuestionAnswering, AutoTokenizer, Trainer,
                              TrainingArguments, default_data_collator, set_seed)

    from src import m2_qa as M
    from src.baseline_empty import write_predictions
    from src.data_utils import load_split
    from src.m2_trainval import save_candidates

    c = MEMBERS[a.member]
    name = a.smoke or c["model"]
    train, val, test = (load_split(s) for s in ("train", "validation", "test"))
    if a.smoke:
        train, val, test = train[:24], val[:8], test[:8]
    # test tidak boleh ikut dilatih, dan tidak boleh membawa label
    assert not {x["id"] for x in train + val} & {x["id"] for x in test}
    assert not any(x.get("answers") for x in test)

    set_seed(c["seed"])
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    ds = M.train_dataset(train + val, tok)
    set_seed(c["seed"])
    model = AutoModelForQuestionAnswering.from_pretrained(name, num_labels=2)
    args = TrainingArguments(
        output_dir=f"/tmp/trainer_{a.member}", seed=c["seed"], learning_rate=c["lr"],
        num_train_epochs=1 if a.smoke else EPOCHS, per_device_train_batch_size=c["batch"],
        gradient_accumulation_steps=c["grad_acc"], warmup_steps=0.1, weight_decay=0.01,
        lr_scheduler_type="linear", fp16=not a.smoke, gradient_checkpointing=c["grad_ckpt"],
        eval_strategy="no", save_strategy="no", logging_steps=50, report_to="none",
        disable_tqdm=True, use_cpu=bool(a.smoke))
    print(a.member, name, "| soal latih", len(train + val), "| window", len(ds), flush=True)
    t0 = time.time()
    res = Trainer(model=model, args=args, train_dataset=ds, data_collator=default_data_collator).train()
    minutes = (time.time() - t0) / 60
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(f"{a.out}/model_{a.member}")
    tok.save_pretrained(f"{a.out}/model_{a.member}")

    info = {"member": a.member, **c, "epochs": EPOCHS, "n_train": len(train + val), "windows": len(ds),
            "train_loss": res.metrics["train_loss"], "menit": round(minutes, 1),
            "torch": torch.__version__}
    for split, recs in (("validation", val), ("test", test)):
        enc = M.prepare_eval_features(recs, tok)
        s, e = M.predict_logits(model, enc, batch_size=32)
        save_candidates(M.span_candidates(recs, enc, s, e), f"{a.out}/cands_{a.member}_{split}.json")
        out = M.postprocess(recs, enc, s, e)
        write_predictions(M.apply_threshold(out, 0.0), f"{a.out}/{a.member}_{split}_thr0.csv")
        if split == "validation":      # ikut dilatih: hanya cek pipeline, BUKAN performa
            sc = M.scores_at(M.outcome_table(recs, out), 0.0)
            info["cek_validation_dilatih"] = {k: float(sc[k]) for k in ("EM_semua", "F1_semua")}
    json.dump(info, open(f"{a.out}/config_{a.member}.json", "w"), indent=1)
    print("SELESAI", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
=====================================================================
run_tapt.py  -- Task-Adaptive Pretraining (continued MLM)
=====================================================================
Melanjutkan MLM pada teks domain agar encoder mengenal pola bahasa
Aceh sebelum fine-tuning. Untuk dataset AcehX, sumber TAPT terbaik
adalah korpus MLM AcehX (~41 ribu kalimat) -- besar & sangat sesuai
domain. Untuk NusaX, gunakan teks NusaX tanpa label.

Contoh:
  # TAPT untuk eksperimen AcehX (pakai korpus AcehX 41k)
  python scripts/run_tapt.py --model_name xlm-roberta-large \
      --corpus ../AcehX/datasets/MLM/AcehX_Corpus.txt \
      --out_dir outputs/tapt_acehx --epochs 5

  # TAPT untuk eksperimen NusaX (pakai teks NusaX tanpa label)
  python scripts/run_tapt.py --model_name xlm-roberta-large \
      --nusax_dir data/nusax_sentiment \
      --out_dir outputs/tapt_nusax --epochs 5
=====================================================================
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForMaskedLM,
                          DataCollatorForLanguageModeling,
                          get_linear_schedule_with_warmup)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_corpus(corpus, nusax_dir):
    texts = []
    if corpus and os.path.exists(corpus):
        with open(corpus, encoding="utf-8") as f:
            texts += [l.strip() for l in f if l.strip()]
    if nusax_dir and os.path.isdir(nusax_dir):
        for split in ["train.csv", "valid.csv", "test.csv"]:
            p = os.path.join(nusax_dir, split)
            if os.path.exists(p):
                texts += pd.read_csv(p)["text"].astype(str).tolist()
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="xlm-roberta-large")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--nusax_dir", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--mlm_prob", type=float, default=0.15)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=96)
    a = ap.parse_args()

    if not torch.cuda.is_available() and os.environ.get("ALLOW_CPU") != "1":
        raise SystemExit(
            "\n[FATAL] CUDA tidak terdeteksi -> TAPT akan jalan di CPU (berjam-jam).\n"
            "  Perbaiki torch, mis.: pip uninstall -y torch && "
            "pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121\n"
            "  (paksa CPU bila benar-benar mau: export ALLOW_CPU=1)\n")

    texts = load_corpus(a.corpus, a.nusax_dir)
    if not texts:
        raise SystemExit("Korpus TAPT kosong. Beri --corpus atau --nusax_dir yang valid.")
    print(f"[TAPT] {len(texts)} kalimat | base={a.model_name}")
    os.makedirs(a.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model_name)
    mlm = AutoModelForMaskedLM.from_pretrained(a.model_name).to(DEVICE)
    enc = tok(texts, truncation=True, max_length=a.max_length,
              padding="max_length", return_tensors="pt")

    class DS(Dataset):
        def __len__(self): return enc["input_ids"].size(0)
        def __getitem__(self, i):
            return {"input_ids": enc["input_ids"][i],
                    "attention_mask": enc["attention_mask"][i]}

    coll = DataCollatorForLanguageModeling(tok, mlm_probability=a.mlm_prob)
    loader = DataLoader(DS(), batch_size=a.batch_size, shuffle=True,
                        collate_fn=coll, num_workers=2)
    opt = torch.optim.AdamW(mlm.parameters(), lr=a.lr, weight_decay=0.01)
    total = len(loader) * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    mlm.train(); step = 0
    for ep in range(a.epochs):
        run = 0.0; n = 0
        for b in loader:
            ids = b["input_ids"].to(DEVICE); am = b["attention_mask"].to(DEVICE)
            lbl = b["labels"].to(DEVICE); opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = mlm(input_ids=ids, attention_mask=am, labels=lbl)
            scaler.scale(out.loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mlm.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            run += out.loss.item() * ids.size(0); n += ids.size(0); step += 1
            if step % 50 == 0:
                print(f"  ep{ep+1} step{step} loss={out.loss.item():.4f}")
        print(f"  ep{ep+1} mean_loss={run/max(n,1):.4f}")

    mlm.save_pretrained(a.out_dir); tok.save_pretrained(a.out_dir)
    print(f"[TAPT] saved -> {a.out_dir}")


if __name__ == "__main__":
    main()

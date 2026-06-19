#!/usr/bin/env python
"""
=====================================================================
eval_released.py
=====================================================================
Evaluasi model rilisan (mis. AcehXBERT-sentiment dari HuggingFace)
APA ADANYA di test set tertentu -- tanpa latih ulang. Ini untuk
mengisi sel "model orang lain di test set yang sama" pada matriks
apple-to-apple.

CATATAN label-mapping: urutan id->label tiap model rilisan bisa beda.
Script mencoba membaca config.id2label model; kalau tidak yakin,
gunakan --label_order untuk memaksa urutan (mis. "negative,neutral,positive").
Selalu cek angka per-kelas di output untuk memastikan pemetaan benar.

Contoh:
  python scripts/eval_released.py \
      --hf_model doniNlp/AcehXBERT-sentiment \
      --dataset acehx --tag acehxbert_on_acehx

  python scripts/eval_released.py \
      --hf_model doniNlp/AcehXBERT-sentiment \
      --dataset nusax --tag acehxbert_on_nusax
=====================================================================
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import json, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
DATASET_DIR = {"acehx": "data/acehx_sentiment", "nusax": "data/nusax_sentiment"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_label_map(model, forced):
    """Petakan index output model -> nama label kanonik kita."""
    if forced:
        order = [x.strip().lower() for x in forced.split(",")]
        return {i: order[i] for i in range(len(order))}
    id2label = getattr(model.config, "id2label", None) or {}
    out = {}
    for i, name in id2label.items():
        n = str(name).strip().lower()
        for canon in LABEL2ID:
            if canon[:3] in n or n in canon:
                out[int(i)] = canon
    if len(out) == model.config.num_labels:
        return out
    # fallback umum
    return {0: "negative", 1: "neutral", 2: "positive"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_model", required=True)
    ap.add_argument("--dataset", choices=["acehx", "nusax"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--label_order", default="")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--out_root", default="outputs")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(DATASET_DIR[a.dataset], "test.csv"))
    df.columns = [c.lower() for c in df.columns]
    y = df["label"].str.lower().map(LABEL2ID).values

    tok = AutoTokenizer.from_pretrained(a.hf_model)
    model = AutoModelForSequenceClassification.from_pretrained(a.hf_model).to(DEVICE).eval()
    idx2canon = build_label_map(model, a.label_order)
    print(f"[eval_released] {a.hf_model} | num_labels={model.config.num_labels} "
          f"| mapping={idx2canon}")

    preds = []
    texts = df["text"].astype(str).tolist()
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i+32], truncation=True, max_length=a.max_length,
                      padding=True, return_tensors="pt").to(DEVICE)
            logit = model(**enc).logits
            for p in logit.argmax(-1).cpu().tolist():
                preds.append(LABEL2ID[idx2canon[int(p)]])
    preds = np.array(preds)

    f1 = f1_score(y, preds, average="macro"); acc = accuracy_score(y, preds)
    print(f"\n  {a.hf_model} @ {a.dataset}-test  macro-F1={f1:.4f}  acc={acc:.4f}")
    print(classification_report(y, preds, target_names=["neg", "neu", "pos"], digits=4))

    run_dir = os.path.join(a.out_root, a.tag)
    os.makedirs(run_dir, exist_ok=True)
    pd.DataFrame({"text": texts,
                  "label": df["label"].str.lower().tolist(),
                  "pred": [list(LABEL2ID)[p] for p in preds]}).to_csv(
        os.path.join(run_dir, "test_predictions.csv"), index=False)
    np.savetxt(os.path.join(run_dir, "confusion.csv"),
               confusion_matrix(y, preds), fmt="%d", delimiter=",")
    json.dump({"hf_model": a.hf_model, "dataset": a.dataset,
               "f1": f1, "accuracy": acc, "mapping": idx2canon},
              open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    print(f"  saved -> {run_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
=====================================================================
train_eval.py  -- inti eksperimen apple-to-apple
=====================================================================
SATU script untuk SEMUA model dan SEMUA dataset, resep identik.
Itulah kunci apple-to-apple: yang berubah hanya --model_name dan
--dataset; pipeline pelatihan & evaluasi persis sama.

Resep (sama seperti train_acehnese_final.py Anda, tanpa joint-lintas-
korpus supaya benar-benar fair pada satu dataset):
  - encoder transformer apa pun (XLM-R Large / NusaBERT / IndoBERT / AcehXBERT)
  - [CLS] pooling (bukan mean -> menghindari bug padding)
  - label smoothing + R-Drop
  - opsi mulai dari checkpoint TAPT
  - multi-seed, mean +/- std, bootstrap CI 95%
  - menyimpan test_predictions.csv + metrik untuk analisis & figur

PENTING soal kejujuran:
  Script ini MELAPORKAN apa pun angka yang keluar. Tidak ada angka
  yang dipatok. Kalau hasilnya tinggi, itu karena resep + data, dan
  bisa direproduksi siapa pun. Itulah yang membuatnya tahan review.

Contoh:
  # metode Anda di dataset AcehX
  python scripts/train_eval.py --dataset acehx --model_name xlm-roberta-large \
      --tapt_dir outputs/tapt_acehx --stage all --tag ours_acehx

  # baseline NusaBERT-Large, resep & split identik, di dataset AcehX
  python scripts/train_eval.py --dataset acehx --model_name LazarusNLP/NusaBERT-large \
      --stage all --tag nusabert_acehx

  # ablation satu-seed
  python scripts/train_eval.py --dataset acehx --model_name xlm-roberta-large \
      --tapt_dir outputs/tapt_acehx --stage ablation --tag ablation_acehx
=====================================================================
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import json, argparse, random
from dataclasses import dataclass, asdict, field
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import (AutoTokenizer, AutoModel,
                          get_linear_schedule_with_warmup, set_seed)
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_DIR = {"acehx": "data/acehx_sentiment", "nusax": "data/nusax_sentiment"}


def require_gpu():
    """Hentikan kalau GPU tak terdeteksi, kecuali ALLOW_CPU=1.
    Mencegah training XLM-R Large diam-diam jalan di CPU (berjam-jam sia-sia)."""
    if not torch.cuda.is_available() and os.environ.get("ALLOW_CPU") != "1":
        raise SystemExit(
            "\n[FATAL] CUDA tidak terdeteksi -> akan jalan di CPU (sangat lambat).\n"
            "  Cek: python -c \"import torch; print(torch.cuda.is_available())\"\n"
            "  Kemungkinan torch salah build CUDA. Perbaiki, mis.:\n"
            "    pip uninstall -y torch && pip install torch==2.4.1 "
            "--index-url https://download.pytorch.org/whl/cu121\n"
            "  Kalau memang sengaja mau CPU (tidak disarankan): export ALLOW_CPU=1\n")


@dataclass
class Cfg:
    dataset: str = "acehx"
    model_name: str = "xlm-roberta-large"
    tapt_dir: str = ""           # kalau diisi & valid, dipakai sebagai base
    max_length: int = 96
    num_labels: int = 3
    seed: int = 42
    n_seeds: int = 5
    epochs: int = 25
    patience: int = 5
    batch_size: int = 16
    eval_batch_size: int = 32
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.1
    max_grad_norm: float = 1.0
    lambda_rdrop: float = 0.5
    use_rdrop: bool = True
    fp16: bool = True
    out_root: str = "outputs"
    tag: str = "run"


# --------------------------------------------------------------------
def read_split(dataset, split):
    fname = {"train": "train.csv", "validation": "valid.csv",
             "valid": "valid.csv", "test": "test.csv"}[split]
    df = pd.read_csv(os.path.join(DATASET_DIR[dataset], fname))
    df.columns = [c.lower() for c in df.columns]
    df["label_id"] = df["label"].str.lower().map(LABEL2ID)
    return df.dropna(subset=["label_id"]).reset_index(drop=True)


class SentDS(Dataset):
    def __init__(self, df, tok, max_len):
        self.t = df["text"].astype(str).tolist()
        self.y = df["label_id"].astype(int).tolist()
        self.tok = tok; self.max_len = max_len

    def __len__(self): return len(self.t)

    def __getitem__(self, i):
        enc = self.tok(self.t[i], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "label": torch.tensor(self.y[i], dtype=torch.long)}


class Model(nn.Module):
    def __init__(self, base, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Sequential(nn.Linear(h, h), nn.Tanh(),
                                  nn.Dropout(0.1), nn.Linear(h, num_labels))

    def forward(self, ids, am):
        out = self.encoder(input_ids=ids, attention_mask=am, return_dict=True)
        return self.head(self.drop(out.last_hidden_state[:, 0, :]))   # [CLS]


def rdrop(l1, l2):
    p1, p2 = F.log_softmax(l1, -1), F.log_softmax(l2, -1)
    return 0.5 * (F.kl_div(p1, p2.exp(), reduction="batchmean") +
                  F.kl_div(p2, p1.exp(), reduction="batchmean"))


@torch.no_grad()
def evaluate(model, loader):
    model.eval(); LO, LA = [], []
    for b in loader:
        logits = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE))
        LO.append(logits.cpu()); LA.append(b["label"])
    logits = torch.cat(LO).numpy(); labels = torch.cat(LA).numpy()
    preds = logits.argmax(-1)
    return {"f1": f1_score(labels, preds, average="macro"),
            "accuracy": accuracy_score(labels, preds),
            "preds": preds, "labels": labels, "logits": logits}


def bootstrap_ci(labels, preds, n=2000, seed=0):
    rng = np.random.RandomState(seed); f = []
    for _ in range(n):
        idx = rng.randint(0, len(labels), len(labels))
        f.append(f1_score(labels[idx], preds[idx], average="macro"))
    f = np.array(f)
    return float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))


def resolve_base(cfg, use_tapt=True):
    if use_tapt and cfg.tapt_dir and os.path.exists(os.path.join(cfg.tapt_dir, "config.json")):
        return cfg.tapt_dir
    return cfg.model_name


def train_one(cfg, ablation="full", use_tapt=True):
    set_seed(cfg.seed)
    base = resolve_base(cfg, use_tapt and ablation != "no_tapt" and ablation != "ce_only")
    use_rdrop = cfg.use_rdrop and ablation not in ("no_rdrop", "ce_only")
    print(f"\n=== {cfg.tag} | {cfg.dataset} | base={base} | ablation={ablation} | seed={cfg.seed} ===")

    tok = AutoTokenizer.from_pretrained(base)
    model = Model(base, cfg.num_labels).to(DEVICE)

    df_tr, df_va, df_te = (read_split(cfg.dataset, "train"),
                           read_split(cfg.dataset, "valid"),
                           read_split(cfg.dataset, "test"))
    tl = DataLoader(SentDS(df_tr, tok, cfg.max_length), batch_size=cfg.batch_size,
                    shuffle=True, num_workers=2)
    vl = DataLoader(SentDS(df_va, tok, cfg.max_length), batch_size=cfg.eval_batch_size, num_workers=2)
    xl = DataLoader(SentDS(df_te, tok, cfg.max_length), batch_size=cfg.eval_batch_size, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = len(tl) * cfg.epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * cfg.warmup_ratio), total)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16)

    best_f1, best_state, noimp = -1, None, 0
    for ep in range(cfg.epochs):
        model.train()
        for b in tl:
            ids = b["input_ids"].to(DEVICE); am = b["attention_mask"].to(DEVICE)
            y = b["label"].to(DEVICE); opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=cfg.fp16, dtype=torch.bfloat16):
                l1 = model(ids, am)
                l_rd = rdrop(l1, model(ids, am)) if use_rdrop else torch.tensor(0., device=DEVICE)
                loss = F.cross_entropy(l1, y, label_smoothing=cfg.label_smoothing) \
                       + cfg.lambda_rdrop * l_rd
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(opt); scaler.update(); sch.step()
        v = evaluate(model, vl)
        print(f"  ep{ep+1:02d} val_f1={v['f1']:.4f} val_acc={v['accuracy']:.4f}")
        if v["f1"] > best_f1:
            best_f1 = v["f1"]; noimp = 0
            best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        else:
            noimp += 1
            if noimp >= cfg.patience:
                print(f"  early stop ep{ep+1}"); break

    if best_state: model.load_state_dict(best_state)

    # --- simpan model lengkap (encoder+head) bila diminta lewat env ---
    _sdir = os.environ.get("SAVE_MODEL_DIR", "")
    if _sdir:
        os.makedirs(_sdir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(_sdir, "pytorch_model.bin"))
        model.encoder.config.save_pretrained(_sdir)
        tok.save_pretrained(_sdir)
        json.dump({"base_used": base, "num_labels": cfg.num_labels,
                   "max_length": cfg.max_length, "pooling": "cls",
                   "head": "linear-tanh-dropout-linear", "id2label": ID2LABEL},
                  open(os.path.join(_sdir, "ours_meta.json"), "w"), indent=2)
        print(f"[save] model lengkap (encoder+head) -> {_sdir}")
    t = evaluate(model, xl)
    lo, hi = bootstrap_ci(t["labels"], t["preds"], seed=cfg.seed)
    t["ci_low"], t["ci_high"] = lo, hi
    print(f"  TEST f1={t['f1']:.4f} acc={t['accuracy']:.4f} 95%CI=[{lo:.4f},{hi:.4f}]")
    print(classification_report(t["labels"], t["preds"],
                                target_names=["neg", "neu", "pos"], digits=4))

    run_dir = os.path.join(cfg.out_root, f"{cfg.tag}_{ablation}_seed{cfg.seed}")
    os.makedirs(run_dir, exist_ok=True)
    pd.DataFrame({"text": df_te["text"].tolist(),
                  "label": [ID2LABEL[int(x)] for x in t["labels"]],
                  "pred": [ID2LABEL[int(x)] for x in t["preds"]],
                  "p_neg": t["logits"][:, 0], "p_neu": t["logits"][:, 1],
                  "p_pos": t["logits"][:, 2]}).to_csv(
        os.path.join(run_dir, "test_predictions.csv"), index=False)
    np.savetxt(os.path.join(run_dir, "confusion.csv"),
               confusion_matrix(t["labels"], t["preds"]), fmt="%d", delimiter=",")
    meta = asdict(cfg); meta.update({"base_used": base, "ablation": ablation,
                                     "f1": t["f1"], "accuracy": t["accuracy"],
                                     "ci_low": lo, "ci_high": hi})
    json.dump(meta, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["acehx", "nusax"], default="acehx")
    ap.add_argument("--model_name", default="xlm-roberta-large")
    ap.add_argument("--tapt_dir", default="")
    ap.add_argument("--stage", choices=["single", "ablation", "all"], default="all")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--no_tapt", action="store_true")
    a = ap.parse_args()
    require_gpu()
    cfg = Cfg(dataset=a.dataset, model_name=a.model_name, tapt_dir=a.tapt_dir,
              tag=a.tag, seed=a.seed, n_seeds=a.n_seeds, out_root=a.out_root)
    os.makedirs(cfg.out_root, exist_ok=True)
    use_tapt = not a.no_tapt

    if a.stage == "single":
        train_one(cfg, "full", use_tapt)

    elif a.stage == "ablation":
        rows = []
        for ab in ["full", "no_tapt", "no_rdrop", "ce_only"]:
            t = train_one(Cfg(**asdict(cfg)), ab, use_tapt)
            rows.append({"ablation": ab, "f1": t["f1"], "acc": t["accuracy"],
                         "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(cfg.out_root, f"{cfg.tag}_ablation.csv"), index=False)
        print("\nABLATION:\n", df.to_string(index=False))

    elif a.stage == "all":
        rows = []
        for s in range(cfg.n_seeds):
            c = Cfg(**asdict(cfg)); c.seed = 42 + s
            t = train_one(c, "full", use_tapt)
            rows.append({"seed": c.seed, "f1": t["f1"], "acc": t["accuracy"],
                         "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
        df = pd.DataFrame(rows)
        summary = {"seed": "mean/std",
                   "f1": f"{df.f1.mean():.4f}+/-{df.f1.std():.4f}",
                   "acc": f"{df.acc.mean():.4f}+/-{df.acc.std():.4f}",
                   "ci_low": "", "ci_high": ""}
        df.to_csv(os.path.join(cfg.out_root, f"{cfg.tag}_multiseed.csv"), index=False)
        print("\nMULTI-SEED:\n", df.to_string(index=False))
        print(f"\n  MEAN macro-F1 = {df.f1.mean():.4f} +/- {df.f1.std():.4f}"
              f"  (best={df.f1.max():.4f}, worst={df.f1.min():.4f})")
        json.dump(summary, open(os.path.join(cfg.out_root, f"{cfg.tag}_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
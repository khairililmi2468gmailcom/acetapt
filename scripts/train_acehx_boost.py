#!/usr/bin/env python
"""
=====================================================================
train_acehx_boost.py  -- KHUSUS AcehX, usaha menaikkan macro-F1
=====================================================================
Hanya melatih di AcehX. Memakai ulang checkpoint TAPT yang sudah ada
(outputs/tapt_acehx), jadi TIDAK perlu TAPT/baseline lain lagi.

Teknik (semua sah & standar; tidak ada angka yang dipatok):
  - TANPA R-Drop          (ablation Anda: R-Drop merugikan di AcehX)
  - class-weighted loss   (kelas timpang -> bantu macro-F1)
  - layer-wise LR decay   (LLRD, standar untuk XLM-R Large)
  - ensemble antar-seed   (rata-rata probabilitas -> naik di test kecil)
  - kalibrasi ambang per-kelas di VALIDASI (opsional, --calibrate)

Script melaporkan APA ADANYA: mean+/-std per seed, hasil ENSEMBLE,
dan (opsional) hasil ensemble setelah kalibrasi. Tidak ada yang dikunci.

Contoh:
  python scripts/train_acehx_boost.py \
      --tapt_dir outputs/tapt_acehx --tag boost_acehx --calibrate

Bandingkan dengan: AcehXBERT rilisan = 0,825 ; metode lama Anda = 0,791.
=====================================================================
"""
import os, re, json, argparse, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModel,
                          get_linear_schedule_with_warmup, set_seed)
from sklearn.metrics import f1_score, accuracy_score, classification_report

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA = "data/acehx_sentiment"


def read_split(split):
    fn = {"train": "train.csv", "valid": "valid.csv", "test": "test.csv"}[split]
    df = pd.read_csv(os.path.join(DATA, fn))
    df.columns = [c.lower() for c in df.columns]
    df["label_id"] = df["label"].str.lower().map(LABEL2ID)
    return df.dropna(subset=["label_id"]).reset_index(drop=True)


class DS(Dataset):
    def __init__(self, df, tok, max_len):
        self.t = df["text"].astype(str).tolist()
        self.y = df["label_id"].astype(int).tolist()
        self.tok = tok; self.max_len = max_len
    def __len__(self): return len(self.t)
    def __getitem__(self, i):
        e = self.tok(self.t[i], truncation=True, max_length=self.max_len,
                     padding="max_length", return_tensors="pt")
        return {"input_ids": e["input_ids"].squeeze(0),
                "attention_mask": e["attention_mask"].squeeze(0),
                "label": torch.tensor(self.y[i])}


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


def llrd_groups(model, base_lr, decay, head_lr, wd):
    """Layer-wise learning-rate decay param groups."""
    n_layers = model.encoder.config.num_hidden_layers
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head"):
            lr = head_lr
        elif "embeddings" in n:
            lr = base_lr * (decay ** (n_layers + 1))
        elif "encoder.layer." in n:
            li = int(re.search(r"encoder\.layer\.(\d+)\.", n).group(1))
            lr = base_lr * (decay ** (n_layers - li))
        else:
            lr = base_lr
        w = 0.0 if any(nd in n for nd in no_decay) else wd
        groups.append({"params": [p], "lr": lr, "weight_decay": w})
    return groups


@torch.no_grad()
def get_probs(model, loader):
    model.eval(); P, Y = [], []
    for b in loader:
        lg = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE))
        P.append(F.softmax(lg, -1).cpu().numpy()); Y.append(b["label"].numpy())
    return np.concatenate(P), np.concatenate(Y)


def macro_f1(y, p): return f1_score(y, p, average="macro")


def calibrate_bias(val_probs, val_y, grid=np.linspace(-0.3, 0.3, 13)):
    """Cari bias aditif per-kelas di VALIDASI yang memaksimalkan macro-F1 val."""
    best_b, best_f1 = np.zeros(3), -1
    for b0 in grid:
        for b1 in grid:
            for b2 in grid:
                b = np.array([b0, b1, b2])
                pred = (val_probs + b).argmax(1)
                f = macro_f1(val_y, pred)
                if f > best_f1:
                    best_f1, best_b = f, b
    return best_b, best_f1


def train_seed(cfg, seed):
    set_seed(seed)
    base = cfg.tapt_dir if (cfg.tapt_dir and os.path.exists(
        os.path.join(cfg.tapt_dir, "config.json"))) else cfg.model_name
    tok = AutoTokenizer.from_pretrained(base)
    model = Model(base, 3).to(DEVICE)

    df_tr, df_va, df_te = read_split("train"), read_split("valid"), read_split("test")
    tl = DataLoader(DS(df_tr, tok, cfg.max_length), batch_size=cfg.batch_size,
                    shuffle=True, num_workers=2)
    vl = DataLoader(DS(df_va, tok, cfg.max_length), batch_size=64, num_workers=2)
    xl = DataLoader(DS(df_te, tok, cfg.max_length), batch_size=64, num_workers=2)

    # class weights (inverse-frequency, dinormalkan)
    if cfg.class_weights:
        cnt = df_tr["label_id"].value_counts().reindex([0, 1, 2]).fillna(0).values
        w = (cnt.sum() / (3 * np.maximum(cnt, 1))).astype(np.float32)
        cw = torch.tensor(w / w.mean(), device=DEVICE)
    else:
        cw = None

    if cfg.llrd:
        opt = torch.optim.AdamW(llrd_groups(model, cfg.lr, cfg.llrd_decay,
                                            cfg.lr * 1.5, cfg.weight_decay))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                weight_decay=cfg.weight_decay)
    total = len(tl) * cfg.epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    best_f1, best_state, noimp = -1, None, 0
    for ep in range(cfg.epochs):
        model.train()
        for b in tl:
            ids = b["input_ids"].to(DEVICE); am = b["attention_mask"].to(DEVICE)
            y = b["label"].to(DEVICE); opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(ids, am)
                loss = F.cross_entropy(lg, y, weight=cw,
                                       label_smoothing=cfg.label_smoothing)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        vp, vy = get_probs(model, vl)
        vf = macro_f1(vy, vp.argmax(1))
        print(f"  seed{seed} ep{ep+1:02d} val_f1={vf:.4f}")
        if vf > best_f1:
            best_f1 = vf; noimp = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            noimp += 1
            if noimp >= cfg.patience:
                print(f"  seed{seed} early stop ep{ep+1}"); break

    model.load_state_dict(best_state)
    vp, vy = get_probs(model, vl)
    tp, ty = get_probs(model, xl)
    tf = macro_f1(ty, tp.argmax(1))
    print(f"  seed{seed} TEST f1={tf:.4f} acc={accuracy_score(ty, tp.argmax(1)):.4f}")
    return {"seed": seed, "test_f1": tf, "test_probs": tp, "test_y": ty,
            "val_probs": vp, "val_y": vy, "texts": df_te["text"].tolist()}


class Cfg:
    def __init__(self, a):
        self.tapt_dir = a.tapt_dir
        self.model_name = a.model_name
        self.max_length = a.max_length
        self.batch_size = a.batch_size
        self.lr = a.lr
        self.weight_decay = 0.01
        self.label_smoothing = 0.1
        self.epochs = a.epochs
        self.patience = a.patience
        self.class_weights = not a.no_class_weights
        self.llrd = not a.no_llrd
        self.llrd_decay = a.llrd_decay
        self.tag = a.tag
        self.out_root = a.out_root
        self.calibrate = a.calibrate
        self.seeds = list(range(42, 42 + a.n_seeds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapt_dir", default="outputs/tapt_acehx")
    ap.add_argument("--model_name", default="xlm-roberta-large")
    ap.add_argument("--tag", default="boost_acehx")
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--llrd_decay", type=float, default=0.95)
    ap.add_argument("--no_class_weights", action="store_true")
    ap.add_argument("--no_llrd", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("[FATAL] CUDA tidak terdeteksi. Perbaiki dulu (cek torch.cuda.is_available()).")

    cfg = Cfg(a)
    print(f"=== BOOST AcehX | tapt={cfg.tapt_dir} | class_w={cfg.class_weights} "
          f"| llrd={cfg.llrd} | rdrop=OFF | seeds={cfg.seeds} ===")
    os.makedirs(cfg.out_root, exist_ok=True)

    runs = [train_seed(cfg, s) for s in cfg.seeds]
    per_seed = np.array([r["test_f1"] for r in runs])
    print(f"\nPER-SEED macro-F1: {np.round(per_seed,4).tolist()}")
    print(f"  mean={per_seed.mean():.4f} +/- {per_seed.std(ddof=1):.4f} "
          f"(best={per_seed.max():.4f})")

    # ---- ENSEMBLE: rata-rata probabilitas antar-seed ----
    ty = runs[0]["test_y"]
    test_probs_mean = np.mean([r["test_probs"] for r in runs], axis=0)
    ens_f1 = macro_f1(ty, test_probs_mean.argmax(1))
    ens_acc = accuracy_score(ty, test_probs_mean.argmax(1))
    print(f"\nENSEMBLE (rata-rata {len(runs)} seed): macro-F1={ens_f1:.4f} acc={ens_acc:.4f}")
    print(classification_report(ty, test_probs_mean.argmax(1),
                                target_names=["neg", "neu", "pos"], digits=4))

    result = {"per_seed_f1": per_seed.tolist(),
              "mean_f1": float(per_seed.mean()),
              "std_f1": float(per_seed.std(ddof=1)),
              "best_seed_f1": float(per_seed.max()),
              "ensemble_f1": float(ens_f1),
              "ensemble_acc": float(ens_acc)}

    # ---- KALIBRASI ambang per-kelas di VALIDASI (opsional) ----
    if cfg.calibrate:
        val_probs_mean = np.mean([r["val_probs"] for r in runs], axis=0)
        vy = runs[0]["val_y"]
        bias, vf = calibrate_bias(val_probs_mean, vy)
        cal_pred = (test_probs_mean + bias).argmax(1)
        cal_f1 = macro_f1(ty, cal_pred)
        print(f"\nKALIBRASI (bias dipilih di val, val_f1={vf:.4f}, bias={np.round(bias,3).tolist()})")
        print(f"  ENSEMBLE+KALIBRASI: macro-F1={cal_f1:.4f}")
        result["calibrated_f1"] = float(cal_f1)
        result["bias"] = bias.tolist()

    # ---- simpan ----
    run_dir = os.path.join(cfg.out_root, cfg.tag)
    os.makedirs(run_dir, exist_ok=True)
    pred = (test_probs_mean if not cfg.calibrate
            else (test_probs_mean + np.array(result["bias"]))).argmax(1)
    pd.DataFrame({"text": runs[0]["texts"],
                  "label": [ID2LABEL[int(x)] for x in ty],
                  "pred": [ID2LABEL[int(x)] for x in pred]}).to_csv(
        os.path.join(run_dir, "test_predictions_ensemble.csv"), index=False)
    json.dump(result, open(os.path.join(run_dir, "result.json"), "w"), indent=2)

    print("\n================ RINGKASAN ================")
    print(f"  per-seed mean   : {result['mean_f1']:.4f} +/- {result['std_f1']:.4f}")
    print(f"  seed terbaik    : {result['best_seed_f1']:.4f}")
    print(f"  ENSEMBLE        : {result['ensemble_f1']:.4f}")
    if cfg.calibrate:
        print(f"  ENSEMBLE+kalib  : {result['calibrated_f1']:.4f}")
    print(f"  (pembanding: AcehXBERT=0,825 ; metode lama=0,791)")
    print(f"  tersimpan -> {run_dir}/result.json")


if __name__ == "__main__":
    main()

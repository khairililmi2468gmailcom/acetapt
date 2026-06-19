#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=====================================================================
app.py -- API demo klasifikasi sentimen bahasa Aceh (CPU)
=====================================================================
Tiga mode (otomatis terdeteksi, bisa dipaksa lewat MODEL_KIND):

  "ensemble"  -> ENSEMBLE 3 ARSITEKTUR (sesuai hasil terbaik di paper, 0,841):
        rata-rata probabilitas dari AceTAPT (XLM-R+TAPT) + NusaBERT + IndoBERT.
        Aktif bila >= 2 folder model tersedia di outputs/.
  "ours"      -> hanya AceTAPT (XLM-R+TAPT), [CLS] pooling, max_length 96.
  "acehxbert" -> fallback AcehXBERT (doniNlp/AcehXBERT-sentiment).

Siapkan model (sekali, di server GPU):  bash save_ensemble_models.sh
Jalankan demo (CPU):                    pip install flask ; python app.py
Paksa mode:  MODEL_KIND=ensemble|ours|acehxbert
=====================================================================
"""
import os, json, glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify, send_from_directory
from transformers import (AutoTokenizer, AutoModel, AutoConfig,
                          AutoModelForSequenceClassification)

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = "cpu"
PORT = int(os.environ.get("PORT", "8000"))
CANON = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_ID = {"negative": "Negatif", "neutral": "Netral", "positive": "Positif"}
ACEHXBERT = os.environ.get("ACEHXBERT_NAME", "doniNlp/AcehXBERT-sentiment")

# kandidat folder model lokal (urutan = anggota ensemble)
ENS_SPEC = [("AceTAPT (XLM-R+TAPT)", "outputs/ours_acehx_model"),
            ("NusaBERT-large",       "outputs/nusabert_acehx_model"),
            ("IndoBERT-base",        "outputs/indobert_acehx_model")]


def resolve(path):
    for c in (path, os.path.join(HERE, path), os.path.join(HERE, "..", path)):
        if os.path.isdir(c):
            return c
    return None


AVAIL = [(name, resolve(p)) for name, p in ENS_SPEC]
AVAIL = [(n, p) for n, p in AVAIL if p]
KIND = os.environ.get("MODEL_KIND",
                      "ensemble" if len(AVAIL) >= 2 else
                      "ours" if AVAIL else "acehxbert")


class Model(nn.Module):
    """Arsitektur kustom train_eval.py: [CLS] pooling + head."""
    def __init__(self, encoder, num_labels):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Sequential(nn.Linear(h, h), nn.Tanh(),
                                  nn.Dropout(0.1), nn.Linear(h, num_labels))

    def forward(self, ids, am):
        out = self.encoder(input_ids=ids, attention_mask=am, return_dict=True)
        return self.head(self.drop(out.last_hidden_state[:, 0, :]))


def canon(label_str):
    s = str(label_str).lower()
    if "neg" in s: return "negative"
    if "pos" in s: return "positive"
    if "net" in s or "neu" in s: return "neutral"
    if s.endswith("0"): return "negative"
    if s.endswith("1"): return "neutral"
    if s.endswith("2"): return "positive"
    return s


def load_local(dir_path):
    meta = json.load(open(os.path.join(dir_path, "ours_meta.json")))
    max_len = int(meta.get("max_length", 96))
    nlab = int(meta.get("num_labels", 3))
    tok = AutoTokenizer.from_pretrained(dir_path)
    enc = AutoModel.from_config(AutoConfig.from_pretrained(dir_path))
    model = Model(enc, nlab)
    sd = torch.load(os.path.join(dir_path, "pytorch_model.bin"), map_location="cpu")
    model.load_state_dict(sd)
    model.to(DEVICE).eval()
    idx2c = {int(k): canon(v) for k, v in meta.get("id2label", CANON).items()} or CANON
    return {"tok": tok, "model": model, "max_len": max_len, "idx2canon": idx2c}


MEMBERS = []          # untuk ensemble/ours
ACEHX = None          # untuk fallback

if KIND in ("ensemble", "ours"):
    use = AVAIL if KIND == "ensemble" else AVAIL[:1]
    print(f"[app] MODE {KIND.upper()} -> memuat {len(use)} model lokal (CPU) ...")
    for name, path in use:
        print(f"   - {name}  <-  {path}")
        m = load_local(path); m["name"] = name; MEMBERS.append(m)
    MODEL_LABEL = ("Ensemble: " + " + ".join(m["name"] for m in MEMBERS)
                   if KIND == "ensemble" else MEMBERS[0]["name"])
else:
    print(f"[app] MODE ACEHXBERT -> memuat {ACEHXBERT} (CPU) ...")
    tok = AutoTokenizer.from_pretrained(ACEHXBERT)
    clf = AutoModelForSequenceClassification.from_pretrained(ACEHXBERT).to(DEVICE).eval()
    ACEHX = {"tok": tok, "model": clf,
             "idx2canon": {int(i): canon(l) for i, l in dict(clf.config.id2label).items()}}
    MODEL_LABEL = f"AcehXBERT ({ACEHXBERT})"


def _probs_one(m, text, custom_head):
    enc = m["tok"](text, truncation=True, max_length=m.get("max_len", 128),
                   padding="max_length" if custom_head else True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = (m["model"](enc["input_ids"], enc["attention_mask"])[0] if custom_head
                  else m["model"](**enc).logits[0])
    p = F.softmax(logits, dim=-1).tolist()
    out = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
    for i, v in enumerate(p):
        out[m["idx2canon"].get(i, str(i))] = float(v)
    return out


def predict_scores(text):
    if KIND == "acehxbert":
        return _probs_one(ACEHX, text, custom_head=False)
    accum = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
    for m in MEMBERS:
        s = _probs_one(m, text, custom_head=True)
        for k in accum: accum[k] += s[k]
    n = len(MEMBERS)
    return {k: v / n for k, v in accum.items()}


def classify_text(text):
    """Dipakai juga oleh predict_negation.py."""
    scores = predict_scores(text)
    label = max(scores, key=scores.get)
    return label, scores


print(f"[app] siap. kind={KIND} | model={MODEL_LABEL}")

app = Flask(__name__, static_folder=HERE, static_url_path="")


@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "kind": KIND, "model": MODEL_LABEL,
                   "members": [m["name"] for m in MEMBERS] if MEMBERS else None})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Teks kosong."}), 400
    label, scores = classify_text(text)
    return jsonify({"text": text, "label": label,
                    "label_id": LABEL_ID.get(label, label),
                    "confidence": scores[label], "scores": scores,
                    "model": MODEL_LABEL, "kind": KIND})


if __name__ == "__main__":
    print(f"[app] buka http://localhost:{PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=False)
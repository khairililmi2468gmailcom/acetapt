#!/usr/bin/env python
"""
=====================================================================
ensemble_acehx.py  -- ensemble heterogen TANPA latih ulang
=====================================================================
Menggabungkan probabilitas dari model yang SUDAH dilatih di AcehX
(prediksi tersimpan di outputs/<run>/test_predictions.csv oleh
train_eval.py). Gratis: tidak melatih apa pun.

PRINSIP JUJUR: daftar model ditetapkan di muka (semua arsitektur,
semua seed). Kita TIDAK memilih subset yang skornya kebetulan
tertinggi di test (itu = overfitting ke test 111 kalimat).

Contoh (default = ours + nusabert + indobert, semua seed):
  python scripts/ensemble_acehx.py

Pilih subset arsitektur secara eksplisit (mis. hanya RoBERTa-family):
  python scripts/ensemble_acehx.py --groups ours
=====================================================================
"""
import os, glob, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, classification_report

L = ["negative", "neutral", "positive"]


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def load_run(run_dir):
    df = pd.read_csv(os.path.join(run_dir, "test_predictions.csv"))
    logits = df[["p_neg", "p_neu", "p_pos"]].values.astype(float)
    y = df["label"].str.lower().map({k: i for i, k in enumerate(L)}).values
    return softmax(logits), y, df["text"].tolist()


def group_dirs(out_root, pattern):
    return sorted(glob.glob(os.path.join(out_root, pattern)))


def macro(y, p): return f1_score(y, p, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--groups", nargs="+",
                    default=["ours", "nusabert", "indobert"],
                    help="arsitektur yang diensemble")
    a = ap.parse_args()

    patterns = {
        "ours":     "ours_acehx_full_seed*",
        "nusabert": "nusabert_acehx_full_seed*",
        "indobert": "indobert_acehx_full_seed*",
    }

    all_probs, ref_y, ref_text = [], None, None
    print("=== Ensemble heterogen di AcehX-test (tanpa latih ulang) ===")
    for g in a.groups:
        dirs = group_dirs(a.out_root, patterns[g])
        if not dirs:
            print(f"  [{g}] tidak ada run -> lewat"); continue
        gp = []
        for d in dirs:
            p, y, txt = load_run(d)
            if ref_y is None:
                ref_y, ref_text = y, txt
            elif not np.array_equal(y, ref_y):
                raise SystemExit(f"Urutan/label test berbeda di {d}; tidak bisa diensemble.")
            gp.append(p); all_probs.append(p)
        gmean = np.mean(gp, axis=0)
        print(f"  [{g}] {len(dirs)} seed -> ensemble F1={macro(ref_y, gmean.argmax(1)):.4f}")

    if not all_probs:
        raise SystemExit("Tidak ada prediksi ditemukan. Jalankan run_all.sh dulu.")

    grand = np.mean(all_probs, axis=0)
    f1 = macro(ref_y, grand.argmax(1))
    acc = accuracy_score(ref_y, grand.argmax(1))
    print(f"\nENSEMBLE GABUNGAN ({len(all_probs)} model-seed): "
          f"macro-F1={f1:.4f}  acc={acc:.4f}")
    print(classification_report(ref_y, grand.argmax(1),
                                target_names=["neg", "neu", "pos"], digits=4))
    print(f"(pembanding: AcehXBERT=0,825 ; XLM-R+TAPT tunggal=0,791 ; "
          f"boost-ensemble=0,8025)")

    run_dir = os.path.join(a.out_root, "ensemble_hetero")
    os.makedirs(run_dir, exist_ok=True)
    pd.DataFrame({"text": ref_text,
                  "label": [L[i] for i in ref_y],
                  "pred": [L[i] for i in grand.argmax(1)]}).to_csv(
        os.path.join(run_dir, "test_predictions.csv"), index=False)
    print(f"saved -> {run_dir}/test_predictions.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
=====================================================================
journal_eval.py -- evaluasi & visualisasi tingkat jurnal (angka ASLI)
=====================================================================
Memakai prediksi yang SUDAH tersimpan (tidak melatih apa pun):
  - outputs/ensemble_hetero/test_predictions.csv   (ensemble 3 arsitektur)
  - outputs/acehxbert_released_acehx/test_predictions.csv  (AcehXBERT rilisan)

Menghasilkan, untuk paper:
  1. macro-F1 + CI 95% bootstrap untuk tiap sistem
  2. uji McNemar (berpasangan, test set sama) -> apakah selisih signifikan
  3. tabel per-kelas (precision/recall/F1) dengan CI
  4. figur jurnal: confusion matrix + perbandingan F1 per-kelas
     -> figures/fig07_confusion.pdf, figures/fig08_perclass_ci.pdf

Pakai:
  python scripts/journal_eval.py \
      --ensemble outputs/ensemble_hetero/test_predictions.csv \
      --acehxbert outputs/acehxbert_released_acehx/test_predictions.csv
=====================================================================
"""
import os, argparse, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

CLASSES = ["negative", "neutral", "positive"]
SHORT = ["neg", "neu", "pos"]
FIGDIR = "figures"
os.makedirs(FIGDIR, exist_ok=True)


def load(path):
    df = pd.read_csv(path)
    df["label"] = df["label"].str.lower()
    df["pred"] = df["pred"].str.lower()
    return df


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=CLASSES)


def bootstrap_ci(y, p, B=5000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y); vals = np.empty(B)
    y = np.asarray(y); p = np.asarray(p)
    for i in range(B):
        idx = rng.randint(0, n, n)
        vals[i] = macro_f1(y[idx], p[idx])
    return macro_f1(y, p), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def mcnemar_exact(correct_a, correct_b):
    """McNemar eksak (binomial dua-sisi) pada pasangan discordant."""
    n01 = int(np.sum(~correct_a & correct_b))   # A salah, B benar
    n10 = int(np.sum(correct_a & ~correct_b))   # A benar, B salah
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return n01, n10, min(p, 1.0)


def perclass_table(y, p):
    P, R, F, S = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    return pd.DataFrame({"class": CLASSES, "precision": P, "recall": R,
                         "f1": F, "support": S})


def fig_confusion(y, p, title, fname):
    cm = confusion_matrix(y, p, labels=CLASSES)
    plt.figure(figsize=(4.3, 3.9))
    plt.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() * 0.5 else "black",
                     fontsize=12)
    plt.xticks(range(3), SHORT); plt.yticks(range(3), SHORT)
    plt.xlabel("Prediksi"); plt.ylabel("Aktual"); plt.title(title)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/{fname}.pdf"); plt.savefig(f"{FIGDIR}/{fname}.png")
    plt.close()


def fig_perclass_ci(dfe, dfa, fname):
    """F1 per-kelas: ensemble vs AcehXBERT dengan CI bootstrap."""
    def f1_ci(df, cls, B=3000, seed=1):
        y = (df["label"] == cls).values; p = (df["pred"] == cls).values
        rng = np.random.RandomState(seed); n = len(y); v = np.empty(B)
        base = f1_score(y, p, zero_division=0)
        for i in range(B):
            idx = rng.randint(0, n, n)
            v[i] = f1_score(y[idx], p[idx], zero_division=0)
        return base, np.percentile(v, 2.5), np.percentile(v, 97.5)

    ens = [f1_ci(dfe, c) for c in CLASSES]
    ace = [f1_ci(dfa, c) for c in CLASSES]
    x = np.arange(3); w = 0.36
    plt.figure(figsize=(6.2, 4))
    e_m = [a[0] for a in ens]; e_lo = [a[0]-a[1] for a in ens]; e_hi = [a[2]-a[0] for a in ens]
    a_m = [a[0] for a in ace]; a_lo = [a[0]-a[1] for a in ace]; a_hi = [a[2]-a[0] for a in ace]
    plt.bar(x - w/2, e_m, w, yerr=[e_lo, e_hi], capsize=4,
            label="Ensemble 3 arsitektur", color="#2e8b57", edgecolor="black", linewidth=0.5)
    plt.bar(x + w/2, a_m, w, yerr=[a_lo, a_hi], capsize=4,
            label="AcehXBERT", color="#c0392b", edgecolor="black", linewidth=0.5)
    plt.xticks(x, SHORT); plt.ylabel("F1 per-kelas"); plt.ylim(0, 1)
    plt.title("F1 per-kelas di AcehX-test (CI 95% bootstrap)")
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/{fname}.pdf"); plt.savefig(f"{FIGDIR}/{fname}.png")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", default="outputs/ensemble_hetero/test_predictions.csv")
    ap.add_argument("--acehxbert", default="outputs/acehxbert_released_acehx/test_predictions.csv")
    a = ap.parse_args()

    dfe = load(a.ensemble)
    print("=" * 60)
    print("EVALUASI TINGKAT JURNAL  (semua angka dari prediksi tersimpan)")
    print("=" * 60)

    f, lo, hi = bootstrap_ci(dfe["label"].values, dfe["pred"].values)
    print(f"\n[Ensemble 3 arsitektur]  macro-F1 = {f:.4f}  "
          f"CI95% = [{lo:.4f}, {hi:.4f}]")
    print(perclass_table(dfe["label"].values, dfe["pred"].values).to_string(index=False))

    have_ace = os.path.exists(a.acehxbert)
    if have_ace:
        dfa = load(a.acehxbert)
        # selaraskan urutan via teks bila perlu
        if len(dfa) == len(dfe) and not (dfa["label"].values == dfe["label"].values).all():
            dfa = dfa.set_index("text").reindex(dfe["text"]).reset_index()
        fa, loa, hia = bootstrap_ci(dfa["label"].values, dfa["pred"].values)
        print(f"\n[AcehXBERT rilisan]      macro-F1 = {fa:.4f}  "
              f"CI95% = [{loa:.4f}, {hia:.4f}]")

        ca = (dfe["pred"].values == dfe["label"].values)         # ensemble benar?
        cb = (dfa["pred"].values == dfa["label"].values)         # acehxbert benar?
        n01, n10, pval = mcnemar_exact(ca, cb)
        print(f"\n[Uji McNemar  Ensemble vs AcehXBERT]")
        print(f"  ensemble benar & AcehXBERT salah : {n10}")
        print(f"  ensemble salah & AcehXBERT benar : {n01}")
        print(f"  p-value (dua sisi, eksak)        : {pval:.4f}")
        print(f"  -> {'TIDAK signifikan' if pval > 0.05 else 'signifikan'} "
              f"pada alpha=0,05  => mendukung klaim PARITAS"
              if pval > 0.05 else
              f"  -> signifikan (alpha=0,05)")
        fig_confusion(dfa["label"].values, dfa["pred"].values,
                      "AcehXBERT (AcehX-test)", "fig07b_confusion_acehxbert")
        fig_perclass_ci(dfe, dfa, "fig08_perclass_ci")
    else:
        print(f"\n[!] {a.acehxbert} tidak ditemukan -- lewati McNemar & perbandingan.")
        print("    Jalankan eval_released.py dulu untuk membuat prediksi AcehXBERT.")

    fig_confusion(dfe["label"].values, dfe["pred"].values,
                  "Ensemble 3 arsitektur (AcehX-test)", "fig07_confusion_ensemble")

    print(f"\nFigur tersimpan di {FIGDIR}/ : fig07_confusion_ensemble, "
          f"{'fig07b_confusion_acehxbert, fig08_perclass_ci' if have_ace else ''}")
    print("\nSemua angka di atas dapat langsung dikutip di paper.")


if __name__ == "__main__":
    main()

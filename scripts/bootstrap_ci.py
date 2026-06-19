#!/usr/bin/env python
"""Bootstrap 95% CI macro-F1 untuk prediksi ensemble yang sudah tersimpan.
Pakai:  python scripts/bootstrap_ci.py outputs/ensemble_hetero/test_predictions.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

path = sys.argv[1] if len(sys.argv) > 1 else "outputs/ensemble_hetero/test_predictions.csv"
df = pd.read_csv(path)
y = df["label"].str.lower().values
p = df["pred"].str.lower().values
point = f1_score(y, p, average="macro", labels=["negative", "neutral", "positive"])

rng = np.random.RandomState(42)
n = len(y); B = 5000
boot = np.empty(B)
for i in range(B):
    idx = rng.randint(0, n, n)
    boot[i] = f1_score(y[idx], p[idx], average="macro",
                       labels=["negative", "neutral", "positive"])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"file        : {path}")
print(f"n           : {n}")
print(f"macro-F1    : {point:.4f}")
print(f"95% CI boot : [{lo:.4f}, {hi:.4f}]  (lebar {hi-lo:.3f})")
print(f"Mencakup 0,825 (AcehXBERT)? {'YA' if lo <= 0.825 <= hi else 'TIDAK'}")

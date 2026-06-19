#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=====================================================================
make_paper_figures.py -- figur paper dari ANGKA NYATA di outputs/
=====================================================================
TIDAK ada angka hardcode lagi. Semua dibaca langsung dari hasil run:
  outputs/<tag>_multiseed.csv         (seed,f1,acc,...)
  outputs/ablation_acehx_ablation.csv (ablation,f1,...)
  outputs/<tag>_full_seed*/test_predictions.csv (logit p_neg,p_neu,p_pos)
  outputs/ensemble_hetero/test_predictions.csv  (label,pred)
  outputs/acehxbert_released_*/test_predictions.csv
  figures/table_length.csv , figures/table_cs.csv  (dari make_figures.py)

Menghasilkan fig01..fig09 + mencetak blok "ANGKA PAPER" untuk paper.tex.
Baseline NusaX terpublikasi tetap konstan (dari paper NusaX 2023 & Wongso 2024).
=====================================================================
"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

OUT, FIG = "outputs", "figures"
os.makedirs(FIG, exist_ok=True)
CLASSES = ["negative", "neutral", "positive"]
BLUE, RED, GRAY, GREEN, ORANGE = "#2f6fb0", "#c0392b", "#95a5a6", "#27ae60", "#e08a1e"
plt.rcParams.update({"figure.dpi": 200, "font.size": 11, "font.family": "serif",
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
                     "savefig.bbox": "tight", "axes.axisbelow": True})

NUSAX_PUB = {"mBERT": 0.722, "XLM-R Base": 0.739, "XLM-R Large": 0.759,
             "IndoBERT Large": 0.763, "NusaBERT-Large": 0.818}


def softmax(x):
    x = x - x.max(1, keepdims=True); e = np.exp(x); return e / e.sum(1, keepdims=True)


def multiseed(tag):
    p = os.path.join(OUT, f"{tag}_multiseed.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    col = [c for c in df.columns if c.lower() == "f1"][0]
    return df[col].astype(float).tolist()


def preds_f1(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return float(f1_score(df["label"].str.lower(), df["pred"].str.lower(),
                          average="macro", labels=CLASSES))


def seed_ensemble(tag):
    dirs = sorted(glob.glob(os.path.join(OUT, f"{tag}_full_seed*")))
    probs, y = [], None
    for d in dirs:
        f = os.path.join(d, "test_predictions.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        if not {"p_neg", "p_neu", "p_pos"}.issubset(df.columns):
            return None
        probs.append(softmax(df[["p_neg", "p_neu", "p_pos"]].values.astype(float)))
        y = df["label"].str.lower().map({c: i for i, c in enumerate(CLASSES)}).values
    if not probs:
        return None
    return float(f1_score(y, np.mean(probs, 0).argmax(1), average="macro", labels=[0, 1, 2]))


def ablation():
    p = os.path.join(OUT, "ablation_acehx_ablation.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    return dict(zip(df["ablation"], df["f1"].astype(float)))


def mean_std(v):
    a = np.array(v); return float(a.mean()), float(a.std(ddof=1))


# ============ MUAT SEMUA ANGKA NYATA ============
D = {}
D["ours_acehx"] = multiseed("ours_acehx")
D["ours_nusax"] = multiseed("ours_nusax")
D["nusabert_acehx"] = multiseed("nusabert_acehx")
D["indobert_acehx"] = multiseed("indobert_acehx")
D["ours_acehx_seedens"] = seed_ensemble("ours_acehx")
D["acehxbert_acehx"] = preds_f1(f"{OUT}/acehxbert_released_acehx/test_predictions.csv")
D["acehxbert_nusax"] = preds_f1(f"{OUT}/acehxbert_released_nusax/test_predictions.csv")
D["ensemble_grand"] = preds_f1(f"{OUT}/ensemble_hetero/test_predictions.csv")
D["abl"] = ablation()


def g(key, default=np.nan):
    v = D.get(key)
    return v if v is not None else default


# ============ FIGUR ============
def fig01_acehx():
    rows = []
    if D["indobert_acehx"]:
        m, s = mean_std(D["indobert_acehx"]); rows.append(("IndoBERT\n(rata 5 seed)", m, s, GRAY))
    if D["nusabert_acehx"]:
        m, s = mean_std(D["nusabert_acehx"]); rows.append(("NusaBERT-L\n(rata 5 seed)", m, s, GRAY))
    if D["ours_acehx"]:
        m, s = mean_std(D["ours_acehx"]); rows.append(("XLM-R+TAPT\n(rata 5 seed)", m, s, BLUE))
    if D["ours_acehx_seedens"]:
        rows.append(("XLM-R+TAPT\n(ens. seed)", D["ours_acehx_seedens"], 0, BLUE))
    if not np.isnan(g("acehxbert_acehx")):
        rows.append(("AcehXBERT\n(rilisan)", D["acehxbert_acehx"], 0, RED))
    if not np.isnan(g("ensemble_grand")):
        rows.append(("Ensemble\n3 arsitektur", D["ensemble_grand"], 0, GREEN))
    if not rows:
        print("  [fig01] lewat (data kurang)"); return
    names, means, errs, colors = zip(*rows)
    plt.figure(figsize=(7.6, 4)); x = np.arange(len(names))
    plt.bar(x, means, yerr=errs, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    for xi, v, e in zip(x, means, errs):
        plt.text(xi, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=9.5)
    if not np.isnan(g("acehxbert_acehx")):
        plt.axhline(D["acehxbert_acehx"], color=RED, ls="--", lw=0.8, alpha=0.6)
    plt.xticks(x, names, fontsize=8.3); plt.ylabel("macro-F1"); plt.ylim(0.70, 0.88)
    plt.title("Perbandingan setara di test set AcehX (n=111)")
    plt.figtext(0.5, -0.05, "Semua dilatih di AcehX-train, diuji di AcehX-test. "
                "Garis putus = AcehXBERT. Selisih teratas dalam noise (n=111).",
                ha="center", fontsize=8, style="italic")
    plt.savefig(f"{FIG}/fig01_apple_to_apple_acehx.pdf")
    plt.savefig(f"{FIG}/fig01_apple_to_apple_acehx.png"); plt.close()


def fig02_nusax():
    items = sorted(NUSAX_PUB.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]; vals = [v for _, v in items]; errs = [0] * len(items)
    colors = [GRAY] * len(items)
    if D["ours_nusax"]:
        m, s = mean_std(D["ours_nusax"]); names.append("Metode ini\n(XLM-R L + TAPT)")
        vals.append(m); errs.append(s); colors.append(BLUE)
    plt.figure(figsize=(6.6, 4.2)); x = np.arange(len(names))
    plt.bar(x, vals, yerr=errs, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    for xi, v, e in zip(x, vals, errs):
        plt.text(xi, v + e + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    plt.xticks(x, names, rotation=15, fontsize=8.5); plt.ylabel("macro-F1"); plt.ylim(0.70, 0.90)
    plt.title("NusaX-Aceh (n=400): metode ini vs baseline terpublikasi")
    plt.savefig(f"{FIG}/fig02_nusax_comparison.pdf")
    plt.savefig(f"{FIG}/fig02_nusax_comparison.png"); plt.close()


def fig03_cross():
    if np.isnan(g("acehxbert_acehx")) or not D["ours_nusax"] or not D["ours_acehx"]:
        print("  [fig03] lewat (data kurang)"); return
    onx, _ = mean_std(D["ours_nusax"]); oax, _ = mean_std(D["ours_acehx"])
    groups = ["AcehXBERT", "Metode ini"]
    indomain = [D["acehxbert_acehx"], onx]; cross = [D["acehxbert_nusax"], oax]
    x = np.arange(2); w = 0.35
    plt.figure(figsize=(6.2, 4))
    plt.bar(x - w/2, indomain, w, label="di korpus asal", color=GREEN, edgecolor="black", linewidth=0.6)
    plt.bar(x + w/2, cross, w, label="di korpus lain", color=RED, edgecolor="black", linewidth=0.6)
    for xi, v in zip(x - w/2, indomain): plt.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    for xi, v in zip(x + w/2, cross): plt.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.xticks(x, groups); plt.ylabel("macro-F1"); plt.ylim(0, 0.95); plt.legend(fontsize=8.5)
    plt.title("Kinerja saat dipindah ke korpus lain")
    plt.savefig(f"{FIG}/fig03_cross_dataset.pdf")
    plt.savefig(f"{FIG}/fig03_cross_dataset.png"); plt.close()


def fig04_ablation():
    abl = D["abl"]
    if not abl or "full" not in abl:
        print("  [fig04] lewat (ablation csv kurang)"); return
    full = abl["full"]
    order = [k for k in ["no_tapt", "no_rdrop", "ce_only"] if k in abl]
    deltas = [abl[k] - full for k in order]
    colors = [RED if d < 0 else GREEN for d in deltas]
    plt.figure(figsize=(6, 3.8)); x = np.arange(len(order))
    plt.bar(x, deltas, color=colors, edgecolor="black", linewidth=0.6)
    for xi, d in zip(x, deltas):
        plt.text(xi, d + (0.002 if d >= 0 else -0.002), f"{d:+.3f}",
                 ha="center", va="bottom" if d >= 0 else "top", fontsize=10)
    plt.axhline(0, color="black", lw=0.9)
    plt.xticks(x, [{"no_tapt": "Tanpa TAPT", "no_rdrop": "Tanpa R-Drop",
                    "ce_only": "Hanya CE"}[k] for k in order])
    plt.ylabel("Δ macro-F1 vs pipeline lengkap")
    plt.title(f"Ablation di AcehX (full={full:.3f})")
    plt.savefig(f"{FIG}/fig04_ablation_acehx.pdf")
    plt.savefig(f"{FIG}/fig04_ablation_acehx.png"); plt.close()


def fig05_perclass():
    f = f"{OUT}/ensemble_hetero/test_predictions.csv"
    if not os.path.exists(f):
        print("  [fig05] lewat"); return
    df = pd.read_csv(f)
    y = df["label"].str.lower(); p = df["pred"].str.lower()
    P, R, F, S = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    cls = ["negatif", "netral", "positif"]
    plt.figure(figsize=(5.8, 3.8)); x = np.arange(3)
    plt.bar(x, F, color=GREEN, edgecolor="black", linewidth=0.6)
    for xi, v in zip(x, F): plt.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=9)
    plt.xticks(x, cls); plt.ylabel("F1"); plt.ylim(0, 1.0)
    plt.title("F1 per kelas — ensemble (AcehX-uji)")
    plt.savefig(f"{FIG}/fig05_perclass.pdf"); plt.savefig(f"{FIG}/fig05_perclass.png"); plt.close()


def fig07_confusion():
    f = f"{OUT}/ensemble_hetero/test_predictions.csv"
    if not os.path.exists(f):
        print("  [fig07] lewat"); return
    df = pd.read_csv(f)
    cm = confusion_matrix(df["label"].str.lower(), df["pred"].str.lower(), labels=CLASSES)
    short = ["neg", "neu", "pos"]
    plt.figure(figsize=(4.2, 3.9)); plt.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                     color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    plt.xticks(range(3), short); plt.yticks(range(3), short)
    plt.xlabel("Prediksi"); plt.ylabel("Aktual")
    plt.title("Confusion matrix ensemble (AcehX-uji)")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.savefig(f"{FIG}/fig07_confusion_ensemble.pdf")
    plt.savefig(f"{FIG}/fig07_confusion_ensemble.png"); plt.close()


def fig08_length():
    p = f"{FIG}/table_length.csv"
    if not os.path.exists(p):
        print("  [fig08] lewat (table_length.csv tidak ada)"); return None
    t = pd.read_csv(p)
    plt.figure(figsize=(6, 3.8)); x = np.arange(len(t))
    plt.plot(x, t["f1"], "-o", color=BLUE, lw=2, markersize=7)
    for xi, v in zip(x, t["f1"]): plt.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    plt.xticks(x, t["bucket"]); plt.ylim(min(t["f1"]) - 0.08, 1.0)
    plt.xlabel("panjang kalimat (kata)"); plt.ylabel("macro-F1")
    plt.title("Kinerja per panjang kalimat (NusaX)")
    plt.savefig(f"{FIG}/fig08_length.pdf"); plt.savefig(f"{FIG}/fig08_length.png"); plt.close()
    return t


def fig09_cs():
    p = f"{FIG}/table_cs.csv"
    if not os.path.exists(p):
        print("  [fig09] lewat (table_cs.csv tidak ada)"); return None, None
    t = pd.read_csv(p)
    r = float(np.corrcoef(t["mean_dlcs"], t["f1"])[0, 1])
    plt.figure(figsize=(6, 3.8))
    plt.plot(t["mean_dlcs"], t["f1"], "-o", color=RED, lw=2, markersize=7)
    for x, y in zip(t["mean_dlcs"], t["f1"]): plt.text(x, y + 0.006, f"{y:.3f}", ha="center", fontsize=9)
    plt.xlabel("rata-rata skor DLCS (intensitas code-switching)"); plt.ylabel("macro-F1")
    plt.title(f"F1 vs code-switching (Pearson r={r:.2f})")
    plt.savefig(f"{FIG}/fig09_cs.pdf"); plt.savefig(f"{FIG}/fig09_cs.png"); plt.close()
    return t, r


def fig06_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off")
    boxes = [("XLM-RoBERTa\nLarge", 0.05, BLUE),
             ("TAPT\n(MLM lanjutan\npada teks Aceh)", 0.28, GREEN),
             ("Fine-tune\n(CE + label smoothing\n+ R-Drop, [CLS])", 0.54, ORANGE),
             ("Klasifikasi\n3 kelas", 0.80, RED)]
    for txt, xp, col in boxes:
        ax.add_patch(plt.Rectangle((xp, 0.3), 0.17, 0.4, facecolor=col, alpha=0.85, edgecolor="black"))
        ax.text(xp + 0.085, 0.5, txt, ha="center", va="center", fontsize=8.5, color="white", weight="bold")
    for x0 in [0.22, 0.45, 0.71]:
        ax.annotate("", xy=(x0 + 0.06, 0.5), xytext=(x0, 0.5), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("Alur dua tahap: TAPT lalu fine-tuning", fontsize=11)
    plt.savefig(f"{FIG}/fig06_pipeline.pdf"); plt.savefig(f"{FIG}/fig06_pipeline.png"); plt.close()


def fmt(v): return "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"


if __name__ == "__main__":
    fig01_acehx(); fig02_nusax(); fig03_cross(); fig04_ablation()
    fig05_perclass(); fig06_pipeline(); fig07_confusion()
    tlen = fig08_length(); tcs, rcs = fig09_cs()
    print("Figur tersimpan di", FIG)

    print("\n" + "=" * 60)
    print(" ANGKA PAPER (salin ke paper.tex) -- dari outputs/ NYATA")
    print("=" * 60)
    def ms(tag):
        v = D[tag]
        return f"{mean_std(v)[0]:.4f} +/- {mean_std(v)[1]:.4f}" if v else "N/A"
    print(f"  NusaX  ours (mean 5 seed)   : {ms('ours_nusax')}")
    print(f"  AcehX  ours (mean 5 seed)   : {ms('ours_acehx')}")
    print(f"  AcehX  ours (ensemble seed) : {fmt(D['ours_acehx_seedens'])}")
    print(f"  AcehX  NusaBERT (mean)      : {ms('nusabert_acehx')}")
    print(f"  AcehX  IndoBERT (mean)      : {ms('indobert_acehx')}")
    print(f"  AcehX  Ensemble 3 arsitektur: {fmt(D['ensemble_grand'])}")
    print(f"  AcehX  AcehXBERT (rilisan)  : {fmt(D['acehxbert_acehx'])}")
    print(f"  NusaX  AcehXBERT (transfer) : {fmt(D['acehxbert_nusax'])}")
    if D["abl"]:
        a = D["abl"]; full = a.get("full", float("nan"))
        print(f"  Ablation full               : {fmt(full)}")
        for k in ["no_tapt", "no_rdrop", "ce_only"]:
            if k in a:
                print(f"          {k:9s}           : {a[k]:.4f}  (Δ {a[k]-full:+.4f})")
    if tlen is not None:
        print("  Tabel panjang (bucket,n,acc,f1):")
        for _, r in tlen.iterrows():
            print(f"     {r['bucket']:>6} n={int(r['n']):3d} acc={r['acc']:.3f} f1={r['f1']:.3f}")
    if tcs is not None:
        print(f"  Tabel code-switching (Pearson r = {rcs:+.2f}):")
        for _, r in tcs.iterrows():
            print(f"     {r['group']} dlcs={r['mean_dlcs']:.3f} n={int(r['n']):3d} f1={r['f1']:.3f}")
    print("=" * 60)
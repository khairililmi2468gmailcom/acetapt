#!/usr/bin/env python
"""
=====================================================================
make_figures.py
=====================================================================
Membuat SEMUA figur & tabel jurnal dari output NYATA di outputs/.
Tidak ada angka yang dibuat-buat: semua dihitung ulang dari
test_predictions.csv / confusion.csv / *_multiseed.csv yang
dihasilkan oleh train_eval.py & eval_released.py.

Figur yang dibuat (kalau datanya ada, sisanya dilewati dengan pesan):
  fig01_main_comparison      - bar macro-F1 semua sistem (apple-to-apple)
  fig02_perclass             - F1 per kelas untuk sistem utama
  fig03_confusion            - confusion matrix sistem utama
  fig04_ablation             - delta F1 saat komponen dimatikan
  fig05_multiseed            - sebaran F1 antar-seed (mean +/- std)
  fig06_length_stratified    - F1 vs panjang kalimat
  fig07_cs_stratified        - F1 vs intensitas code-switching (DLCS)
  fig08_dataset_gap          - perbandingan tiap sistem di AcehX vs NusaX

Tabel CSV (siap dimasukkan ke LaTeX):
  table_main.csv, table_ablation.csv, table_length.csv, table_cs.csv

Pemakaian:
  python scripts/make_figures.py --out_root outputs --fig_dir figures \
      --main_tag ours_acehx --ablation_tag ablation_acehx \
      --indonesian_csv data/nusax_sentiment/train.csv
=====================================================================
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

L = ["negative", "neutral", "positive"]
plt.rcParams.update({"figure.dpi": 150, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.bbox": "tight"})


def load_runs(out_root):
    """Kumpulkan semua run yang punya config.json+test_predictions.csv."""
    runs = {}
    for cfg in glob.glob(os.path.join(out_root, "*", "config.json")):
        d = os.path.dirname(cfg)
        meta = json.load(open(cfg))
        pred = os.path.join(d, "test_predictions.csv")
        if not os.path.exists(pred):
            continue
        df = pd.read_csv(pred)
        if "label" in df and "pred" in df:
            y = df["label"].str.lower().map({k: i for i, k in enumerate(L)})
            p = df["pred"].str.lower().map({k: i for i, k in enumerate(L)})
            meta["_f1"] = f1_score(y, p, average="macro")
            meta["_acc"] = accuracy_score(y, p)
            meta["_pred_df"] = df
        runs[os.path.basename(d)] = meta
    return runs


def fig_main(runs, fig_dir):
    rows = [(k, m.get("_f1")) for k, m in runs.items()
            if m.get("ablation", "full") == "full" and "_f1" in m]
    if not rows:
        print("  [fig01] tidak ada run -> lewat"); return
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]; vals = [r[1] for r in rows]
    plt.figure(figsize=(8, max(3, 0.5 * len(rows))))
    bars = plt.barh(names, vals, color="#3b7dd8")
    bars[-1].set_color("#d83b3b")
    for b, v in zip(bars, vals):
        plt.text(v + 0.003, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center")
    plt.xlabel("macro-F1"); plt.title("Perbandingan apple-to-apple (test set sama)")
    plt.xlim(min(vals) - 0.05, 1.0)
    plt.savefig(os.path.join(fig_dir, "fig01_main_comparison.pdf"))
    plt.savefig(os.path.join(fig_dir, "fig01_main_comparison.png")); plt.close()
    pd.DataFrame(rows, columns=["system", "macro_f1"]).to_csv(
        os.path.join(fig_dir, "table_main.csv"), index=False)
    print("  [fig01] OK")


def fig_perclass_conf(runs, fig_dir, tag):
    if tag not in runs or "_pred_df" not in runs[tag]:
        print(f"  [fig02/03] '{tag}' tidak ada -> lewat"); return
    df = runs[tag]["_pred_df"]
    y = df["label"].str.lower().map({k: i for i, k in enumerate(L)})
    p = df["pred"].str.lower().map({k: i for i, k in enumerate(L)})
    f1c = f1_score(y, p, average=None, labels=[0, 1, 2])
    plt.figure(figsize=(5, 3.5))
    plt.bar(L, f1c, color=["#d83b3b", "#e0a020", "#2a9d4a"])
    for i, v in enumerate(f1c):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center")
    plt.ylabel("F1"); plt.ylim(0, 1); plt.title(f"F1 per kelas ({tag})")
    plt.savefig(os.path.join(fig_dir, "fig02_perclass.pdf")); plt.close()
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, cm[i, j], ha="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks(range(3), L, rotation=30); plt.yticks(range(3), L)
    plt.xlabel("Prediksi"); plt.ylabel("Sebenarnya"); plt.title(f"Confusion ({tag})")
    plt.savefig(os.path.join(fig_dir, "fig03_confusion.pdf")); plt.close()
    print("  [fig02/03] OK")


def fig_ablation(out_root, fig_dir, ablation_tag):
    p = os.path.join(out_root, f"{ablation_tag}_ablation.csv")
    if not os.path.exists(p):
        print("  [fig04] tabel ablation tidak ada -> lewat"); return
    df = pd.read_csv(p)
    full = df[df.ablation == "full"]["f1"].iloc[0]
    df["delta"] = df["f1"] - full
    sub = df[df.ablation != "full"]
    plt.figure(figsize=(6, 3.5))
    colors = ["#d83b3b" if d < 0 else "#2a9d4a" for d in sub["delta"]]
    plt.bar(sub["ablation"], sub["delta"], color=colors)
    for i, (_, r) in enumerate(sub.iterrows()):
        plt.text(i, r["delta"], f"{r['delta']:+.3f}", ha="center",
                 va="bottom" if r["delta"] >= 0 else "top")
    plt.axhline(0, color="black", lw=0.8)
    plt.ylabel("Delta macro-F1 vs full"); plt.title("Ablation (komponen dimatikan)")
    plt.savefig(os.path.join(fig_dir, "fig04_ablation.pdf")); plt.close()
    df.to_csv(os.path.join(fig_dir, "table_ablation.csv"), index=False)
    print("  [fig04] OK")


def fig_multiseed(out_root, fig_dir, main_tag):
    p = os.path.join(out_root, f"{main_tag}_multiseed.csv")
    if not os.path.exists(p):
        print("  [fig05] multiseed tidak ada -> lewat"); return
    df = pd.read_csv(p)
    plt.figure(figsize=(5, 3.5))
    plt.scatter(df["seed"], df["f1"], s=60, color="#3b7dd8", zorder=3)
    m, s = df["f1"].mean(), df["f1"].std()
    plt.axhline(m, color="#d83b3b", label=f"mean={m:.3f}")
    plt.fill_between(df["seed"], m - s, m + s, alpha=0.15, color="#d83b3b",
                     label=f"std={s:.3f}")
    plt.xlabel("seed"); plt.ylabel("macro-F1"); plt.legend()
    plt.title("Stabilitas antar-seed"); plt.savefig(
        os.path.join(fig_dir, "fig05_multiseed.pdf")); plt.close()
    print("  [fig05] OK")


def _wc(s): return len(str(s).split())


def fig_length(runs, fig_dir, tag):
    if tag not in runs or "_pred_df" not in runs[tag]:
        print("  [fig06] lewat"); return
    df = runs[tag]["_pred_df"].copy()
    df["wc"] = df["text"].map(_wc)
    bins = [(1, 5), (6, 10), (11, 20), (21, 999)]
    rows = []
    for lo, hi in bins:
        sub = df[(df.wc >= lo) & (df.wc <= hi)]
        if len(sub) == 0:
            continue
        y = sub["label"].str.lower().map({k: i for i, k in enumerate(L)})
        p = sub["pred"].str.lower().map({k: i for i, k in enumerate(L)})
        rows.append({"bucket": f"{lo}-{hi if hi < 999 else '+'}", "n": len(sub),
                     "acc": accuracy_score(y, p),
                     "f1": f1_score(y, p, average="macro")})
    t = pd.DataFrame(rows)
    plt.figure(figsize=(6, 3.5))
    plt.plot(t["bucket"], t["f1"], "o-", color="#3b7dd8")
    for _, r in t.iterrows():
        plt.text(r["bucket"], r["f1"] + 0.01, f"{r['f1']:.3f}\n(n={r['n']})", ha="center")
    plt.ylabel("macro-F1"); plt.xlabel("panjang (kata)")
    plt.title("F1 vs panjang kalimat"); plt.ylim(0, 1.05)
    plt.savefig(os.path.join(fig_dir, "fig06_length_stratified.pdf")); plt.close()
    t.to_csv(os.path.join(fig_dir, "table_length.csv"), index=False)
    print("  [fig06] OK")


def fig_cs(runs, fig_dir, tag, indonesian_csv):
    if tag not in runs or "_pred_df" not in runs[tag] or not os.path.exists(indonesian_csv):
        print("  [fig07] lewat (butuh --indonesian_csv valid)"); return
    ind_words = set()
    for t in pd.read_csv(indonesian_csv)["text"].astype(str):
        ind_words.update(w.lower().strip(".,!?;:()[]\"'") for w in t.split())
    df = runs[tag]["_pred_df"].copy()

    def dlcs(t):
        ws = [w.lower().strip(".,!?;:()[]\"'") for w in str(t).split()]
        ws = [w for w in ws if w]
        return sum(w in ind_words for w in ws) / max(len(ws), 1)

    df["dlcs"] = df["text"].map(dlcs)
    df = df.sort_values("dlcs").reset_index(drop=True)
    bounds = np.linspace(0, len(df), 5, dtype=int)
    rows = []
    for i in range(4):
        sub = df.iloc[bounds[i]:bounds[i + 1]]
        if len(sub) == 0:
            continue
        y = sub["label"].str.lower().map({k: j for j, k in enumerate(L)})
        p = sub["pred"].str.lower().map({k: j for j, k in enumerate(L)})
        rows.append({"group": f"Q{i+1}", "mean_dlcs": sub["dlcs"].mean(),
                     "n": len(sub), "f1": f1_score(y, p, average="macro")})
    t = pd.DataFrame(rows)
    r = np.corrcoef(t["mean_dlcs"], t["f1"])[0, 1]
    plt.figure(figsize=(6, 3.5))
    plt.plot(t["mean_dlcs"], t["f1"], "o-", color="#8a3bd8")
    plt.xlabel("rata-rata skor DLCS (intensitas code-switching)")
    plt.ylabel("macro-F1"); plt.title(f"F1 vs code-switching (Pearson r={r:.2f})")
    plt.savefig(os.path.join(fig_dir, "fig07_cs_stratified.pdf")); plt.close()
    t.to_csv(os.path.join(fig_dir, "table_cs.csv"), index=False)
    print(f"  [fig07] OK (r={r:.2f})")


def fig_dataset_gap(runs, fig_dir):
    """Tiap sistem: F1 di acehx vs nusax (kalau keduanya ada)."""
    by = {}
    for k, m in runs.items():
        if m.get("ablation", "full") != "full" or "_f1" not in m:
            continue
        ds = m.get("dataset", "?")
        sysname = k.replace(f"_full_seed{m.get('seed','')}", "").replace(f"_{ds}", "")
        by.setdefault(sysname, {})[ds] = m["_f1"]
    pairs = {k: v for k, v in by.items() if "acehx" in v and "nusax" in v}
    if not pairs:
        print("  [fig08] butuh hasil di acehx & nusax -> lewat"); return
    names = list(pairs); x = np.arange(len(names)); w = 0.35
    plt.figure(figsize=(7, 3.5))
    plt.bar(x - w/2, [pairs[n]["acehx"] for n in names], w, label="AcehX test", color="#d83b3b")
    plt.bar(x + w/2, [pairs[n]["nusax"] for n in names], w, label="NusaX test", color="#3b7dd8")
    plt.xticks(x, names, rotation=20); plt.ylabel("macro-F1"); plt.legend()
    plt.title("Tiap sistem di dua test set"); plt.savefig(
        os.path.join(fig_dir, "fig08_dataset_gap.pdf")); plt.close()
    print("  [fig08] OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--main_tag", default="ours_acehx_full_seed42")
    ap.add_argument("--ablation_tag", default="ablation_acehx")
    ap.add_argument("--multiseed_tag", default="ours_acehx")
    ap.add_argument("--indonesian_csv", default="data/nusax_sentiment/train.csv")
    a = ap.parse_args()
    os.makedirs(a.fig_dir, exist_ok=True)
    runs = load_runs(a.out_root)
    print(f"[make_figures] {len(runs)} run ditemukan.")
    fig_main(runs, a.fig_dir)
    fig_perclass_conf(runs, a.fig_dir, a.main_tag)
    fig_ablation(a.out_root, a.fig_dir, a.ablation_tag)
    fig_multiseed(a.out_root, a.fig_dir, a.multiseed_tag)
    fig_length(runs, a.fig_dir, a.main_tag)
    fig_cs(runs, a.fig_dir, a.main_tag, a.indonesian_csv)
    fig_dataset_gap(runs, a.fig_dir)
    print(f"[make_figures] selesai. Lihat folder {a.fig_dir}/")


if __name__ == "__main__":
    main()

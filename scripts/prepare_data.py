#!/usr/bin/env python
"""
=====================================================================
prepare_data.py
=====================================================================
Menstandardisasi dataset AcehX Sentiment (format ber-index, tab/comma)
menjadi skema seragam {id,text,label} di data/acehx_sentiment/, dan
memverifikasi dataset NusaX. Juga melakukan:
  - pemetaan label ke {negative,neutral,positive}
  - pengecekan kebocoran (leakage) train<->test
  - laporan distribusi label per split

Skema keluaran (sama persis untuk AcehX dan NusaX) agar trainer
bisa membaca keduanya dengan kode identik:
    data/acehx_sentiment/{train,valid,test}.csv   kolom: id,text,label
    data/nusax_sentiment/{train,valid,test}.csv   kolom: id,text,label
=====================================================================
"""
import os
import argparse
import pandas as pd

LABELS = {"negative", "neutral", "positive"}
LABEL_ALIAS = {
    "neg": "negative", "negatif": "negative", "negative": "negative",
    "net": "neutral", "netral": "neutral", "neutral": "neutral",
    "pos": "positive", "positif": "positive", "positive": "positive",
}


def _read_any(path):
    """Baca CSV/TSV dengan deteksi pemisah otomatis dan tangani kolom index."""
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip().lower() for c in df.columns]
    # buang kolom index tak bernama
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("unnamed")]]
    # kalau kolom pertama numerik tanpa nama berguna, sudah dibuang di atas
    if "text" not in df.columns or "label" not in df.columns:
        # coba tebak: ambil 2 kolom terakhir sebagai text,label
        if df.shape[1] >= 2:
            df = df.rename(columns={df.columns[-2]: "text", df.columns[-1]: "label"})
        else:
            raise ValueError(f"Tidak menemukan kolom text/label di {path}: {list(df.columns)}")
    return df[["text", "label"]].copy()


def _normalize(df):
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower().map(LABEL_ALIAS)
    bad = df["label"].isna().sum()
    if bad:
        print(f"    PERINGATAN: {bad} baris dengan label tak dikenal, dibuang.")
    df = df.dropna(subset=["label"])
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def _dist(df):
    return df["label"].value_counts().reindex(["positive", "negative", "neutral"]).to_dict()


def leakage_report(train, test, name):
    a = set(train["text"].str.lower().str.replace(r"\s+", " ", regex=True))
    b = set(test["text"].str.lower().str.replace(r"\s+", " ", regex=True))
    overlap = a & b
    print(f"  [{name}] cek kebocoran train<->test: {len(overlap)} kalimat identik "
          f"({len(overlap)/max(len(b),1)*100:.1f}% dari test)")
    if overlap:
        print("    -> ADA kebocoran. Untuk apple-to-apple yang sah, test HARUS held-out.")
        print("       Contoh:", list(overlap)[:3])
    return len(overlap)


def convert_acehx(acehx_root, out_root):
    src = os.path.join(acehx_root, "datasets", "Sentiment")
    out = os.path.join(out_root, "acehx_sentiment")
    os.makedirs(out, exist_ok=True)
    mapping = {"train": "train.csv", "valid": "validation.csv", "test": "test.csv"}
    splits = {}
    print("\n[AcehX Sentiment]")
    for std, fname in mapping.items():
        p = os.path.join(src, fname)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Tidak ada: {p}")
        df = _normalize(_read_any(p))
        df.to_csv(os.path.join(out, f"{std}.csv"), index=False)
        splits[std] = df
        print(f"  {std:5s}: {len(df):5d} kalimat  dist={_dist(df)}")
    leakage_report(splits["train"], splits["test"], "AcehX")
    # ekspektasi dari README AcehX: train 3352, valid 262, test 111
    print("  (ekspektasi README AcehX: train=3352, valid=262, test=111)")


def verify_nusax(nusax_root, out_root):
    out = os.path.join(out_root, "nusax_sentiment")
    os.makedirs(out, exist_ok=True)
    src = os.path.join(nusax_root, "acehnese")
    mapping = {"train": "train.csv", "valid": "valid.csv", "test": "test.csv"}
    print("\n[NusaX Acehnese]")
    if not os.path.isdir(src):
        print(f"  LEWAT: folder NusaX tidak ditemukan di {src}")
        return
    splits = {}
    for std, fname in mapping.items():
        p = os.path.join(src, fname)
        if not os.path.exists(p):
            print(f"  LEWAT: {p} tidak ada"); return
        df = _normalize(_read_any(p))
        df.to_csv(os.path.join(out, f"{std}.csv"), index=False)
        splits[std] = df
        print(f"  {std:5s}: {len(df):5d} kalimat  dist={_dist(df)}")
    leakage_report(splits["train"], splits["test"], "NusaX")
    print("  (ekspektasi NusaX: train=500, valid=100, test=400)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acehx_root", required=True)
    ap.add_argument("--nusax_root", required=True)
    ap.add_argument("--out_root", default="data")
    args = ap.parse_args()
    convert_acehx(args.acehx_root, args.out_root)
    verify_nusax(args.nusax_root, args.out_root)
    print("\nStandardisasi selesai. Skema seragam: kolom [id,text,label].")


if __name__ == "__main__":
    main()

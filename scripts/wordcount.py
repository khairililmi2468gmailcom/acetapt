#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
=====================================================================
wordcount.py  -- hitung kata manuskrip .tex (+ output GAMBAR)
=====================================================================
Membersihkan perintah/komentar LaTeX lalu menghitung total kata,
kata per-section, kata abstrak (ID & EN), jumlah sitasi/figur/tabel.
Sekarang JUGA menyimpan ringkasan sebagai gambar:
    figures/wordcount.png

Pemakaian:
  python scripts/wordcount.py            # otomatis pakai paper.tex
  python scripts/wordcount.py paper.tex  # atau sebut berkasnya
=====================================================================
"""
import re, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def strip_tex(s):
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", " ", s, flags=re.S)
    s = re.sub(r"\\(begin|end)\{[^}]*\}", " ", s)
    s = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", s)
    s = re.sub(r"[{}$&~\\^_]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def count(text):
    return len([w for w in strip_tex(text).split() if any(c.isalnum() for c in w)])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "paper.tex"
    if not os.path.exists(path):
        print(f"[!] berkas tidak ditemukan: {path}")
        print("    pakai: python scripts/wordcount.py [paper.tex]")
        return
    raw = open(path, encoding="utf-8").read()
    body = raw.split(r"\begin{document}", 1)[-1]

    total = count(body)
    print(f"Berkas: {path}")
    print("=" * 58)
    print(f"TOTAL kata (badan teks, perintah LaTeX dibuang): {total}")

    # per section
    sections = []
    parts = re.split(r"\\section\*?\{([^}]*)\}", body)
    if len(parts) > 1:
        print("\nPer-bagian:")
        for i in range(1, len(parts), 2):
            name = strip_tex(parts[i]) or "(tanpa judul)"
            c = count(parts[i + 1]) if i + 1 < len(parts) else 0
            sections.append((name, c))
            print(f"  {name[:40]:40s} {c:5d} kata")

    # abstrak ID & EN
    abstracts = []
    for lbl in ["Abstrak", "Abstract"]:
        m = re.search(lbl + r"\\par\}(.*?)\\par\}", body, flags=re.S)
        if m:
            c = count(m.group(1))
            abstracts.append((lbl, c))
            print(f"\nKata {lbl}: {c}")

    cites = len(re.findall(r"\\footcite", body))
    figs = len(re.findall(r"\\includegraphics", body))
    tabs = len(re.findall(r"\\begin\{table\}", body))
    refs = len(re.findall(r"\n\s*[A-Z][a-zA-Z]+,\s", body.split("Daftar Pustaka")[-1])) \
        if "Daftar Pustaka" in body else 0
    print("\n" + "-" * 58)
    print(f"Sitasi \\footcite          : {cites}")
    print(f"Entri Daftar Pustaka (~)  : {refs}")
    print(f"Figur (\\includegraphics)  : {figs}")
    print(f"Tabel (\\begin{{table}})     : {tabs}")

    # ---- GAMBAR ringkasan ----
    os.makedirs("figures", exist_ok=True)
    rows = [(n, c) for n, c in sections]
    for lbl, c in abstracts:
        rows.append((f"Abstrak ({lbl})" if lbl == "Abstrak" else f"Abstract ({lbl})", c))
    rows = rows[::-1]
    names = [r[0] for r in rows]; vals = [r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(rows) + 1.8))
    bars = ax.barh(range(len(rows)), vals, color="#2f6fb0", edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(names, fontsize=9)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, str(v), va="center", fontsize=9)
    ax.set_xlabel("jumlah kata")
    ax.set_title(f"Word count {os.path.basename(path)} — TOTAL badan teks: {total} kata\n"
                 f"{cites} sitasi · {refs} referensi · {figs} figur · {tabs} tabel",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    plt.tight_layout()
    plt.savefig("figures/wordcount.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("\nGambar ringkasan -> figures/wordcount.png")


if __name__ == "__main__":
    main()
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
predict_negation.py -- uji prediksi pada CONTOH KALIMAT NYATA AcehX-uji.
Cetak prediksi + baris LaTeX siap tempel ke tabel Analisis Kualitatif.

DISARANKAN memakai AceTAPT tunggal (model terkuat, sesuai caption tabel):
    MODEL_KIND=ours       python predict_negation.py
Mode lain juga bisa:
    MODEL_KIND=ensemble   python predict_negation.py
    MODEL_KIND=acehxbert  python predict_negation.py
"""
import os, sys, importlib.util

for cand in (os.path.join(os.path.dirname(__file__), "app.py"),
             os.path.join(os.path.dirname(__file__), "..", "app.py")):
    if os.path.exists(cand):
        spec = importlib.util.spec_from_file_location("app", cand)
        app = importlib.util.module_from_spec(spec); spec.loader.exec_module(app)
        break
else:
    sys.exit("app.py tidak ditemukan.")

EN2ID = {"negative": "negatif", "neutral": "netral", "positive": "positif"}

# (kalimat nyata AcehX-uji, label seharusnya) -- tanpa bahasa Indonesia
DATA = [
    ("hai gam pusaka katren ulapangan gam pusaka gam pukoe pei kah gam", "negative"),
    ("takolon gambar y oe ban tapuhudeb ka medakwa", "neutral"),
    ("burtoi bg munyo kapanyang sikula kacarong suemuengut got urueng hana sikula yg duk pemimpin guetanyo", "neutral"),
    ("goh lahee dron memank ka lage nyan ne peget program yg memajukan ekonomi masyarakat hai bangai hai", "negative"),
    ("leumeh aneuk muda kuliah golom leuh", "neutral"),
    ("makasi abu pesannya kamoe muda semoga abu sehat kelindong allah", "positive"),
    ("hargai karya seniman muda aceh bek na reupload video apache", "neutral"),
    ("katrep long cap wareuna puteeh ka sithon baro nyo lon coment", "positive"),
    ("saboh like bak long apache no copy berkarya copy", "positive"),
    ("mutueah jroh apachebryg laen copy paste", "positive"),
]

print(f"\nModel: {app.MODEL_LABEL}  (kind={app.KIND})")
print("=" * 96)
print(f"{'Kalimat':70s} {'Label':8s} {'Prediksi':9s} OK")
print("-" * 96)
benar = 0
rows = []
for teks, gold in DATA:
    label, _ = app.classify_text(teks)        # 'negative'/'neutral'/'positive'
    ok = (label == gold)
    benar += ok
    print(f"{teks[:70]:70s} {EN2ID[gold]:8s} {EN2ID[label]:9s} {'v' if ok else 'x'}")
    g, pr = EN2ID[gold], EN2ID[label]
    cell = pr if ok else "\\textbf{%s}" % pr
    rows.append(f"\\emph{{{teks}}} & {g} & {cell} \\\\")
print("-" * 96)
print(f"Benar: {benar}/{len(DATA)}")
print("\nBaris LaTeX (salin ke tab:qual):")
print("\n".join(rows))
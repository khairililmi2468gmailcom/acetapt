# Evaluasi Setara (Apple-to-Apple) Klasifikasi Sentimen Bahasa Aceh

Repositori ini berisi seluruh kode, pipeline, dan manuskrip untuk studi
klasifikasi sentimen bahasa Aceh yang **dievaluasi secara setara** pada dua
korpus: **NusaX** dan **AcehX**. Semua model dilatih dan diuji dengan resep,
pembagian data, dan metrik yang **identik**, sehingga perbandingannya sahih.

Penulis: Khairil Ilmi, Andrie Fadhlullah — Universitas Syiah Kuala.

---

## Ringkasan hasil (angka asli, terukur)

| Korpus | Sistem | macro-F1 |
|---|---|---|
| **NusaX** (n=400) | Metode kami (XLM-R L + TAPT, 5 seed) | **0,861 ± 0,017** — terbaik vs semua baseline terpublikasi |
| **AcehX** (n=111) | Ensemble 3 arsitektur (XLM-R + NusaBERT + IndoBERT) | **0,831** |
| AcehX (n=111) | AcehXBERT (bobot rilisan) | 0,825 |
| AcehX (n=111) | XLM-R L + TAPT (ensemble 5 seed) | 0,807 |
| AcehX (n=111) | XLM-R L + TAPT (rata-rata 5 seed) | 0,791 ± 0,019 |
| **Transfer** | AcehXBERT: AcehX → NusaX | **0,825 → 0,363** (runtuh) |

**Tiga temuan utama:**
1. Pada NusaX, sistem kami mencetak hasil terbaik yang dilaporkan (0,861).
2. Pada AcehX (korpus rumah AcehXBERT), ensemble model multilingual umum
   **setara secara statistik** dengan AcehXBERT (0,831 vs 0,825; selisih tidak
   signifikan menurut uji McNemar) — tanpa membangun korpus/kamus khusus.
3. Transfer antar-korpus **gagal** (AcehXBERT 0,825 → 0,363 di NusaX), sehingga
   perbandingan lintas-korpus yang lazim di literatur **tidak sahih**.

> Catatan integritas: angka di atas hasil terukur, bukan target. Pada test set
> 111 kalimat, selisih kecil berada dalam derau statistik — karena itu kami
> melaporkannya sebagai **paritas**, bukan "kemenangan". Ensemble dilaporkan apa
> adanya (rata-rata probabilitas, bukan model tunggal).

---

## Cara menjalankan — SEKALI JALAN

```bash
bash setup.sh            # buat venv + pasang dependensi (sekali saja)
source venv/bin/activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

bash run_all.sh          # SEMUA: data -> latih -> evaluasi -> figur -> PDF
```

`run_all.sh` menjalankan seluruh pipeline berurutan dan menghasilkan
`paper.pdf` di akhir:

| # | Tahap | Skrip |
|---|---|---|
| 0 | Siapkan & standarkan data | `prepare_data.py` |
| 1 | TAPT (MLM lanjutan) per korpus | `run_tapt.py` |
| 2 | Latih metode kami (5 seed, AcehX & NusaX) | `train_eval.py` |
| 3 | Latih ulang baseline (NusaBERT, IndoBERT) resep sama | `train_eval.py` |
| 4 | Evaluasi AcehXBERT rilisan apa adanya | `eval_released.py` |
| 5 | Ablation (TAPT, R-Drop, CE) di AcehX | `train_eval.py` |
| 6 | Ensemble heterogen di AcehX (tanpa latih ulang) | `ensemble_acehx.py` |
| 7 | CI bootstrap + uji McNemar | `journal_eval.py`, `bootstrap_ci.py` |
| 8 | Figur & tabel | `make_figures.py`, `make_paper_figures.py` |
| 9 | Bangun manuskrip PDF + hitung kata | `build.sh` |

### Hanya membangun manuskrip (tanpa melatih ulang)

```bash
bash build.sh            # figur -> compile paper.tex -> paper.pdf -> word count
```

---

## Struktur direktori

```
acehx_apple_to_apple/
├── paper.tex                 # manuskrip (format SINTA, 1 kolom, Palatino)
├── paper.pdf                 # hasil compile (dibuat oleh build.sh)
├── run_all.sh                # pipeline lengkap sekali jalan
├── build.sh                  # bangun PDF dari paper.tex
├── setup.sh                  # buat venv + dependensi
├── requirements.txt
├── data/
│   ├── acehx_sentiment/      # train/valid/test AcehX (id,text,label)
│   └── nusax_sentiment/      # train/valid/test NusaX
├── figures/                  # 9 figur paper (.pdf/.png) + tabel .csv
├── outputs/                  # checkpoint TAPT + prediksi per run
└── scripts/
    ├── prepare_data.py       # standarkan kedua korpus
    ├── run_tapt.py           # task-adaptive pretraining (MLM)
    ├── train_eval.py         # latih+uji multi-seed (model/dataset agnostik)
    ├── eval_released.py      # evaluasi AcehXBERT rilisan apa adanya
    ├── ensemble_acehx.py     # ensemble heterogen (pakai prediksi tersimpan)
    ├── journal_eval.py       # CI bootstrap, uji McNemar, figur jurnal
    ├── bootstrap_ci.py       # CI 95% untuk satu file prediksi
    ├── make_figures.py       # figur analisis (panjang, code-switching)
    ├── make_paper_figures.py # 9 figur final untuk paper.tex
    └── wordcount.py          # hitung kata manuskrip
```

---

## Kebutuhan sistem

- Python 3.10+, 1× GPU (diuji di NVIDIA H100, `bfloat16`).
- `pdflatex` (TeX Live): `sudo apt-get install texlive-latex-extra`.
- Dependensi Python di `requirements.txt` (`transformers==4.46.3`, dll.).

## Catatan reproduktibilitas

- Tokenisasi **identik** antara latih dan inferensi; pooling `[CLS]`.
- Seed 42–46; metrik macro-F1; pemilihan model hanya dari **validasi**.
- Data uji **tidak pernah** dipakai untuk menyetel model.

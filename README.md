# Evaluasi Setara Klasifikasi Sentimen Bahasa Aceh pada Dua Korpus

Repositori ini berisi kode, dataset processing, pipeline eksperimen, dan manuskrip penelitian untuk klasifikasi sentimen Bahasa Aceh menggunakan pendekatan evaluasi setara (*apple-to-apple evaluation*).

Penulis: Khairil Ilmi, Andrie Fadhlullah
Universitas Syiah Kuala

## Demo Aplikasi

Aplikasi demonstrasi dapat diakses melalui:

https://direction-calculations-rec-uni.trycloudflare.com/

Pengguna dapat memasukkan teks Bahasa Aceh dan memperoleh prediksi sentimen secara langsung.

---

## Kontribusi Utama

Penelitian ini mengevaluasi berbagai model klasifikasi sentimen Bahasa Aceh menggunakan:

* Korpus NusaX
* Korpus AcehX
* Prosedur pelatihan yang identik
* Pembagian data yang identik
* Metrik evaluasi yang identik

Dengan demikian, seluruh model dibandingkan secara adil dan dapat direproduksi.

---

## Hasil Utama

| Dataset | Model                                  | Macro-F1          |
| ------- | -------------------------------------- | ----------------- |
| NusaX   | XLM-R Large + TAPT                     | **0.861 ± 0.017** |
| AcehX   | Ensemble (XLM-R + NusaBERT + IndoBERT) | **0.831**         |
| AcehX   | AcehXBERT                              | 0.825             |
| AcehX   | XLM-R Large + TAPT Ensemble            | 0.807             |
| AcehX   | XLM-R Large + TAPT (5 seed)            | 0.791 ± 0.019     |

### Temuan Penting

1. XLM-R Large + TAPT mencapai hasil terbaik pada NusaX dengan macro-F1 0.861.
2. Pada AcehX, ensemble model multilingual umum menghasilkan performa yang setara secara statistik dengan AcehXBERT.
3. Transfer model antar korpus menunjukkan penurunan performa yang signifikan, sehingga evaluasi lintas korpus perlu dilakukan dengan hati-hati.

---

## Menjalankan Pipeline

### Instalasi

```bash
bash setup.sh
source venv/bin/activate

pip install torch==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

### Jalankan Seluruh Eksperimen

```bash
bash run_all.sh
```

Pipeline akan:

1. Menyiapkan data
2. Menjalankan TAPT
3. Melatih seluruh model
4. Mengevaluasi model
5. Membuat tabel dan figur
6. Mengompilasi manuskrip

Hasil akhir:

```text
paper.pdf
```

---

## Struktur Penting

```text
data/       Dataset
scripts/    Seluruh pipeline eksperimen
outputs/    Hasil training dan prediksi
figures/    Tabel dan gambar penelitian
paper.tex   Manuskrip utama
run_all.sh  Pipeline penuh
build.sh    Kompilasi manuskrip
```

---

## Reproduksibilitas

* Seed: 42–46
* Metrik: Macro-F1
* Pemilihan model berdasarkan validation set
* Test set tidak digunakan untuk tuning
* Tokenisasi dan prosedur inferensi identik pada seluruh eksperimen

---

## Sitasi

Jika repositori ini membantu penelitian Anda, mohon sitasikan karya terkait sesuai publikasi yang menyertainya.

#!/usr/bin/env bash
# =====================================================================
# build.sh -- bangun manuskrip PDF dari paper.tex
# =====================================================================
# Langkah:
#   1. generate 9 figur paper (scripts/make_paper_figures.py)
#   2. (opsional) tulis ulang confusion matrix + CI + McNemar dengan
#      angka TERUKUR bila prediksi tersimpan ada (journal_eval.py)
#   3. compile paper.tex -> paper.pdf (dua kali untuk referensi silang)
#   4. hitung kata manuskrip
#
# Pakai:  bash build.sh
# Butuh:  pdflatex (TeX Live) + python venv dengan matplotlib, sklearn,
#         pandas. Jika belum: sudo apt-get install texlive-latex-extra
# =====================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "############ 1/4  Generate figur paper ############"
python scripts/make_paper_figures.py

echo "############ 2/4  Evaluasi terukur (bila prediksi ada) ############"
if [ -f outputs/ensemble_hetero/test_predictions.csv ]; then
  python scripts/journal_eval.py \
      --ensemble outputs/ensemble_hetero/test_predictions.csv \
      --acehxbert outputs/acehxbert_released_acehx/test_predictions.csv || true
else
  echo "  (lewati: outputs/ensemble_hetero belum ada -- pakai figur hardcoded)"
fi

echo "############ 3/4  Compile paper.tex ############"
if ! command -v pdflatex >/dev/null 2>&1; then
  echo "  [!] pdflatex tidak ada. Instal: sudo apt-get install texlive-latex-extra"
  exit 1
fi
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
echo "  -> paper.pdf siap"

echo "############ 4/4  Word count ############"
python scripts/wordcount.py paper.tex

echo ""
echo "SELESAI. Buka paper.pdf."

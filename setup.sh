#!/usr/bin/env bash
# =====================================================================
# setup.sh - Persiapan lengkap eksperimen apple-to-apple
# =====================================================================
# Menyiapkan:
#   1. Virtual env + install requirements
#   2. Standardisasi dataset AcehX Sentiment ke skema seragam
#   3. Verifikasi/copy dataset NusaX
#   4. Cek kebocoran train/test (leakage)
#
# Jalankan dari dalam folder acehx_apple_to_apple/:
#   bash setup.sh
#
# Anda BISA mengubah path sumber lewat environment variable:
#   ACEHX_ROOT  : folder repo AcehX (berisi datasets/Sentiment, datasets/MLM)
#   NUSAX_ROOT  : folder nusax-main/datasets/sentiment
# =====================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# ---- 1. Path sumber (ubah bila perlu) -------------------------------
ACEHX_ROOT="${ACEHX_ROOT:-../AcehX}"
NUSAX_ROOT="${NUSAX_ROOT:-../acehnese_sentiment_project_20260513/nusax-main/datasets/sentiment}"
NUSAX_LEX="${NUSAX_LEX:-../acehnese_sentiment_project_20260513/nusax-main/datasets/lexicon}"

echo "================================================================"
echo " AcehX apple-to-apple setup"
echo "================================================================"
echo "  ACEHX_ROOT = $ACEHX_ROOT"
echo "  NUSAX_ROOT = $NUSAX_ROOT"
echo "  NUSAX_LEX  = $NUSAX_LEX"
echo ""

# ---- 2. Virtual env -------------------------------------------------
if [ ! -d venv ]; then
  echo "[setup] membuat virtual env..."
  python -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install -U pip wheel >/dev/null
echo "[setup] menginstal requirements (bisa beberapa menit)..."
pip install -r requirements.txt

# ---- 3. Struktur direktori data ------------------------------------
mkdir -p data/acehx_sentiment data/nusax_sentiment data/mlm outputs figures

# ---- 4. Standardisasi dataset AcehX --------------------------------
echo "[setup] standardisasi dataset AcehX Sentiment..."
python scripts/prepare_data.py \
  --acehx_root  "$ACEHX_ROOT" \
  --nusax_root  "$NUSAX_ROOT" \
  --out_root    data

echo ""
echo "================================================================"
echo " Setup selesai."
echo " Aktifkan env dengan:  source venv/bin/activate"
echo " Lanjut ke:            bash run_all.sh"
echo "================================================================"

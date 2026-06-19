#!/usr/bin/env bash
# =====================================================================
# run_all.sh -- PIPELINE LENGKAP SEKALI JALAN (apple-to-apple)
# =====================================================================
# Reproduksi SEMUA angka di paper.tex dengan satu perintah.
# Semua model dilatih & diuji dengan RESEP, SPLIT, dan METRIK identik.
#
# Pakai:
#   bash setup.sh && source venv/bin/activate
#   bash run_all.sh
#
# Estimasi di 1x H100: matriks penuh ~1-3 jam (5 seed per model).
# =====================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

ACEHX_CORPUS="${ACEHX_CORPUS:-./AcehX/datasets/MLM/AcehX_Corpus.txt}"
XLMR="xlm-roberta-large"
skip_if () { [ -e "$1" ] && { echo "  [skip] $1 sudah ada"; return 0; } || return 1; }

echo "############ 0. Siapkan data ############"
if [ -f data/acehx_sentiment/train.csv ]; then echo "  [skip] data sudah distandarkan"; else python scripts/prepare_data.py --acehx_root "${ACEHX_ROOT:-AcehX}" --nusax_root "${NUSAX_ROOT:-../nusax/datasets/sentiment}"; fi

echo "############ 1. TAPT (sekali per korpus) ############"
skip_if outputs/tapt_acehx/config.json || \
  python scripts/run_tapt.py --model_name $XLMR \
      --corpus "$ACEHX_CORPUS" --out_dir outputs/tapt_acehx --epochs 5
skip_if outputs/tapt_nusax/config.json || \
  python scripts/run_tapt.py --model_name $XLMR \
      --nusax_dir data/nusax_sentiment --out_dir outputs/tapt_nusax --epochs 5

echo "############ 2. Metode kami (XLM-R Large + TAPT), 5 seed ############"
python scripts/train_eval.py --dataset acehx --model_name $XLMR \
    --tapt_dir outputs/tapt_acehx --stage all --tag ours_acehx
python scripts/train_eval.py --dataset nusax --model_name $XLMR \
    --tapt_dir outputs/tapt_nusax --stage all --tag ours_nusax

echo "############ 3. Baseline dilatih ulang (resep sama), 5 seed ############"
python scripts/train_eval.py --dataset acehx --model_name LazarusNLP/NusaBERT-large \
    --no_tapt --stage all --tag nusabert_acehx
python scripts/train_eval.py --dataset nusax --model_name LazarusNLP/NusaBERT-large \
    --no_tapt --stage all --tag nusabert_nusax
python scripts/train_eval.py --dataset acehx --model_name indobenchmark/indobert-base-p1 \
    --no_tapt --stage all --tag indobert_acehx
python scripts/train_eval.py --dataset nusax --model_name indobenchmark/indobert-base-p1 \
    --no_tapt --stage all --tag indobert_nusax

echo "############ 4. AcehXBERT rilisan apa adanya (tanpa latih ulang) ############"
python scripts/eval_released.py --hf_model doniNlp/AcehXBERT-sentiment \
    --dataset acehx --tag acehxbert_released_acehx
python scripts/eval_released.py --hf_model doniNlp/AcehXBERT-sentiment \
    --dataset nusax --tag acehxbert_released_nusax

echo "############ 5. Ablation (1 seed) untuk metode kami ############"
python scripts/train_eval.py --dataset acehx --model_name $XLMR \
    --tapt_dir outputs/tapt_acehx --stage ablation --tag ablation_acehx

echo "############ 6. Ensemble heterogen di AcehX (tanpa latih ulang) ############"
python scripts/ensemble_acehx.py

echo "############ 7. Evaluasi jurnal: CI bootstrap + uji McNemar ############"
python scripts/journal_eval.py \
    --ensemble outputs/ensemble_hetero/test_predictions.csv \
    --acehxbert outputs/acehxbert_released_acehx/test_predictions.csv
python scripts/bootstrap_ci.py outputs/ensemble_hetero/test_predictions.csv

echo "############ 8. Figur & tabel ############"
python scripts/make_figures.py --out_root outputs --fig_dir figures \
    --main_tag ours_nusax_full_seed45 --ablation_tag ablation_acehx \
    --multiseed_tag ours_acehx --indonesian_csv data/nusax_sentiment/train.csv || true
python scripts/make_paper_figures.py

echo "############ 9. Bangun manuskrip PDF + word count ############"
bash build.sh

echo ""
echo "================== SELESAI =================="
echo "Manuskrip : paper.pdf"
echo "  - NusaX  : outputs/ours_nusax_summary.json     (~0,861)"
echo "  - AcehX tunggal  : outputs/ours_acehx_summary.json  (~0,791)"
echo "  - Ensemble AcehX : outputs/ensemble_hetero/         (~0,831)"
echo "  - AcehXBERT      : outputs/acehxbert_released_*      (0,825 / 0,363)"

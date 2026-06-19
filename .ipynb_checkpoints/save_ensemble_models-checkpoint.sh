#!/usr/bin/env bash
# Simpan 3 model (seed 42) untuk demo ensemble. Jalankan di server (GPU).
# ours (XLM-R+TAPT) mungkin sudah ada di outputs/ours_acehx_model.
set -e
echo "[1/3] NusaBERT-large ..."
SAVE_MODEL_DIR=outputs/nusabert_acehx_model python scripts/train_eval.py \
  --dataset acehx --model_name LazarusNLP/NusaBERT-large \
  --stage single --tag nusabert_save --seed 42

echo "[2/3] IndoBERT-base ..."
SAVE_MODEL_DIR=outputs/indobert_acehx_model python scripts/train_eval.py \
  --dataset acehx --model_name indobenchmark/indobert-base-p1 \
  --no_tapt --stage single --tag indobert_save --seed 42

echo "[3/3] AceTAPT (XLM-R+TAPT) -- lewati bila outputs/ours_acehx_model sudah ada."
if [ ! -d outputs/ours_acehx_model ]; then
  SAVE_MODEL_DIR=outputs/ours_acehx_model python scripts/train_eval.py \
    --dataset acehx --tapt_dir outputs/tapt_acehx --stage single --tag ours_save --seed 42
fi
echo "Selesai. 3 model siap: outputs/{ours,nusabert,indobert}_acehx_model"

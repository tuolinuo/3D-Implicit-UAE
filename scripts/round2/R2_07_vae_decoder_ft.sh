#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 7: VAE decoder-only finetune (the yellow-bias remedy, task 5).
#   1) eval-vae on released GaussianVAE (baseline)
#   2) train-vae --decoder-only (encoder frozen -> DiT latents stay aligned)
#   3) eval-vae on the finetuned decoder
#   4) before/after bench
#   5) optional: re-run DiT eval with --vae <finetuned> via a symlinked view run
# Usage: GPU=1 bash ~/gd/round2_scripts/R2_07_vae_decoder_ft.sh
# Env:   DATA_DIR=~/gd/v4_rubble  STEPS=2000  LR=1e-5  SCENES=12  RENDER=4

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GD_ROOT="${GD_ROOT:-$HOME/gd}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
GPU="${GPU:-0}"
DATA_DIR="${DATA_DIR:-$GD_ROOT/v4_rubble}"
RUN_DEC="${RUN_DIR:-$GD_ROOT/runs/v4_rubble_vae_dec}"
RUN_BASE="${RUN_BASE:-$GD_ROOT/runs/v4_rubble_vae_eval_base}"
RUN_AFTER="${RUN_AFTER:-$GD_ROOT/runs/v4_rubble_vae_eval_ft}"
STEPS="${STEPS:-2000}"
LR="${LR:-1e-5}"
SCENES="${SCENES:-12}"
RENDER="${RENDER:-4}"
WORKERS="${WORKERS:-2}"
DO_DIT_EVAL="${DO_DIT_EVAL:-1}"
LOG_DIR="$GD_ROOT/logs"
REPORT_DIR="$GD_ROOT/reports/round2"

if [ -f "$HOME/gd_env.sh" ]; then
  set +u  # conda activate 里可能引用未定义的 CONDA_PREFIX；set -u 下会报 unbound variable
  source "$HOME/gd_env.sh"
  set -u
fi
mkdir -p "$LOG_DIR" "$REPORT_DIR"
cd "$REPO_DIR"

if [ ! -f "$DATA_DIR/manifests/test.jsonl" ]; then
  echo "[ERROR] missing $DATA_DIR/manifests/test.jsonl"
  exit 2
fi

echo "=== [1/5] eval-vae: released GaussianVAE baseline ==="
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh eval-vae \
  --out "$DATA_DIR" --run "$RUN_BASE" \
  --split test --scenes "$SCENES" --render "$RENDER" \
  --camera v4 --v4-root "$V4_ROOT" --domain rubble \
  2>&1 | tee "$LOG_DIR/round2_07_vae_eval_base.log"

echo "=== [2/5] train-vae --decoder-only ($STEPS steps, lr=$LR) ==="
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh train-vae \
  --out "$DATA_DIR" --run "$RUN_DEC" --steps "$STEPS" --lr "$LR" \
  --decoder-only --workers "$WORKERS" \
  2>&1 | tee "$LOG_DIR/round2_07_train_vae.log"

echo "=== [3/5] eval-vae: finetuned decoder ==="
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh eval-vae \
  --out "$DATA_DIR" --run "$RUN_AFTER" --vae "$RUN_DEC/vae" \
  --split test --scenes "$SCENES" --render "$RENDER" \
  --camera v4 --v4-root "$V4_ROOT" --domain rubble \
  2>&1 | tee "$LOG_DIR/round2_07_vae_eval_after.log"

echo "=== [4/5] bench: VAE before vs after ==="
bash scripts/gdit.sh bench \
  --inputs "rubble_vae_before=$RUN_BASE/vae_eval/metrics.json" "rubble_vae_after=$RUN_AFTER/vae_eval/metrics.json" \
  --out "$REPORT_DIR/round2_vae_before_after" \
  --title "V4 rubble VAE 解码器微调 before/after (yellow_bias & recon PSNR)" \
  2>&1 | tee "$LOG_DIR/round2_07_vae_bench.log"

if [ "$DO_DIT_EVAL" = "1" ] && [ -f "$GD_ROOT/runs/v4_rubble_ft/latest.json" ]; then
  echo "=== [5/5] DiT eval re-run with the finetuned VAE (view-run symlink) ==="
  VIEW_RUN="$GD_ROOT/runs/v4_rubble_ft_vae_eval"
  mkdir -p "$VIEW_RUN"
  cp "$GD_ROOT/runs/v4_rubble_ft/latest.json" "$VIEW_RUN/latest.json"
  ln -sfn "$GD_ROOT/runs/v4_rubble_ft/checkpoints" "$VIEW_RUN/checkpoints"
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh eval \
    --out "$DATA_DIR" --run "$VIEW_RUN" --vae "$RUN_DEC/vae" \
    --camera v4 --v4-root "$V4_ROOT" --domain rubble \
    --scenes "$SCENES" --render "$RENDER" \
    2>&1 | tee "$LOG_DIR/round2_07_dit_eval_vae_ft.log"
else
  echo "[SKIP] [5/5] DiT eval with finetuned VAE (DO_DIT_EVAL=$DO_DIT_EVAL or no v4_rubble_ft/latest.json)"
fi

echo "=== ROUND2 VAE DECODER FINETUNE DONE ==="
echo "Report: $REPORT_DIR/round2_vae_before_after.md"

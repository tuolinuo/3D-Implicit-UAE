#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 4: per-domain DiT finetune (2000 steps, start from released GaussianDiT-B)
# and before/after evaluation on sciart / matrixcity / whu_omvs.
# Usage: GPU=1 bash ~/gd/round2_scripts/R2_04_other_domains_finetune.sh
# Env:   DOMAINS='sciart matrixcity whu_omvs'  STEPS=2000  SCENES=12  RENDER=4
#        SKIP_TRAIN=1 (eval only)  LR=2e-5 (optional override)

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GD_ROOT="${GD_ROOT:-$HOME/gd}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
GPU="${GPU:-0}"
DOMAINS="${DOMAINS:-sciart matrixcity whu_omvs}"
STEPS="${STEPS:-2000}"
SCENES="${SCENES:-12}"
RENDER="${RENDER:-4}"
SAMPLE_STEPS="${SAMPLE_STEPS:-50}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
TRAIN_WORKERS="${TRAIN_WORKERS:-2}"
BATCH_TOKENS="${BATCH_TOKENS:-8192}"
LOG_DIR="$GD_ROOT/logs"
REPORT_DIR="$GD_ROOT/reports/round2"

if [ -f "$HOME/gd_env.sh" ]; then
  set +u  # conda activate 里可能引用未定义的 CONDA_PREFIX；set -u 下会报 unbound variable
  source "$HOME/gd_env.sh"
  set -u
fi
mkdir -p "$LOG_DIR" "$REPORT_DIR"
cd "$REPO_DIR"

for d in $DOMAINS; do
  DATA="$GD_ROOT/v4_$d"
  RUN="$GD_ROOT/runs/v4_${d}_ft"
  if [ ! -d "$DATA/latents/packed/train" ]; then
    echo "[ERROR] missing $DATA/latents/packed/train; run R2_02 first."
    exit 2
  fi
  if [ "$SKIP_TRAIN" != "1" ]; then
    echo "=== [train] $d -> $RUN ($STEPS steps) ==="
    TRAIN_ARGS=(train --out "$DATA" --run "$RUN" --steps "$STEPS" --batch-tokens "$BATCH_TOKENS" --workers "$TRAIN_WORKERS")
    if [ -n "${LR:-}" ]; then TRAIN_ARGS+=(--lr "$LR"); fi
    CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh "${TRAIN_ARGS[@]}" \
      2>&1 | tee "$LOG_DIR/round2_04_train_${d}.log"
  fi
  if [ ! -f "$RUN/latest.json" ]; then echo "[ERROR] missing $RUN/latest.json"; exit 3; fi
  echo "=== [eval] $d (released + finetuned) ==="
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh eval \
    --out "$DATA" --run "$RUN" \
    --camera v4 --v4-root "$V4_ROOT" --domain "$d" \
    --scenes "$SCENES" --render "$RENDER" --sample-steps "$SAMPLE_STEPS" \
    2>&1 | tee "$LOG_DIR/round2_04_eval_${d}.log"
done

echo "=== BEFORE/AFTER BENCH ACROSS DOMAINS ==="
# 每域完整 eval 的 metrics.json 同时有 released_* 与 finetuned_*：bench 一行内给 Δ 与逐项判定。
INPUTS=()
for d in rubble $DOMAINS; do
  FT="$GD_ROOT/runs/v4_${d}_ft/eval/metrics.json"
  [ -f "$FT" ] && INPUTS+=("${d}_finetuned=$FT")
done
if [ "${#INPUTS[@]}" -eq 0 ]; then echo "[ERROR] no finetuned eval metrics found"; exit 4; fi
bash scripts/gdit.sh bench --inputs "${INPUTS[@]}" \
  --out "$REPORT_DIR/round2_multidomain_before_after" \
  --title "V4 多域 before/after: released vs DiT finetune ${STEPS} steps" \
  2>&1 | tee "$LOG_DIR/round2_04_bench.log"

echo "=== ROUND2 OTHER-DOMAINS FINETUNE DONE ==="
echo "Report: $REPORT_DIR/round2_multidomain_before_after.md"

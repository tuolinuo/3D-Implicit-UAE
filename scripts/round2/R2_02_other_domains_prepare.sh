#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 2: expand data coverage to the other three V4 domains
#   (sciart, matrixcity, whu_omvs): sparse audit -> prepare -> VAE latents.
# Usage (pilot, 12 tiles per domain):  GPU=1 LIMIT=12 bash ~/gd/round2_scripts/R2_02_other_domains_prepare.sh
# Usage (full,  all tiles per domain):  GPU=1 LIMIT=0  bash ~/gd/round2_scripts/R2_02_other_domains_prepare.sh

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GD_ROOT="${GD_ROOT:-$HOME/gd}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
GPU="${GPU:-0}"
DOMAINS="${DOMAINS:-sciart matrixcity whu_omvs}"
LIMIT="${LIMIT:-12}"          # 0 = full domain
WORKERS="${WORKERS:-4}"
MIN_G="${MIN_G:-}"           # 可选：覆盖 min-gaussians 阈值（sciart 候选全 <5000 时可用 MIN_G=1000）
LOG_DIR="$GD_ROOT/logs"
AUDIT_DIR="$GD_ROOT/reports/sparse_audit"

if [ -f "$HOME/gd_env.sh" ]; then
  set +u  # conda activate 里可能引用未定义的 CONDA_PREFIX；set -u 下会报 unbound variable
  source "$HOME/gd_env.sh"
  set -u
fi
mkdir -p "$LOG_DIR" "$AUDIT_DIR"
cd "$REPO_DIR"

echo "=== [1/2] SPARSE AUDIT (index metadata + GT contact sheet) ==="
for d in $DOMAINS; do
  echo "--- sparse-audit $d ---"
  bash scripts/gdit.sh sparse-audit \
    --root "$V4_ROOT" --dataset "$d" --out "$AUDIT_DIR/$d" \
    --thresholds 0,1000,5000,10000,20000,30000,50000 \
    --sheet --sheet-limit 24 --views 1 --top 20 \
    2>&1 | tee "$LOG_DIR/round2_02_sparse_${d}.log"
done

echo "=== [2/2] PREPARE + LATENTS FOR: $DOMAINS (LIMIT=$LIMIT) ==="
for d in $DOMAINS; do
  echo "--- prepare $d -> $GD_ROOT/v4_$d ---"
  ARGS=(prepare --root "$V4_ROOT" --dataset "$d" --out "$GD_ROOT/v4_$d" --workers "$WORKERS" --dedup-policy disambiguate)
  if [ "$LIMIT" -gt 0 ]; then ARGS+=(--limit "$LIMIT"); fi
  if [ -n "$MIN_G" ]; then ARGS+=(--min-gaussians "$MIN_G"); fi
  bash scripts/gdit.sh "${ARGS[@]}" 2>&1 | tee "$LOG_DIR/round2_02_prepare_${d}.log"
  echo "--- latents $d ---"
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh latents --out "$GD_ROOT/v4_$d" \
    2>&1 | tee "$LOG_DIR/round2_02_latents_${d}.log"
done

echo "=== ROUND2 OTHER-DOMAINS PREPARE DONE ==="

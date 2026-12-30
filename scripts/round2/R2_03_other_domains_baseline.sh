#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 3: zero-shot released baseline on the three new domains
#   + one cross-domain bench table (including rubble baseline if already run).
# Usage: GPU=1 bash ~/gd/round2_scripts/R2_03_other_domains_baseline.sh

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GD_ROOT="${GD_ROOT:-$HOME/gd}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
GPU="${GPU:-0}"
DOMAINS="${DOMAINS:-sciart matrixcity whu_omvs}"
SCENES="${SCENES:-12}"
RENDER="${RENDER:-4}"
SAMPLE_STEPS="${SAMPLE_STEPS:-50}"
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
  RUN_REL="$GD_ROOT/runs/v4_${d}_released"
  if [ ! -f "$DATA/manifests/test.jsonl" ]; then
    echo "[ERROR] missing $DATA/manifests/test.jsonl; run R2_02 first."
    exit 2
  fi
  echo "=== [released-only] $d ==="
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh eval \
    --out "$DATA" --run "$RUN_REL" --released-only \
    --camera v4 --v4-root "$V4_ROOT" --domain "$d" \
    --scenes "$SCENES" --render "$RENDER" --sample-steps "$SAMPLE_STEPS" \
    2>&1 | tee "$LOG_DIR/round2_03_released_${d}.log"
done

echo "=== CROSS-DOMAIN RELEASED BASELINE BENCH ==="
INPUTS=()
for d in rubble $DOMAINS; do
  F="$GD_ROOT/runs/v4_${d}_released/eval/metrics.json"
  if [ -f "$F" ]; then INPUTS+=("${d}_released=$F"); fi
done
if [ "${#INPUTS[@]}" -eq 0 ]; then echo "[ERROR] no released metrics found"; exit 3; fi
bash scripts/gdit.sh bench --inputs "${INPUTS[@]}" \
  --out "$REPORT_DIR/round2_released_baseline_all_domains" \
  --title "V4 多域 zero-shot released 定量基线 (round2 protocol)" \
  2>&1 | tee "$LOG_DIR/round2_03_bench.log"

echo "=== ROUND2 OTHER-DOMAINS BASELINE DONE ==="
echo "Report: $REPORT_DIR/round2_released_baseline_all_domains.md"

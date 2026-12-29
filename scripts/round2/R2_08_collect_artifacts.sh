#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 8: collect round2 artefacts (metrics / reports / logs / images).
# Builds round2_artifacts.tar.gz (no .ply/.pt/.npy/.npz) and a file manifest.
# Usage: bash ~/gd/round2_scripts/R2_08_collect_artifacts.sh

GD_ROOT="${GD_ROOT:-$HOME/gd}"
LOG_DIR="$GD_ROOT/logs"
REPORT_DIR="$GD_ROOT/reports"
OUT_TAR="$REPORT_DIR/round2_artifacts.tar.gz"
MANIFEST="$REPORT_DIR/round2_artifact_manifest.txt"

shopt -s nullglob
cd "$GD_ROOT"
mkdir -p "$REPORT_DIR"

ITEMS=()
for p in reports logs runs/v4_*_released/eval runs/v4_*_ft/eval runs/v4_rubble_vae_eval_base/vae_eval runs/v4_rubble_vae_eval_ft/vae_eval runs/v4_rubble_ft_vae_eval/eval infer/round2_orbit infer/round2_sparse_rubble infer/v4_domains_recon; do
  [ -e "$p" ] && ITEMS+=("$p")
done
echo "collecting ${#ITEMS[@]} paths"
printf '%s\n' "${ITEMS[@]}" | tee "$MANIFEST"

tar -czf "$OUT_TAR" --exclude='*.ply' --exclude='*.pt' --exclude='*.npy' --exclude='*.npz' "${ITEMS[@]}"
echo "=== ROUND2 ARTIFACTS COLLECTED ==="
ls -lh "$OUT_TAR"
echo "Download with:  scp <a05>:$OUT_TAR ."

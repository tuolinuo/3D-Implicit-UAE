#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 5: inspect the sparse rubble tiles that were skipped by the
# 50k-Gaussian threshold: metadata audit + GT contact sheet + low-threshold
# re-prepare + real-camera recon renders of the top sparse tiles.
# Usage: GPU=1 bash ~/gd/round2_scripts/R2_05_sparse_rubble_probe.sh
# Env:   N=4 (how many sparse tiles to render), MIN_G=1000 (new threshold)

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GD_ROOT="${GD_ROOT:-$HOME/gd}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
GPU="${GPU:-0}"
N="${N:-4}"
MIN_G="${MIN_G:-1000}"
WORKERS="${WORKERS:-4}"
LOG_DIR="$GD_ROOT/logs"
AUDIT_DIR="$GD_ROOT/reports/sparse_audit/rubble"
LOW_DIR="$GD_ROOT/v4_rubble_low"
OUT_BASE="$GD_ROOT/infer/round2_sparse_rubble"

if [ -f "$HOME/gd_env.sh" ]; then
  set +u  # conda activate 里可能引用未定义的 CONDA_PREFIX；set -u 下会报 unbound variable
  source "$HOME/gd_env.sh"
  set -u
fi
mkdir -p "$LOG_DIR" "$OUT_BASE"
cd "$REPO_DIR"

echo "=== [1/4] SPARSE AUDIT: rubble ==="
bash scripts/gdit.sh sparse-audit \
  --root "$V4_ROOT" --dataset rubble --out "$AUDIT_DIR" \
  --thresholds 0,1000,5000,10000,20000,30000,50000 \
  --sheet --sheet-limit 24 --views 1 --top 20 \
  2>&1 | tee "$LOG_DIR/round2_05_sparse_audit.log"

echo "=== [2/4] LOW-THRESHOLD PREPARE (min_gaussians=$MIN_G -> $LOW_DIR) ==="
bash scripts/gdit.sh prepare \
  --root "$V4_ROOT" --dataset rubble --out "$LOW_DIR" \
  --min-gaussians "$MIN_G" --workers "$WORKERS" \
  2>&1 | tee "$LOG_DIR/round2_05_prepare_low.log"

echo "=== [3/4] PICK TOP SPARSE TILES ==="
PREVIEW_TSV="$AUDIT_DIR/preview_targets.tsv"
python - "$AUDIT_DIR/sparse_audit.json" "$N" > "$PREVIEW_TSV" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
n = int(sys.argv[2])
rows = d.get('preview_targets') or []
for r in rows[:n]:
    print(str(r.get('split', 'train')) + '\t' + str(r.get('sid')))
PYEOF
cat "$PREVIEW_TSV"

echo "=== [4/4] REAL-CAMERA RECON RENDERS FOR TOP SPARSE TILES ==="
while IFS=$'\t' read -r sp sid; do
  [ -z "$sp" ] && continue
  echo "--- sparse recon: split=$sp sid=$sid ---"
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh infer --mode recon \
    --out "$LOW_DIR" --split "$sp" --scene "$sid" \
    --domain rubble --camera v4 --v4-root "$V4_ROOT" \
    --save "$OUT_BASE/$sp/$sid" \
    2>&1 | tee "$LOG_DIR/round2_05_recon_${sid}.log" || echo "[WARN] recon failed for $sid"
done < "$PREVIEW_TSV"

echo "=== ROUND2 SPARSE RUBBLE PROBE DONE ==="
echo "Audit:   $AUDIT_DIR/sparse_audit.md"
echo "Sheet:   $AUDIT_DIR/sparse_gt_sheet.jpg (if GT images were found)"
echo "Renders: $OUT_BASE/<split>/<sid>/"

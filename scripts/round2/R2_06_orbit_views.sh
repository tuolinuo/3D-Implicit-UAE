#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 6: 3D multi-angle orbit visualisation (contact sheet / optional GIF).
# For each prepared domain / test scene 0: recon render -> orbit on source 3DGS +
# VAE-recon PLY; optionally also a complete-inference orbit.
# Usage: GPU=1 bash ~/gd/round2_scripts/R2_06_orbit_views.sh
# Env:   DOMAINS='rubble sciart matrixcity whu_omvs'  VIEWS=8  ELEVATIONS='20 45'
#        DO_COMPLETE=1  ORBIT_SCENE=0  ORBIT_GIF=0

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GD_ROOT="${GD_ROOT:-$HOME/gd}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
GPU="${GPU:-0}"
DOMAINS="${DOMAINS:-rubble sciart matrixcity whu_omvs}"
VIEWS="${VIEWS:-8}"
ELEVATIONS="${ELEVATIONS:-20 45}"
ORBIT_SCENE="${ORBIT_SCENE:-0}"
DO_COMPLETE="${DO_COMPLETE:-1}"
ORBIT_GIF="${ORBIT_GIF:-0}"
LOG_DIR="$GD_ROOT/logs"
OUT_BASE="$GD_ROOT/infer/round2_orbit"

if [ -f "$HOME/gd_env.sh" ]; then
  set +u  # conda activate 里可能引用未定义的 CONDA_PREFIX；set -u 下会报 unbound variable
  source "$HOME/gd_env.sh"
  set -u
fi
mkdir -p "$LOG_DIR" "$OUT_BASE"
cd "$REPO_DIR"

max_scale_for() {
  case "$1" in
    rubble) echo 1000;;
    whu_omvs) echo 50;;
    sciart) echo 100;;
    matrixcity) echo 400;;
    *) echo 1000;;
  esac
}

for d in $DOMAINS; do
  DATA="$GD_ROOT/v4_$d"
  if [ ! -f "$DATA/manifests/test.jsonl" ]; then echo "[SKIP] $d: no prepared data"; continue; fi
  SAVE="$OUT_BASE/$d"
  MS=$(max_scale_for "$d")

  echo "=== [$d] recon + orbit ==="
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh infer --mode recon \
    --out "$DATA" --split test --scene "$ORBIT_SCENE" \
    --domain "$d" --camera v4 --v4-root "$V4_ROOT" \
    --save "$SAVE/recon" \
    2>&1 | tee "$LOG_DIR/round2_06_recon_${d}.log"

  SID=$(python - "$SAVE/recon/summary.json" <<'PYEOF'
import json, sys
print(json.load(open(sys.argv[1], encoding='utf-8')).get('scene', ''))
PYEOF
)
  PLY=$(python - "$SAVE/recon/summary.json" <<'PYEOF'
import json, sys
print(json.load(open(sys.argv[1], encoding='utf-8')).get('ply', ''))
PYEOF
)
  if [ -n "$SID" ] && [ -f "$PLY" ]; then
    GIF_ARGS=(); [ "$ORBIT_GIF" = "1" ] && GIF_ARGS=(--gif)
    bash scripts/gdit.sh orbit \
      --save "$SAVE/orbit_recon" --out "$DATA" --scene "$SID" \
      --ply "vae_recon=$PLY" \
      --views "$VIEWS" --elevations $ELEVATIONS \
      --max-scale "$MS" "${GIF_ARGS[@]}" \
      2>&1 | tee "$LOG_DIR/round2_06_orbit_recon_${d}.log"
  else
    echo "[WARN] $d: no recon PLY, skip orbit"
  fi

  if [ "$DO_COMPLETE" = "1" ] && [ -d "$DATA/latents/packed/test" ]; then
    echo "=== [$d] complete + orbit ==="
    CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh infer --mode complete \
      --out "$DATA" --split test --scene "$ORBIT_SCENE" \
      --domain "$d" --camera v4 --v4-root "$V4_ROOT" \
      --seeds 0 --save "$SAVE/complete" \
      2>&1 | tee "$LOG_DIR/round2_06_complete_${d}.log" || echo "[WARN] complete infer failed for $d"
    CPLY="$SAVE/complete/${SID}_complete_seed0.ply"
    VPLY="$SAVE/complete/${SID}_vae.ply"
    if [ -f "$CPLY" ]; then
      PLY_ARGS=("complete=$CPLY")
      [ -f "$VPLY" ] && PLY_ARGS+=("vae=$VPLY")
      bash scripts/gdit.sh orbit \
        --save "$SAVE/orbit_complete" --out "$DATA" --scene "$SID" \
        --ply "${PLY_ARGS[@]}" \
        --views "$VIEWS" --elevations $ELEVATIONS \
        --max-scale "$MS" \
        2>&1 | tee "$LOG_DIR/round2_06_orbit_complete_${d}.log" || echo "[WARN] orbit complete failed for $d"
    fi
  fi
done

echo "=== ROUND2 ORBIT VIEWS DONE ==="
echo "Outputs: $OUT_BASE/<domain>/orbit_recon/*.jpg"

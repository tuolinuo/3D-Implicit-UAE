#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 1: rubble quantitative baseline with the round2 evaluate
#   * re-evaluate existing v4_rubble_ft (6-column strip + unknown-region metrics)
#   * zero-shot released-only baseline (no latest.json needed)
#   * bench report: released vs finetuned
# Usage:  GPU=1 bash ~/gd/round2_scripts/R2_01_rubble_baseline.sh

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GD_ROOT="${GD_ROOT:-$HOME/gd}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
GPU="${GPU:-0}"
SCENES="${SCENES:-12}"
RENDER="${RENDER:-4}"
SAMPLE_STEPS="${SAMPLE_STEPS:-50}"
LOG_DIR="$GD_ROOT/logs"
REPORT_DIR="$GD_ROOT/reports/round2"
DATA="$GD_ROOT/v4_rubble"
RUN_FT="$GD_ROOT/runs/v4_rubble_ft"
RUN_REL="$GD_ROOT/runs/v4_rubble_released"

if [ -f "$HOME/gd_env.sh" ]; then
  set +u  # conda activate 里可能引用未定义的 CONDA_PREFIX；set -u 下会报 unbound variable
  source "$HOME/gd_env.sh"
  set -u
fi
mkdir -p "$LOG_DIR" "$REPORT_DIR"
cd "$REPO_DIR"

if [ ! -f "$DATA/manifests/test.jsonl" ]; then
  echo "[ERROR] $DATA/manifests/test.jsonl missing; run round1 prepare+latents on rubble first."
  exit 2
fi

echo "=== [1/3] RE-EVALUATE v4_rubble_ft (round2 evaluate: unobs metrics + 6-col strip) ==="
if [ -f "$RUN_FT/latest.json" ]; then
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh eval \
    --out "$DATA" --run "$RUN_FT" \
    --camera v4 --v4-root "$V4_ROOT" --domain rubble \
    --scenes "$SCENES" --render "$RENDER" --sample-steps "$SAMPLE_STEPS" \
    2>&1 | tee "$LOG_DIR/round2_01_rubble_ft_eval.log"
else
  echo "[WARN] $RUN_FT/latest.json missing; skipping finetuned eval."
fi

echo "=== [2/3] ZERO-SHOT RELEASED-ONLY BASELINE (no finetuned checkpoint) ==="
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/gdit.sh eval \
  --out "$DATA" --run "$RUN_REL" --released-only \
  --camera v4 --v4-root "$V4_ROOT" --domain rubble \
  --scenes "$SCENES" --render "$RENDER" --sample-steps "$SAMPLE_STEPS" \
  2>&1 | tee "$LOG_DIR/round2_01_rubble_released_eval.log"

echo "=== [3/3] BENCH: rubble released vs finetuned ==="
# 说明：完整 eval 的 metrics.json 同时包含 released_* 与 finetuned_* 两套指标，
# bench 会在一行内给出 ΔMSE / Δacc 与逐项 delta；这正是 B0 → B1 的配对比。
if [ -f "$RUN_FT/eval/metrics.json" ]; then
  bash scripts/gdit.sh bench \
    --inputs "rubble_finetuned=$RUN_FT/eval/metrics.json" \
    --out "$REPORT_DIR/round2_rubble_baseline" \
    --title "V4 rubble 定量基线: zero-shot released vs DiT 微调2000步" \
    2>&1 | tee "$LOG_DIR/round2_01_bench.log"
  echo "--- consistency check: released-only run vs released_* column of full eval ---"
  python - "$RUN_REL/eval/metrics.json" "$RUN_FT/eval/metrics.json" <<'PYEOF'
import json, sys
a = json.load(open(sys.argv[1], encoding="utf-8")).get("summary", {})
b = json.load(open(sys.argv[2], encoding="utf-8")).get("summary", {})
keys = [k for k in a if k.startswith("released_") and k in b]
for k in keys:
    print(f"  {k}: released_only={a[k]:.6g} full_eval={b[k]:.6g} diff={a[k]-b[k]:+.3g}")
print("  (diff 应为 0：说明 --released-only 与完整 eval 的 released 列一致，B0 可复现)")
PYEOF
else
  bash scripts/gdit.sh bench \
    --inputs "rubble_released=$RUN_REL/eval/metrics.json" \
    --out "$REPORT_DIR/round2_rubble_baseline" \
    --title "V4 rubble zero-shot released baseline" \
    2>&1 | tee "$LOG_DIR/round2_01_bench.log"
fi

echo "=== ROUND2 RUBBLE BASELINE DONE ==="
echo "Report: $REPORT_DIR/round2_rubble_baseline.md"

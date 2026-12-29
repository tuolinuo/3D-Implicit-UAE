#!/usr/bin/env bash
set -euo pipefail
# Round2 full pipeline driver: runs R2_00 .. R2_08 in order.
# You can run a sub-range: START_STEP=1 END_STEP=4 bash R2_99_run_all.sh
# Step index: 0=deploy, 1=rubble baseline, 2=other-domain prepare,
#             3=other-domain released baseline, 4=other-domain finetune,
#             5=sparse rubble probe, 6=orbit views, 7=vae decoder ft, 8=collect

SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
START_STEP="${START_STEP:-0}"
END_STEP="${END_STEP:-8}"
FILES=(
  "R2_00_deploy_and_test.sh"
  "R2_01_rubble_baseline.sh"
  "R2_02_other_domains_prepare.sh"
  "R2_03_other_domains_baseline.sh"
  "R2_04_other_domains_finetune.sh"
  "R2_05_sparse_rubble_probe.sh"
  "R2_06_orbit_views.sh"
  "R2_07_vae_decoder_ft.sh"
  "R2_08_collect_artifacts.sh"
)
for i in $(seq "$START_STEP" "$END_STEP"); do
  f="$SCRIPT_DIR/${FILES[$i]}"
  echo "############################################################"
  echo "##### STEP $i / 8 : $f"
  echo "############################################################"
  bash "$f"
done
echo "=== ROUND2 PIPELINE RANGE [$START_STEP..$END_STEP] DONE ==="

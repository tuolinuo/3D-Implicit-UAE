#!/usr/bin/env bash
set -euo pipefail
# Round2 Stage 0: deploy gdit_upgrade_round2.zip into ~/3D-Implicit-UAE,
# run the full CPU unit test suite, and print the new round2 CLI surface.
# Usage:  bash ~/gd/round2_scripts/R2_00_deploy_and_test.sh

export V4_ROOT="${V4_ROOT:-/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4}"
REPO_DIR="${REPO_DIR:-$HOME/3D-Implicit-UAE}"
GDIT_DIR="${GDIT_DIR:-$HOME/GaussianDiT}"
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
ZIP_PATH="${ZIP_PATH:-$SCRIPT_DIR/gdit_upgrade_round2.zip}"
LOG_DIR="${LOG_DIR:-$HOME/gd/logs}"
PY="${PY:-python}"

if [ -f "$HOME/gd_env.sh" ]; then
  set +u  # conda activate 里可能引用未定义的 CONDA_PREFIX；set -u 下会报 unbound variable
  # shellcheck disable=SC1090
  source "$HOME/gd_env.sh"
  set -u
fi
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/round2_00_deploy.log"

{
  echo "=== ROUND2 STAGE 0: DEPLOY + TESTS ==="
  date; hostname
  nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true
  echo "V4_ROOT=$V4_ROOT"
  echo "REPO_DIR=$REPO_DIR"
  echo "ZIP_PATH=$ZIP_PATH"

  echo "=== [1/3] UNPACK gdit_upgrade_round2.zip (optional when code came from git) ==="
  if [ -f "$ZIP_PATH" ]; then
    "$PY" - "$ZIP_PATH" "$REPO_DIR" <<'PYEOF'
import sys, zipfile
from pathlib import Path
z = Path(sys.argv[1]); dst = Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(z) as zf:
    names = zf.namelist()
    print(f'entries={len(names)}')
    for n in names:
        print('  -', n)
    zf.extractall(dst)
print('unpack OK ->', dst)
PYEOF
    chmod +x "$REPO_DIR/scripts/gdit.sh"
  else
    echo "[INFO] zip not found at $ZIP_PATH -> assume round2 code is already in the repo (git pull), skip unpack."
  fi
  if [ ! -f "$REPO_DIR/src/uni3d/gaussian/bench.py" ]; then
    echo "ERROR: round2 modules missing in $REPO_DIR (no src/uni3d/gaussian/bench.py)."
    echo "Hint: git pull origin gaussiandit-integration (manual 0.1b) or upload gdit_upgrade_round2.zip first."
    exit 2
  fi

  echo "=== [2/3] UNIT TESTS: all test_gaussian*.py ==="
  (
    cd "$REPO_DIR"
    export PYTHONPATH="$REPO_DIR/src:$GDIT_DIR/src:$GDIT_DIR${PYTHONPATH:+:$PYTHONPATH}"
    "$PY" -m unittest discover -s tests -p "test_gaussian*.py" -v
  )

  echo "=== [3/3] NEW CLI SURFACE ==="
  (cd "$REPO_DIR" && bash scripts/gdit.sh --help) || true
  echo "=== ROUND2 DEPLOY OK ==="
} 2>&1 | tee "$LOG_FILE"

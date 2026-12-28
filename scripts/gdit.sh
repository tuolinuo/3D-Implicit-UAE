#!/usr/bin/env bash
# 用法: ./scripts/gdit.sh {prepare|latents|pack|train|eval} ...   (用法与 mv.sh 类似)
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f $HOME/gd_env.sh ]]; then source "$HOME/gd_env.sh"; fi
set -euo pipefail
export GAUSSIANDIT=${GAUSSIANDIT:-$HOME/GaussianDiT}
export PYTHONPATH="$repo/src:$GAUSSIANDIT/src:$GAUSSIANDIT:$GAUSSIANDIT/Chorus${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
exec "${GDIT_PYTHON:-python}" -u -m uni3d.gaussian "$@"

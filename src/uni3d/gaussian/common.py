import os
import subprocess
import sys
from pathlib import Path

GDIT = Path(os.environ.get("GAUSSIANDIT", Path.home() / "GaussianDiT"))
WEIGHTS = Path(os.environ.get("GDIT_WEIGHTS", Path.home() / "gd/weights"))
V4 = Path(__import__("os").environ.get("V4_ROOT", "data/nvs_dataset_v4"))
SPLITS = ("train", "val", "test")


def script(name, *args):
    """运行官方仓库里的脚本,失败即停止。"""
    subprocess.run([sys.executable, str(GDIT / "scripts" / name), *map(str, args)], check=True, cwd=GDIT)


def shrink_chunks():
    """按 CHUNK_SCALE 缩小 VAE 每块处理的格子数(显卡被别人占用时省显存)。"""
    import gaussiandit.vae.codec as codec
    codec.CHUNK_CELLS = int(codec.CHUNK_CELLS * float(os.getenv("CHUNK_SCALE", "0.25")))

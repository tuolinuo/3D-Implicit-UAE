import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def _resolve_gdit_root():
    env = os.environ.get("GAUSSIANDIT")
    if env:
        return Path(env)
    default = Path.home() / "GaussianDiT"
    if default.is_dir():
        return default
    spec = importlib.util.find_spec("gaussiandit")
    if spec and spec.origin:
        origin = Path(spec.origin).resolve()
        for parent in origin.parents:
            if (parent / "scripts").is_dir() and (parent / "assets").is_dir():
                return parent
    return default


GDIT = _resolve_gdit_root()
WEIGHTS = Path(os.environ.get("GDIT_WEIGHTS", Path.home() / "gd/weights"))
V4 = Path(os.environ.get("V4_ROOT", "data/nvs_dataset_v4"))
SPLITS = ("train", "val", "test")

DOMAIN_MIN_GAUSSIANS = {
    "rubble": 50000,
    "whu_omvs": 5000,
    "sciart": 5000,
    "matrixcity": 5000,
}


def resolve_min_gaussians(dataset, override=None):
    """Return minimum Gaussian count threshold for a domain or dataset selector.

    If ``override`` is not None, return ``int(override)``.
    For a single known domain, return its entry in ``DOMAIN_MIN_GAUSSIANS``.
    For ``"all"`` or a comma-separated list of domains, return the minimum
    threshold across the matched domains so sparse domains are not dropped.
    """
    if override is not None:
        return int(override)
    if not dataset:
        return DOMAIN_MIN_GAUSSIANS["rubble"]
    token = str(dataset).strip().lower()
    if token == "all":
        return min(DOMAIN_MIN_GAUSSIANS.values())
    parts = [p.strip() for p in token.split(",") if p.strip()]
    if not parts:
        return DOMAIN_MIN_GAUSSIANS["rubble"]
    return min(DOMAIN_MIN_GAUSSIANS.get(p, DOMAIN_MIN_GAUSSIANS["rubble"]) for p in parts)


def script(name, *args):
    """运行官方仓库里的脚本,失败即停止。"""
    subprocess.run([sys.executable, str(GDIT / "scripts" / name), *map(str, args)], check=True, cwd=GDIT)


def shrink_chunks():
    """按 CHUNK_SCALE 缩小 VAE 每块处理的格子数(显卡被别人占用时省显存)。"""
    import gaussiandit.vae.codec as codec
    codec.CHUNK_CELLS = int(codec.CHUNK_CELLS * float(os.getenv("CHUNK_SCALE", "0.25")))

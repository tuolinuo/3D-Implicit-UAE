"""用发布的 VAE 编码所有场景,再用发布 DiT 自带的归一化打包。需要显卡,可中断后重跑。"""
import runpy
import sys
from pathlib import Path

from gaussiandit.dit.sampling import load_dit

from .common import GDIT, SPLITS, WEIGHTS, script, shrink_chunks


def latents(a):
    data = Path(a.out).resolve()
    lat = data / "latents"
    shrink_chunks()
    argv = sys.argv
    sys.argv = ["export_latents.py", "--vae", str(WEIGHTS / "GaussianVAE"),
                "--manifest", ",".join(str(data / f"manifests/{s}.jsonl") for s in SPLITS),
                "--splits", ",".join(SPLITS), "--out", str(lat)]
    runpy.run_path(str(GDIT / "scripts/export_latents.py"), run_name="__main__")
    sys.argv = argv
    pack(a)


def pack(a):
    data = Path(a.out).resolve()
    lat = data / "latents"
    errors = list(lat.glob("*/*.error"))
    if errors:
        raise SystemExit(f"LATENTS FAILED: {len(errors)} 个场景出错,例如 {errors[0]}: {errors[0].read_text().strip()}")
    for s in SPLITS:
        want = len((data / f"manifests/{s}.jsonl").read_text().splitlines())
        have = len(list((lat / s).glob("*.npz")))
        if have < want:
            raise SystemExit(f"LATENTS FAILED: {s} 只编码了 {have}/{want}")
    # 归一化必须沿用发布权重的,否则预训练 DiT 的输入分布会错位
    load_dit(str(WEIGHTS / "GaussianDiT-B"), "cpu")[2].save(lat / "latent_map.npz")
    script("prepare_dit_data.py", "--latents", lat, "--splits", ",".join(SPLITS))
    print("LATENTS OK", lat / "packed")

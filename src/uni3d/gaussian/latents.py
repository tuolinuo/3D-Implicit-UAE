"""用发布的 VAE 编码所有场景,再按微调或从头训练策略归一化打包。需要显卡,可中断后重跑。"""
import os
import runpy
import sys
from pathlib import Path

from .common import GDIT, SPLITS, WEIGHTS, script, shrink_chunks


def shard_manifest_rows(rows, rank=0, world_size=1):
    """Mirror export_latents.py deterministic strided sharding over ranks."""
    rank = int(rank)
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must satisfy 0 <= rank < world_size ({world_size}), got {rank}")
    return sorted(rows, key=lambda r: r["source_id"])[rank::world_size]


def check_latents_complete(data_dir, splits=SPLITS):
    """Check encoded latent files against manifests. Returns ``(ok, summary, errors)``."""
    data = Path(data_dir)
    lat = data / "latents"
    errors = sorted(lat.glob("*/*.error"))
    summary = {}
    ok = not errors
    for s in splits:
        manifest_path = data / f"manifests/{s}.jsonl"
        lines = [l for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        want = len(lines)
        have = len(list((lat / s).glob("*.npz"))) if (lat / s).is_dir() else 0
        summary[s] = (have, want)
        if have < want:
            ok = False
    return ok, summary, errors


def _validate_rank_world(rank, world_size):
    rank = int(rank)
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must satisfy 0 <= rank < world_size ({world_size}), got {rank}")
    return rank, world_size


def latents(a):
    data = Path(a.out).resolve()
    lat = data / "latents"
    rank, world_size = _validate_rank_world(getattr(a, "rank", 0), getattr(a, "world_size", 1))
    shrink_chunks()

    argv = sys.argv
    old_rank = os.environ.get("RANK")
    old_world = os.environ.get("WORLD_SIZE")
    try:
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        sys.argv = [
            "export_latents.py",
            "--vae", str(WEIGHTS / "GaussianVAE"),
            "--manifest", ",".join(str(data / f"manifests/{s}.jsonl") for s in SPLITS),
            "--splits", ",".join(SPLITS),
            "--out", str(lat),
        ]
        runpy.run_path(str(GDIT / "scripts/export_latents.py"), run_name="__main__")
    finally:
        sys.argv = argv
        if old_rank is None:
            os.environ.pop("RANK", None)
        else:
            os.environ["RANK"] = old_rank
        if old_world is None:
            os.environ.pop("WORLD_SIZE", None)
        else:
            os.environ["WORLD_SIZE"] = old_world

    if world_size > 1:
        if rank != 0:
            print(f"SHARD OK rank={rank}/{world_size} (run pack on rank 0 once all shards finish)", flush=True)
            return
        ok, summary, errors = check_latents_complete(data, SPLITS)
        if errors:
            raise SystemExit(
                f"LATENTS FAILED: {len(errors)} 个场景出错,例如 {errors[0]}: "
                f"{errors[0].read_text(encoding='utf-8').strip()}"
            )
        if not ok:
            print(
                f"SHARD OK rank=0/{world_size}; waiting for remaining shards {summary}. "
                f"Run `pack --out {data}` once all ranks finish.",
                flush=True,
            )
            return
    pack(a)


def prepare_latent_map(lat, scratch_stats=False, recompute_stats=False, save_released_fn=None):
    """Apply latent_map.npz policy before running prepare_dit_data.py.

    - ``scratch_stats=False, recompute_stats=False``: save released GaussianDiT-B
      ``latent_map.npz`` so finetuned DiT inputs stay aligned with pretrained weights.
    - ``scratch_stats=True``: do NOT overwrite with released stats; remove stale
      ``latent_map.npz`` when ``recompute_stats=True`` so prepare_dit_data.py fits
      fresh statistics from the train split.
    - ``scratch_stats=False, recompute_stats=True``: remove stale ``latent_map.npz``
      so prepare_dit_data.py recomputes from train latents.
    """
    lat = Path(lat)
    lat.mkdir(parents=True, exist_ok=True)
    mp_file = lat / "latent_map.npz"
    if scratch_stats or recompute_stats:
        if recompute_stats and mp_file.exists():
            mp_file.unlink()
        mode = "scratch_stats" if scratch_stats else "recompute_stats"
        action = "will fit from train latents" if not mp_file.exists() else "keeping existing"
        print(f"[latents] {mode}=True recompute_stats={recompute_stats}: {action} {mp_file}", flush=True)
        return "fit" if not mp_file.exists() else "keep"

    if save_released_fn is None:
        from gaussiandit.dit.sampling import load_dit
        load_dit(str(WEIGHTS / "GaussianDiT-B"), "cpu")[2].save(mp_file)
    else:
        save_released_fn(mp_file)
    print(f"[latents] saved released GaussianDiT-B latent_map.npz -> {mp_file}", flush=True)
    return "released"


def pack(a):
    data = Path(a.out).resolve()
    lat = data / "latents"
    ok, summary, errors = check_latents_complete(data, SPLITS)
    if errors:
        raise SystemExit(
            f"LATENTS FAILED: {len(errors)} 个场景出错,例如 {errors[0]}: "
            f"{errors[0].read_text(encoding='utf-8').strip()}"
        )
    if not ok:
        for s, (have, want) in summary.items():
            if have < want:
                raise SystemExit(f"LATENTS FAILED: {s} 只编码了 {have}/{want}")

    scratch_stats = bool(getattr(a, "scratch_stats", False))
    recompute_stats = bool(getattr(a, "recompute_stats", False))
    prepare_latent_map(lat, scratch_stats=scratch_stats, recompute_stats=recompute_stats)

    script("prepare_dit_data.py", "--latents", lat, "--splits", ",".join(SPLITS))
    mp_file = lat / "latent_map.npz"
    if not mp_file.is_file():
        raise SystemExit(f"LATENTS FAILED: {mp_file} was not created by prepare_dit_data.py")
    print("LATENTS OK", lat / "packed")

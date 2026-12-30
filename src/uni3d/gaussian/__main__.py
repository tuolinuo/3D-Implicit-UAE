"""GaussianDiT unified CLI: prepare | official | latents | pack | train | train-vae | eval | eval-vae | infer | bench | sparse-audit | orbit."""
from __future__ import annotations

import argparse

from .common import V4

DOMAINS = ("indoor", "rubble", "whu_omvs", "sciart", "matrixcity")
CAMERAS = ("auto", "v4", "official", "synthetic")
INFER_MODES = ("unconditional", "complete", "edit", "recon")


def build_parser() -> argparse.ArgumentParser:
    """Build and return the ArgumentParser for all 8 uni3d.gaussian subcommands."""
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    # prepare
    s = sub.add_parser("prepare", help="Convert V4 3DGS tiles into GaussianDiT store and manifests")
    s.add_argument("--out", required=True, help="Output data work directory")
    s.add_argument("--root", default=V4, help="V4 dataset root directory")
    s.add_argument("--dataset", default="rubble", help="Domain name, comma-separated list, or 'all'")
    s.add_argument("--limit", type=int, help="Process only a small subset of tiles")
    s.add_argument("--min-gaussians", type=int, default=None, help="Override per-domain minimum Gaussian count")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--strict-manifest", action="store_true", help="Exclude tiles absent from V4 mv8/mv16 manifests")
    s.add_argument("--val-as-test", action="store_true", help="No V4 test manifest (matrixcity): promote manifest val tile(s) to proxy test; implies --strict-manifest")
    s.add_argument(
        "--dedup-policy",
        choices=("disambiguate", "first"),
        default="disambiguate",
        help="How to handle distinct index rows sharing the same gs_key",
    )

    # official
    s = sub.add_parser("official", help="Merge official scene stores against GaussianDiT splits")
    s.add_argument("--out", required=True, help="Output data work directory")
    s.add_argument("--stores", nargs="+", required=True, help="One or more official store directories")
    s.add_argument("--splits-dir", default=None, help="Override splits directory (default: full_A)")
    s.add_argument("--fallback-split", action="store_true", help="Allow 80/10/10 fallback split for smoke testing")
    s.add_argument("--workers", type=int, default=4)

    # latents
    s = sub.add_parser("latents", help="Export VAE latents and pack splits")
    s.add_argument("--out", required=True, help="Data work directory")
    s.add_argument("--scratch-stats", action="store_true", help="Fit latent_map.npz from train latents instead of released stats")
    s.add_argument("--recompute-stats", action="store_true", help="Delete stale latent_map.npz before computing stats")
    s.add_argument("--rank", type=int, default=0, help="Shard rank for multi-GPU export")
    s.add_argument("--world-size", type=int, default=1, help="Total shards for multi-GPU export")

    # pack
    s = sub.add_parser("pack", help="Pack exported latents into memory-mapped splits")
    s.add_argument("--out", required=True, help="Data work directory")
    s.add_argument("--scratch-stats", action="store_true", help="Fit latent_map.npz from train latents instead of released stats")
    s.add_argument("--recompute-stats", action="store_true", help="Delete stale latent_map.npz before computing stats")

    # train
    s = sub.add_parser("train", help="Finetune GaussianDiT from released weights or train from scratch")
    s.add_argument("--out", required=True, help="Data work directory")
    s.add_argument("--run", required=True, help="Experiment output directory")
    s.add_argument("--init", default=None, help="Initial weights directory (default: released GaussianDiT-B)")
    s.add_argument("--scratch", action="store_true", help="Train from random initialization using official arch config")
    s.add_argument("--arch", choices=("b", "l"), default="b", help="GaussianDiT architecture for --scratch")
    s.add_argument("--steps", type=int, required=True, help="Total optimizer updates")
    s.add_argument("--lr", type=float, default=None, help="Learning rate (default: 1e-4 scratch, 2e-5 finetune)")
    s.add_argument("--batch-tokens", type=int, default=8192)
    s.add_argument("--workers", type=int, default=2)

    # train-vae
    s = sub.add_parser("train-vae", help="Finetune GaussianVAE (decoder-only by default)")
    s.add_argument("--out", required=True, help="Data work directory")
    s.add_argument("--run", required=True, help="Experiment output directory")
    s.add_argument("--init", default=None, help="Initial VAE weights directory or checkpoint (default: GaussianVAE)")
    s.add_argument("--steps", type=int, required=True, help="Total optimizer updates")
    s.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    s.add_argument("--decoder-only", action="store_true", default=True, help="Freeze encoder so DiT latents stay aligned (default)")
    s.add_argument("--full-vae", action="store_true", help="Disable --decoder-only and also finetune the encoder")
    s.add_argument("--workers", type=int, default=2)

    # eval
    s = sub.add_parser("eval", help="Evaluate scene completion on the test split")
    s.add_argument("--out", required=True, help="Data work directory")
    s.add_argument("--run", required=True, help="Experiment output directory")
    s.add_argument("--init", default=None, help="Released DiT baseline weights directory")
    s.add_argument("--vae", default=None, help="Custom or finetuned VAE directory or checkpoint")
    s.add_argument("--no-released", action="store_true", help="Skip released baseline evaluation (e.g. for --scratch runs)")
    s.add_argument("--camera", choices=CAMERAS, default="auto", help="Camera source for rendering")
    s.add_argument("--v4-root", default=V4, help="V4 dataset root directory for real camera lookup")
    s.add_argument("--domain", choices=DOMAINS, default=None, help="Optional domain preset for synthetic fallback camera")
    s.add_argument("--scenes", type=int, default=12)
    s.add_argument("--render", type=int, default=4, help="Number of scenes to render side-by-side (0 disables)")
    s.add_argument("--sample-steps", type=int, default=50)
    s.add_argument("--released-only", action="store_true", help="Zero-shot released-weights baseline: do not read run/latest.json or a finetuned checkpoint")

    # infer
    s = sub.add_parser("infer", help="Standalone inference: unconditional, complete, edit, or recon")
    s.add_argument("--mode", choices=INFER_MODES, required=True, help="Inference mode")
    s.add_argument("--out", default=None, help="Prepared data work directory (store/packed/splits)")
    s.add_argument("--save", default=None, help="Output directory for PLYs, renders, and summary.json")
    s.add_argument("--ckpt", default=None, help="DiT checkpoint (.pt) or model directory")
    s.add_argument("--vae", default=None, help="VAE checkpoint (.pt) or model directory")
    s.add_argument("--ply", default=None, help="Input 3DGS PLY file (for recon/edit)")
    s.add_argument("--split", default="test", help="Packed split name")
    s.add_argument("--scene", default="0", help="Scene index or source_id within split")
    s.add_argument("--domain", choices=DOMAINS, default=None, help="Domain preset for rendering/camera framing")
    s.add_argument("--camera", choices=CAMERAS, default="auto", help="Camera source for rendering")
    s.add_argument("--v4-root", default=V4, help="V4 dataset root directory for real camera lookup")
    s.add_argument(
        "--box",
        nargs=6,
        type=float,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        default=None,
        help="3D box bounds in metres (for complete/edit)",
    )
    s.add_argument("--strength", type=float, default=0.8, help="Partial noise strength in (0, 1] for edit mode")
    s.add_argument("--seeds", nargs="+", type=int, default=[0], help="Random seeds to generate")
    s.add_argument("--sample-steps", type=int, default=50, help="Flow-matching sampling steps")
    s.add_argument("--max-tokens", type=int, default=4096, help="Maximum tokens per scene")
    s.add_argument("--dist", type=float, default=None, help="Override synthetic camera distance (metres)")
    s.add_argument("--cut", type=float, default=None, help="Override Gaussian max scale clip / cut threshold")

    # bench
    s = sub.add_parser("bench", help="Aggregate several eval metrics.json files into a baseline comparison report")
    s.add_argument("--inputs", nargs="+", required=True, help="LABEL=PATH entries (metrics.json / eval dir / run dir); LABEL optional")
    s.add_argument("--out", required=True, help="Output path prefix: writes <prefix>.md/.csv/.json")
    s.add_argument("--title", default="GaussianDiT V4 定量基线对比")

    # sparse-audit
    s = sub.add_parser("sparse-audit", help="Audit sparse V4 tiles skipped by the Gaussian threshold and optional GT contact sheet")
    s.add_argument("--root", default=V4, help="V4 dataset root directory")
    s.add_argument("--dataset", default="rubble", help="Dataset/domain to audit")
    s.add_argument("--out", required=True, help="Output directory")
    s.add_argument("--thresholds", default="0,1000,5000,10000,20000,30000,50000", help="Comma-separated Gaussian-count thresholds for the sweep")
    s.add_argument("--sheet", action="store_true", help="Build a GT contact sheet for the top sparse tiles")
    s.add_argument("--sheet-limit", type=int, default=24, help="Max tiles in the GT contact sheet")
    s.add_argument("--views", type=int, default=1, help="GT views per tile in the contact sheet")
    s.add_argument("--top", type=int, default=20, help="Number of top sparse tiles to list")

    # orbit
    s = sub.add_parser("orbit", help="Render 3D multi-angle orbit contact sheets from prepared store and/or PLY outputs")
    s.add_argument("--save", required=True, help="Output directory")
    s.add_argument("--out", default=None, help="Prepared data directory for the source 3DGS scene")
    s.add_argument("--scene", default=None, help="Source id or index in out/store")
    s.add_argument("--ply", nargs="+", default=[], help="LABEL=PATH or PATH Gaussian PLY objects to include")
    s.add_argument("--views", type=int, default=8, help="Number of azimuth views per elevation")
    s.add_argument("--elevations", nargs="+", type=float, default=[20.0], help="Elevation angles in degrees")
    s.add_argument("--width", type=int, default=480)
    s.add_argument("--height", type=int, default=360)
    s.add_argument("--fov", type=float, default=55.0)
    s.add_argument("--dist", type=float, default=None)
    s.add_argument("--max-scale", type=float, default=None)
    s.add_argument("--gif", action="store_true", help="Also write an animated orbit GIF per object")

    # eval-vae
    s = sub.add_parser("eval-vae", help="Quantitative VAE reconstruction eval (PSNR / yellow_bias) before/after decoder finetuning")
    s.add_argument("--out", required=True, help="Prepared data work directory")
    s.add_argument("--run", required=True, help="Evaluation output directory (writes <run>/vae_eval/)")
    s.add_argument("--vae", default=None, help="VAE directory/checkpoint to evaluate (default: released GaussianVAE)")
    s.add_argument("--split", default="test")
    s.add_argument("--scenes", type=int, default=12)
    s.add_argument("--render", type=int, default=4, help="Number of scenes to render panels for (0 disables)")
    s.add_argument("--camera", choices=CAMERAS, default="auto")
    s.add_argument("--v4-root", default=V4)
    s.add_argument("--domain", choices=DOMAINS, default=None)
    s.add_argument("--max-scale", type=float, default=None)

    return p


def main(argv=None) -> None:
    p = build_parser()
    a = p.parse_args(argv)
    if a.cmd == "prepare":
        from .data import prepare as fn
    elif a.cmd == "official":
        from .data import official as fn
    elif a.cmd == "latents":
        from .latents import latents as fn
    elif a.cmd == "pack":
        from .latents import pack as fn
    elif a.cmd == "train":
        from .finetune import finetune as fn
    elif a.cmd == "train-vae":
        from .finetune import finetune_vae as fn
    elif a.cmd == "eval":
        from .evaluate import evaluate as fn
    elif a.cmd == "eval-vae":
        from .vae_eval import evaluate_vae as fn
    elif a.cmd == "infer":
        from .infer import infer as fn
    elif a.cmd == "bench":
        from .bench import bench as fn
    elif a.cmd == "sparse-audit":
        from .sparse import sparse_audit as fn
    elif a.cmd == "orbit":
        from .orbit import orbit as fn
    else:
        raise ValueError(f"Unknown subcommand: {a.cmd}")
    fn(a)


if __name__ == "__main__":
    main()

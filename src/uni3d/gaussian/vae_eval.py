"""Quantitative VAE reconstruction evaluation for ``eval-vae``.

Measures the yellow-tint / reconstruction quality of a GaussianVAE (released vs finetuned)
under one fixed protocol:

  * read ``<out>/manifests/<split>.jsonl`` and take up to ``--scenes`` rows,
  * reconstruct each scene with ``gaussiandit.vae.codec.reconstruct_source``,
  * pick one camera (V4 captured -> official view cache -> synthetic overview),
  * render the source 3DGS and the VAE reconstruction from that same camera,
  * report ``vae_vs_source_{psnr,l1}``, ``vae_yellow_bias``, ``vae_rgb_shift`` and, when the
    camera carries a GT RGB image, the matching ``*_vs_gt_*`` metrics.

Outputs (all under ``<run>/vae_eval/``):
  * ``metrics.json``: ``{"summary": {...}, "per_scene": [...]}``
  * ``<sid>.jpg``: panel strip ``GT RGB | source 3DGS | VAE recon`` (2 columns without GT)
    for the first ``--render`` scenes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import cameras as cameras_mod
from . import evaluate as evaluate_mod
from .cameras import DOMAIN_RENDER_PRESETS
from .common import V4, WEIGHTS, shrink_chunks
from .infer import resolve_checkpoint_path

CAMERA_MODES = ("auto", "v4", "official", "synthetic")
DEFAULT_DOMAIN = "rubble"
DEFAULT_PRESET = (20.0, 1000.0)
MAX_SCORING_POINTS = 2048

__all__ = ["evaluate_vae", "select_eval_camera", "summarize_records", "validate_eval_vae_args"]


def _domain_key(domain) -> str:
    key = str(domain or DEFAULT_DOMAIN).strip().lower()
    return key or DEFAULT_DOMAIN


def _preset(domain) -> tuple[float, float]:
    """``(synthetic_camera_distance_m, max_gaussian_scale_cut_m)`` for a domain."""
    return DOMAIN_RENDER_PRESETS.get(_domain_key(domain), DEFAULT_PRESET)


def _subsample_points(means, max_points: int = MAX_SCORING_POINTS) -> np.ndarray:
    """Return an ``[N, 3]`` float64 view of Gaussian means for camera scoring (evenly subsampled)."""
    arr = means.detach().cpu().numpy() if hasattr(means, "detach") else np.asarray(means)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1, 3)
    if len(arr) > max_points:
        step = max(1, len(arr) // max_points)
        arr = arr[::step][:max_points]
    return arr


def _resolve_max_scale(a, scene_domain) -> float:
    """Explicit ``--max-scale`` if given, else the domain preset Gaussian scale cut."""
    explicit = getattr(a, "max_scale", None)
    if explicit is not None:
        return float(explicit)
    return float(_preset(getattr(a, "domain", None) or scene_domain)[1])


def validate_eval_vae_args(a) -> None:
    """Raise ``ValueError`` for invalid ``eval-vae`` arguments (cheap, before loading any model)."""
    if not getattr(a, "out", None):
        raise ValueError("eval-vae requires --out (prepared data directory)")
    if not getattr(a, "run", None):
        raise ValueError("eval-vae requires --run (evaluation output directory)")
    split = str(getattr(a, "split", "test") or "test")
    if not split.strip():
        raise ValueError("--split must not be empty")
    scenes = int(getattr(a, "scenes", 12))
    if scenes <= 0:
        raise ValueError(f"--scenes must be positive, got {scenes}")
    render = int(getattr(a, "render", 4))
    if render < 0:
        raise ValueError(f"--render must be >= 0, got {render}")
    camera = getattr(a, "camera", "auto") or "auto"
    if camera not in CAMERA_MODES:
        raise ValueError(f"--camera must be one of {CAMERA_MODES}, got {camera!r}")
    max_scale = getattr(a, "max_scale", None)
    if max_scale is not None and (not np.isfinite(float(max_scale)) or float(max_scale) <= 0):
        raise ValueError(f"--max-scale must be a positive finite number, got {max_scale}")


def select_eval_camera(a, sid: str, data_dir, src_means, scene_domain=None) -> tuple[dict, str]:
    """Pick the single evaluation camera for ``sid`` and return ``(camera, camera_source)``.

    Mirrors ``evaluate._resolve_eval_camera`` fallback order without requiring a gap mask:
    V4 captured cameras (scored by occupied-Gaussian visibility) -> official view cache ->
    synthetic domain-preset overview.  ``camera`` in ``{auto,v4}`` tries V4 first; the
    explicit ``v4``/``official`` modes still fall back (with a warning) like ``eval``.
    """
    mode = getattr(a, "camera", "auto") or "auto"
    if mode not in CAMERA_MODES:
        raise ValueError(f"--camera must be one of {CAMERA_MODES}, got {mode!r}")
    v4_root = Path(getattr(a, "v4_root", None) or V4)
    occ_xyz = _subsample_points(src_means)
    gap_xyz = np.zeros((0, 3), dtype=np.float64)

    if mode in ("auto", "v4"):
        try:
            cams = cameras_mod.load_v4_cameras(
                v4_root, sid, store_dir=Path(data_dir) / "store" / sid, max_views=32
            )
        except Exception as exc:  # malformed optional V4 metadata must not kill auto eval
            cams = []
            print(f"[WARN] V4 cameras failed for {sid}: {exc}", flush=True)
        if cams:
            best_cam, _, _ = evaluate_mod._score_eval_cameras(cams, gap_xyz, occ_xyz)
            return best_cam, "v4"
        if mode == "v4":
            print(f"[WARN] V4 camera unavailable for {sid} under {v4_root}; falling back.", flush=True)

    if mode in ("auto", "official"):
        try:
            cams = cameras_mod.load_official_cameras(sid, max_views=16)
        except Exception as exc:
            cams = []
            print(f"[WARN] official cameras failed for {sid}: {exc}", flush=True)
        if cams:
            best_cam, _, _ = evaluate_mod._score_eval_cameras(cams, gap_xyz, occ_xyz)
            return best_cam, "official"
        if mode == "official":
            print(f"[WARN] official view_cache unavailable for {sid}; falling back to synthetic.", flush=True)

    dom_key = _domain_key(getattr(a, "domain", None) or scene_domain)
    preset_dist, _ = _preset(dom_key)
    cam = cameras_mod.build_synthetic_camera(
        src_means,
        dist=float(preset_dist),
        domain=dom_key,
        width=640,
        height=480,
        fov_deg=55.0,
        elevation_deg=40.0,
        azimuth_deg=45.0,
    )
    return cam, "synthetic"


def _load_gt_image(cam: dict):
    """Open ``cam["image_path"]`` as RGB resized to the camera size, or return ``None``."""
    from PIL import Image

    img_path = cam.get("image_path")
    if not img_path:
        return None
    path = Path(img_path)
    if not path.is_file():
        return None
    try:
        image = Image.open(path).convert("RGB")
    except Exception as exc:
        print(f"[WARN] failed to read GT image {path}: {exc}", flush=True)
        return None
    size = (int(cam.get("width", image.width)), int(cam.get("height", image.height)))
    if image.size != size:
        image = image.resize(size, Image.Resampling.BILINEAR)
    return image


def summarize_records(records: list[dict], extra: dict | None = None) -> dict:
    """Mean every numeric scalar field across records; average RGB-shift lists element-wise.

    Strings (``scene``, ``camera_source``, ``image``), booleans (``has_gt``), and other
    non-numeric values are ignored.  A key missing from a record is skipped for that record.
    List values such as ``vae_rgb_shift`` are never folded into a scalar mean; they become a
    per-channel mean list ``[dR, dG, dB]``.
    """
    summary: dict = dict(extra or {})
    keys = sorted({k for rec in records for k in rec})
    for key in keys:
        vals = [rec[key] for rec in records if rec.get(key) is not None]
        if not vals:
            continue
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            summary[key] = float(np.mean(np.asarray(vals, dtype=np.float64)))
            continue
        if all(
            isinstance(v, (list, tuple))
            and len(v) > 0
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            for v in vals
        ):
            arr = np.asarray(vals, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == len(vals[0]):
                summary[key] = [float(x) for x in arr.mean(axis=0)]
    return summary


def evaluate_vae(a) -> dict:
    """Run the ``eval-vae`` comparison and write ``<run>/vae_eval/{metrics.json,<sid>.jpg}``.

    Returns the payload ``{"summary": {...}, "per_scene": [...]}``.  All models / rendering are
    imported lazily so this module (and its summary/camera helpers) import on CPU-only setups.
    """
    validate_eval_vae_args(a)
    from gaussiandit.data.units import read_manifest
    from gaussiandit.vae.codec import load_vae, reconstruct_source

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(a.out).resolve()
    run = Path(a.run).resolve()
    out_dir = run / "vae_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    split = str(getattr(a, "split", "test") or "test")
    n_scenes = int(getattr(a, "scenes", 12))
    render_limit = int(getattr(a, "render", 4))
    camera_mode = getattr(a, "camera", "auto") or "auto"
    manifest_path = data / "manifests" / f"{split}.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"eval-vae manifest not found: {manifest_path}")
    rows = read_manifest(str(manifest_path))
    if not rows:
        raise SystemExit(f"EVAL-VAE FAILED: manifest is empty: {manifest_path}")
    rows = rows[:n_scenes]

    shrink_chunks()
    vae_path = resolve_checkpoint_path(
        getattr(a, "vae", None) or (WEIGHTS / "GaussianVAE"), prefer_subdir="vae"
    )
    vae, vae_cfg, vae_info = load_vae(str(vae_path), dev)

    records: list[dict] = []
    for row in rows:
        sid = str(row["source_id"])
        scene_domain = row.get("domain")
        dom_key = _domain_key(getattr(a, "domain", None) or scene_domain)
        max_scale = _resolve_max_scale(a, scene_domain)

        src_g = evaluate_mod.source_gaussians(data, sid, dev)
        raw_rec = reconstruct_source(vae, vae_cfg, row, dev)
        rec_g = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in raw_rec.items()}

        cam, cam_source = select_eval_camera(a, sid, data, src_g["means"], scene_domain)
        src_im = evaluate_mod.render_scene(src_g, cam, dev, max_scale=max_scale, bg=1.0)
        rec_im = evaluate_mod.render_scene(rec_g, cam, dev, max_scale=max_scale, bg=1.0)
        vs_source = cameras_mod.compute_image_metrics(rec_im, src_im)

        rec: dict = dict(
            scene=sid,
            domain=dom_key,
            camera_source=cam_source,
            max_scale=float(max_scale),
            source_gaussians=int(len(src_g["means"])),
            recon_gaussians=int(len(rec_g["means"])),
            vae_vs_source_psnr=float(vs_source["psnr_db"]),
            vae_vs_source_l1=float(vs_source["l1"]),
            vae_yellow_bias=float(vs_source["yellow_bias"]),
            vae_rgb_shift=[float(x) for x in vs_source["rgb_mean_shift"]],
        )

        gt_im = _load_gt_image(cam)
        rec["has_gt"] = gt_im is not None
        panels: list[tuple[str, object]] = []
        if gt_im is not None:
            panels.append(("GT RGB", gt_im))
            src_gt = cameras_mod.compute_image_metrics(src_im, gt_im)
            vae_gt = cameras_mod.compute_image_metrics(rec_im, gt_im)
            rec["source_vs_gt_psnr"] = float(src_gt["psnr_db"])
            rec["source_vs_gt_l1"] = float(src_gt["l1"])
            rec["source_vs_gt_yellow_bias"] = float(src_gt["yellow_bias"])
            rec["source_vs_gt_rgb_shift"] = [float(x) for x in src_gt["rgb_mean_shift"]]
            rec["vae_vs_gt_psnr"] = float(vae_gt["psnr_db"])
            rec["vae_vs_gt_l1"] = float(vae_gt["l1"])
            rec["vae_vs_gt_yellow_bias"] = float(vae_gt["yellow_bias"])
            rec["vae_vs_gt_rgb_shift"] = [float(x) for x in vae_gt["rgb_mean_shift"]]
        panels.extend([("source 3DGS", src_im), ("VAE recon", rec_im)])

        if len(records) < render_limit:
            image_path = out_dir / f"{sid}.jpg"
            evaluate_mod._compose_panel_strip(panels, image_path)
            rec["image"] = str(image_path)

        records.append(rec)
        print(json.dumps(rec), flush=True)

    if not records:
        raise SystemExit("EVAL-VAE FAILED: 没有可评测的场景")

    summary = summarize_records(
        records,
        dict(
            vae=dict(vae_info) if isinstance(vae_info, dict) else vae_info,
            vae_checkpoint=str(vae_path),
            split=split,
            scenes=len(records),
            camera_mode=camera_mode,
            domain=getattr(a, "domain", None),
            render=int(render_limit),
            gt_scenes=int(sum(1 for rec in records if rec.get("has_gt"))),
        ),
    )
    payload = dict(summary=summary, per_scene=records)
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=1) + "\n")
    print("EVAL-VAE OK " + str(out_dir) + " " + json.dumps(summary, sort_keys=True), flush=True)
    return payload

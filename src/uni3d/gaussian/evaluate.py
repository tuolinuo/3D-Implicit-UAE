"""Test-split scene completion evaluation: released vs finetuned (or scratch) DiT, with real V4 cameras & RGB metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .cameras import (
    DOMAIN_RENDER_PRESETS,
    build_synthetic_camera,
    compute_image_metrics,
    load_official_cameras,
    load_v4_cameras,
    look_at,
    project_points,
    render_scene,
    _to_float_rgb,
)
from .common import V4, WEIGHTS, shrink_chunks

TITLES = ("source (known+unknown)", "VAE", "masked context", "released", "finetuned")
UNOBS_DIFF_THRESHOLD = 0.02


def render(g, target, dist, box, device, max_scale: float | None = 2.0):
    """Backward-compatible synthetic overview helper wrapping `cameras.render_scene`."""
    cam = build_synthetic_camera(
        g["means"],
        target=target,
        dist=dist,
        width=640,
        height=480,
        fov_deg=55.0,
        elevation_deg=50.0,
        azimuth_deg=45.0,
    )
    return render_scene(g, cam, device, box=box, max_scale=max_scale, bg=1.0)


def source_gaussians(data: Path, sid: str, device) -> dict:
    """Load `store/<sid>` Gaussians into the translated store frame (`means.npy + meta["translation"]`)."""
    d = Path(data) / "store" / sid
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    g = {
        k: np.load(d / "gaussians" / f"{k}.npy").astype(np.float32)
        for k in ("means", "log_scales", "quats", "colors", "opacities")
    }
    g["means"] = g["means"] + np.asarray(meta["translation"], np.float32)
    g["scales"] = np.exp(g.pop("log_scales"))
    return {k: torch.tensor(v, device=device) for k, v in g.items()}


def _coords_isin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overflow-free exact membership test for `[N, 3]` int64 lattice coords via 24-byte void view."""
    a_arr = np.ascontiguousarray(a, dtype=np.int64).reshape(-1, 3)
    b_arr = np.ascontiguousarray(b, dtype=np.int64).reshape(-1, 3)
    if len(a_arr) == 0:
        return np.zeros((0,), dtype=bool)
    if len(b_arr) == 0:
        return np.zeros((len(a_arr),), dtype=bool)
    dt = np.dtype((np.void, 3 * a_arr.dtype.itemsize))
    return np.isin(a_arr.view(dt).reshape(-1), b_arr.view(dt).reshape(-1))


def splice_window_into_tile_latents(
    store,
    scene_idx: int,
    tok_arr: np.ndarray,
    meta: dict,
    lmap,
    cam: dict | None = None,
    halo_m: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Splice decoded window tokens back into the full tile's `PackedScenes` background latents.

    Excludes every lattice cell covered by `meta["blocks"]` (including `flag < 0` cells that
    were cleared/deleted in the window) from the background tile, inserts the present cells
    from `detokenize(tok_arr, ...)`, and optionally prunes to the rendering camera frustum
    plus a `halo_m` sphere around the camera center.
    """
    from gaussiandit.dit.tokens import SUBS, detokenize, robust_box

    src_info = store.sources[scene_idx]
    a0, cnt = int(src_info["start"]), int(src_info["count"])
    all_coords = np.asarray(store.cells[a0:a0 + cnt], dtype=np.int64)
    all_feats = np.asarray(store.feats[a0:a0 + cnt])
    all_occ = np.asarray(store.occupied[a0:a0 + cnt], dtype=bool)

    r_lo, r_hi, _ = robust_box(all_coords, all_occ, 0.005, int(src_info.get("dense_margin", 1)))
    inside = np.all((all_coords >= r_lo) & (all_coords <= r_hi), axis=1)
    tile_coords = all_coords[inside]
    tile_feats = all_feats[inside]

    blocks = np.asarray(meta["blocks"], dtype=np.int64)
    phase = np.asarray(meta["phase"], dtype=np.int64)
    lo = np.asarray(meta["lo"], dtype=np.int64)
    win_cells = (2 * blocks[:, None, :] + SUBS[None] - phase[None, None] + lo[None, None]).reshape(-1, 3)

    outside = ~_coords_isin(tile_coords, win_cells)
    pred_cells, pred_feats = detokenize(np.asarray(tok_arr, dtype=np.float32), blocks, phase, lo, store.latent)
    pred_cells = np.asarray(pred_cells, dtype=np.int64).reshape(-1, 3)
    pred_feats = np.asarray(pred_feats, dtype=np.float32).reshape(-1, store.latent)

    merged_cells = np.concatenate([tile_coords[outside], pred_cells], axis=0)
    merged_feats = np.concatenate([tile_feats[outside].astype(np.float32), pred_feats], axis=0)

    if cam is not None and len(merged_cells) > 0:
        origin = np.asarray(meta["origin"], dtype=np.float64)
        cell_m = float(meta["cell"])
        xyz_c = origin + (merged_cells.astype(np.float64) + 0.5) * cell_m
        if "viewmat" in cam:
            pose = np.asarray(cam["viewmat"], dtype=np.float64)
            is_c2w = False
        else:
            pose = np.asarray(cam["c2w"], dtype=np.float64)
            is_c2w = True
        uv, z_cam = project_points(xyz_c, pose, cam["K"], is_c2w=is_c2w)
        cam_pos = (
            np.asarray(cam["c2w"], dtype=np.float64)[:3, 3]
            if "c2w" in cam
            else np.linalg.inv(np.asarray(cam["viewmat"], dtype=np.float64))[:3, 3]
        )
        dist_to_cam = np.linalg.norm(xyz_c - cam_pos[None, :], axis=1)
        w, h = float(cam["width"]), float(cam["height"])
        keep = (
            (z_cam > -halo_m)
            & (uv[:, 0] >= -0.35 * w)
            & (uv[:, 0] <= 1.35 * w)
            & (uv[:, 1] >= -0.35 * h)
            & (uv[:, 1] <= 1.35 * h)
        ) | (dist_to_cam <= halo_m)
        if int(keep.sum()) >= 64:
            merged_cells = merged_cells[keep]
            merged_feats = merged_feats[keep]

    return merged_cells, lmap.decode(merged_feats).astype(np.float16)


def _score_eval_cameras(
    cams: list[dict],
    gap_xyz: np.ndarray,
    occ_xyz: np.ndarray,
) -> tuple[dict, float, int]:
    """Select best camera by gap visibility (`gap_hit >= 0.20`), else highest occupied `tile_hit`."""
    scored: list[tuple[float, int, dict]] = []
    for cam in cams:
        w, h = float(cam["width"]), float(cam["height"])
        pose = np.asarray(cam["viewmat"], dtype=np.float64)
        K = cam["K"]
        if len(gap_xyz) > 0:
            uv_g, z_g = project_points(gap_xyz, pose, K, is_c2w=False)
            gap_hit = float(
                (
                    (z_g > 0.5)
                    & (z_g < 200.0)
                    & (uv_g[:, 0] >= 0.1 * w)
                    & (uv_g[:, 0] <= 0.9 * w)
                    & (uv_g[:, 1] >= 0.1 * h)
                    & (uv_g[:, 1] <= 0.9 * h)
                ).mean()
            )
        else:
            gap_hit = 0.0

        if len(occ_xyz) > 0:
            uv_t, z_t = project_points(occ_xyz, pose, K, is_c2w=False)
            tile_hit = int(
                (
                    (z_t > 0.5)
                    & (z_t < 150.0)
                    & (uv_t[:, 0] >= 0.15 * w)
                    & (uv_t[:, 0] <= 0.85 * w)
                    & (uv_t[:, 1] >= 0.15 * h)
                    & (uv_t[:, 1] <= 0.85 * h)
                ).sum()
            )
        else:
            tile_hit = 0
        scored.append((gap_hit, tile_hit, cam))

    good_gap = [item for item in scored if item[0] >= 0.20]
    if good_gap:
        gap_hit, tile_hit, best_cam = max(good_gap, key=lambda x: (x[0], x[1]))
    else:
        gap_hit, tile_hit, best_cam = max(scored, key=lambda x: (x[1], x[0]))
    return best_cam, gap_hit, tile_hit


def _build_camera_aligned_sample(store, scene_idx: int, cam: dict, max_tokens: int = 4096) -> tuple[dict, np.ndarray]:
    """Crop a `max_tokens` window centered on the camera's visible foreground/midground geometry."""
    from gaussiandit.dit.tokens import SampleConfig, block_grid, robust_box, sample_scene

    src_info = store.sources[scene_idx]
    a0, cnt = int(src_info["start"]), int(src_info["count"])
    all_coords = np.asarray(store.cells[a0:a0 + cnt], dtype=np.int64)
    all_occ = np.asarray(store.occupied[a0:a0 + cnt], dtype=bool)
    origin = np.asarray(src_info["origin"], dtype=np.float64)
    cell_m = float(src_info["cell"])

    r_lo, r_hi, r_floor = robust_box(all_coords, all_occ, 0.005, int(src_info.get("dense_margin", 1)))
    phase = np.zeros(3, dtype=np.int64)
    grid = block_grid(r_hi - r_lo + 1, phase)

    occ_coords = all_coords[all_occ] if all_occ.any() else all_coords
    occ_xyz = origin + (occ_coords.astype(np.float64) + 0.5) * cell_m
    w, h = float(cam["width"]), float(cam["height"])
    uv, z_cam = project_points(occ_xyz, np.asarray(cam["viewmat"], dtype=np.float64), cam["K"], is_c2w=False)
    vis = (
        (z_cam > 0.5)
        & (z_cam < 120.0)
        & (uv[:, 0] >= 0.2 * w)
        & (uv[:, 0] <= 0.8 * w)
        & (uv[:, 1] >= 0.2 * h)
        & (uv[:, 1] <= 0.8 * h)
    )
    if vis.any():
        vis_xyz = occ_xyz[vis]
        vis_z = z_cam[vis]
        z_lo, z_hi = np.quantile(vis_z, [0.20, 0.60])
        band = (vis_z >= z_lo) & (vis_z <= z_hi)
        target_xyz = np.median(vis_xyz[band] if band.any() else vis_xyz, axis=0)
    else:
        target_xyz = np.median(occ_xyz, axis=0) if len(occ_xyz) else origin

    gx, gy, gz = (int(v) for v in grid)
    if gx * gy * gz <= max_tokens:
        wshape = np.array([gx, gy, gz], dtype=np.int64)
        wlo = np.zeros(3, dtype=np.int64)
    else:
        wz = min(gz, max_tokens)
        area = max(1, max_tokens // wz)
        wx = int(np.clip(round(np.sqrt(area * gx / gy)), 1, gx))
        wy = int(np.clip(area // wx, 1, gy))
        wx = int(np.clip(area // wy, 1, gx))
        wshape = np.array([wx, wy, wz], dtype=np.int64)
        target_cell = (target_xyz - origin) / cell_m - 0.5
        target_blk = (target_cell - r_lo) * 0.5
        wlo = np.round(target_blk - wshape * 0.5).astype(np.int64)
        wlo = np.clip(wlo, 0, np.maximum(0, grid - wshape))

    vis_s = sample_scene(
        store,
        scene_idx,
        None,
        SampleConfig(max_tokens=max_tokens, random_phase=False),
        phase=phase,
        window=(wlo, wshape),
    )

    target_cell = (target_xyz - origin) / cell_m - 0.5
    target_pos_xy = (target_cell[:2] - r_lo[:2]) * cell_m
    target_pos_z = (target_cell[2] - r_floor) * cell_m
    target_pos = np.array([target_pos_xy[0], target_pos_xy[1], target_pos_z], dtype=np.float32)
    return vis_s, target_pos


def _resolve_eval_camera(
    a,
    sid: str,
    data_dir: Path,
    src_means,
    gap_xyz: np.ndarray,
    scene_domain: str | None,
    occ_xyz: np.ndarray | None = None,
) -> tuple[dict, str, float | None, float]:
    """Resolve camera according to `--camera {auto,v4,official,synthetic}` with clean fallback."""
    mode = getattr(a, "camera", "auto") or "auto"
    v4_root = Path(getattr(a, "v4_root", None) or V4)
    dom_key = (getattr(a, "domain", None) or scene_domain or "rubble").lower()
    preset_dist, preset_cut = DOMAIN_RENDER_PRESETS.get(dom_key, (20.0, 1000.0))
    occ_arr = np.zeros((0, 3), dtype=np.float64) if occ_xyz is None else occ_xyz

    if mode in ("auto", "v4"):
        cams = load_v4_cameras(v4_root, sid, store_dir=data_dir / "store" / sid, max_views=32)
        if cams:
            best_cam, gap_hit, _ = _score_eval_cameras(cams, gap_xyz, occ_arr)
            return best_cam, "v4", preset_cut, gap_hit
        if mode == "v4":
            print(f"[WARN] V4 camera unavailable for {sid} under {v4_root}; falling back.", flush=True)

    if mode in ("auto", "official"):
        cams = load_official_cameras(sid, max_views=16)
        if cams:
            best_cam, gap_hit, _ = _score_eval_cameras(cams, gap_xyz, occ_arr)
            return best_cam, "official", preset_cut, gap_hit
        if mode == "official":
            print(f"[WARN] Official view_cache unavailable for {sid}; falling back to synthetic.", flush=True)

    src_np = src_means.detach().cpu().numpy() if hasattr(src_means, "detach") else np.asarray(src_means)
    near = src_np[
        (src_np[:, 0] > gap_xyz[:, 0].min())
        & (src_np[:, 0] < gap_xyz[:, 0].max())
        & (src_np[:, 1] > gap_xyz[:, 1].min())
        & (src_np[:, 1] < gap_xyz[:, 1].max())
    ]
    z = float(np.median(near[:, 2])) if len(near) else float(np.median(gap_xyz[:, 2]))
    target = np.array([*(gap_xyz[:, :2].min(0) + gap_xyz[:, :2].max(0)) / 2.0, z], dtype=np.float64)
    if getattr(a, "domain", None) and dom_key in DOMAIN_RENDER_PRESETS:
        dist = preset_dist
    else:
        gap_span = float((gap_xyz[:, :2].max(0) - gap_xyz[:, :2].min(0)).max())
        dist = float(np.clip(gap_span * 1.3, 8.0, max(40.0, preset_dist)))
    cam = build_synthetic_camera(
        src_np,
        target=target,
        dist=dist,
        width=640,
        height=480,
        fov_deg=55.0,
        elevation_deg=40.0,
        azimuth_deg=45.0,
    )
    return cam, "synthetic", preset_cut, 1.0


def _compose_panel_strip(panels: list[tuple[str, object]], out_path: Path) -> None:
    from PIL import Image, ImageDraw

    gap = 10
    height = max(im.height for _, im in panels)
    total_w = sum(im.width for _, im in panels) + gap * (len(panels) - 1)
    row = Image.new("RGB", (total_w, height), "white")
    x_off = 0
    for title, im in panels:
        panel = im.copy()
        ImageDraw.Draw(panel).text((10, 10), title, fill="black")
        row.paste(panel, (x_off, 0))
        x_off += panel.width + gap
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row.save(out_path, quality=92)


def occupancy_metrics(pred_flags, gt_flags) -> dict:
    """Token-occupancy confusion counts and rates over the unknown region.

    `pred_flags` and `gt_flags` are boolean occupancy arrays: either `[N]` per-token
    occupancy or `[N, 8]` per-subcell presence flags (collapsed with `.any(axis=-1)`).
    A token is occupied when at least one of its 8 presence flags is > 0.

    Returns ``tp``, ``fp``, ``fn``, ``tn``, ``occ_acc``, ``occ_precision``,
    ``occ_recall``, ``occ_f1``, ``occ_iou``, ``pred_occ_rate`` and ``gt_occ_rate``
    (plus unprefixed aliases ``acc``, ``precision``, ``recall``, ``f1``, ``iou`` and
    ``unknown_gt_occ_rate`` = ``gt_occ_rate``).
    Empty-denominator conventions: precision / recall / iou / acc are 1.0 (vacuously
    correct), f1 is 0.0 only when precision + recall == 0, and rates are 0.0 for an
    empty mask.
    """
    pred = np.asarray(pred_flags)
    gt = np.asarray(gt_flags)
    if pred.ndim > 1:
        pred = pred.any(axis=-1)
    if gt.ndim > 1:
        gt = gt.any(axis=-1)
    pred = np.asarray(pred, dtype=bool).reshape(-1)
    gt = np.asarray(gt, dtype=bool).reshape(-1)
    if pred.shape != gt.shape:
        raise ValueError(f"pred_flags and gt_flags shapes differ: {pred.shape} vs {gt.shape}")
    n = int(pred.size)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = n - tp - fp - fn
    precision = 1.0 if tp + fp == 0 else tp / (tp + fp)
    recall = 1.0 if tp + fn == 0 else tp / (tp + fn)
    f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    union = tp + fp + fn
    iou = 1.0 if union == 0 else tp / union
    acc = 1.0 if n == 0 else (tp + tn) / n
    pred_occ_rate = 0.0 if n == 0 else (tp + fp) / n
    gt_occ_rate = 0.0 if n == 0 else (tp + fn) / n
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        occ_acc=float(acc),
        occ_precision=float(precision),
        occ_recall=float(recall),
        occ_f1=float(f1),
        occ_iou=float(iou),
        acc=float(acc),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        iou=float(iou),
        pred_occ_rate=float(pred_occ_rate),
        gt_occ_rate=float(gt_occ_rate),
        unknown_gt_occ_rate=float(gt_occ_rate),
    )


def masked_image_metrics(pred_img, ref_img, mask) -> dict:
    """PSNR / L1 / colour-shift diagnostics restricted to a 2D boolean `mask`.

    `mask` is `(H, W)` bool (True = pixel to score; typically the unobserved-region
    `hole_mask`). Only masked pixels contribute to the MSE, L1 and per-channel mean
    shift, so with an all-True mask this matches `compute_image_metrics` exactly.
    Returns ``psnr_db``, ``l1``, ``yellow_bias``, ``rgb_mean_shift`` and ``n_pixels``.
    An empty mask returns ``{"n_pixels": 0}``; a zero MSE is clamped like
    `compute_image_metrics` (PSNR capped at 100 dB).
    """
    pred = _to_float_rgb(pred_img)
    ref = _to_float_rgb(ref_img)
    if pred.shape != ref.shape:
        from PIL import Image

        ref_uint8 = (ref * 255.0).round().astype(np.uint8)
        ref = (
            np.asarray(
                Image.fromarray(ref_uint8).resize((pred.shape[1], pred.shape[0]), Image.Resampling.BILINEAR),
                dtype=np.float64,
            )
            / 255.0
        )
    m = np.asarray(mask, dtype=bool)
    if m.ndim == 3 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim != 2 or m.shape != pred.shape[:2]:
        raise ValueError(f"mask must be 2D (H, W) matching pred: mask {m.shape}, image {pred.shape[:2]}")
    n = int(np.count_nonzero(m))
    if n == 0:
        return {"n_pixels": 0}
    diff = pred[m] - ref[m]
    mse = float(np.mean(np.square(diff)))
    psnr_db = float(-10.0 * np.log10(max(mse, 1e-10)))
    l1 = float(np.mean(np.abs(diff)))
    dr, dg, db = (float(x) for x in diff.mean(axis=0))
    yellow_bias = float(0.5 * (dr + dg) - db)
    return dict(
        psnr_db=psnr_db,
        l1=l1,
        yellow_bias=yellow_bias,
        rgb_mean_shift=[dr, dg, db],
        n_pixels=n,
    )


def evaluate(a) -> dict:
    from gaussiandit.dit.sampling import CELL, ORIGIN, decode_tokens, generate, load_dit
    from gaussiandit.dit.tokens import SUBS, PackedScenes, SampleConfig, collate, sample_scene
    from gaussiandit.dit.trainer import context_masks

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, run = Path(a.out).resolve(), Path(a.run).resolve()
    out = run / "eval"

    no_released = bool(getattr(a, "no_released", False))
    released_only = bool(getattr(a, "released_only", False))
    if released_only and no_released:
        raise SystemExit("EVAL FAILED: --released-only 与 --no-released 不能同时使用 (released_only=True and no_released=True)")
    out.mkdir(parents=True, exist_ok=True)
    store = PackedScenes(data / "latents/packed/test")

    models = {}
    rel_lmap = None
    init_path = str(getattr(a, "init", None) or WEIGHTS / "GaussianDiT-B")
    if not no_released:
        released, _, rel_lmap, _ = load_dit(init_path, dev)
        models["released"] = released

    if released_only:
        # Zero-shot released baseline: never read run/latest.json or load a finetuned checkpoint.
        ckpt = init_path
        step = 0
        lmap = rel_lmap or store.map
    else:
        ckpt = run / json.loads((run / "latest.json").read_text(encoding="utf-8"))["checkpoint"]
        tuned, _, tuned_lmap, step = load_dit(str(ckpt), dev)
        models["finetuned"] = tuned
        lmap = tuned_lmap or store.map or rel_lmap

    vae = None
    render_limit = int(getattr(a, "render", 4))
    if render_limit > 0:
        from gaussiandit.vae.codec import load_vae

        shrink_chunks()
        vae_ckpt = getattr(a, "vae", None) or (WEIGHTS / "GaussianVAE")
        vae = load_vae(str(vae_ckpt), dev)[0]

    n_scenes = int(getattr(a, "scenes", 12))
    sample_steps = int(getattr(a, "sample_steps", 50))
    records = []
    for i in range(min(n_scenes, len(store))):
        rng = np.random.default_rng([777, i])
        s = sample_scene(store, i, rng, SampleConfig(max_tokens=4096, random_phase=False))
        batch = collate([s])
        batch["known"] = context_masks(batch, rng, 0.0, 1.0)
        unknown = ~batch["known"].numpy()
        if not unknown.any():
            continue
        x0 = batch["x0"].numpy().astype(np.float32)
        sid = s["source_id"]
        rec: dict = dict(scene=sid, unknown_tokens=int(unknown.sum()))
        tokens = {}
        gt_occ = (x0[unknown, -8:] > 0).any(-1)
        rec["unknown_gt_occ_rate"] = float(gt_occ.mean())
        for name, model in models.items():
            x = tokens[name] = generate(model, batch, steps=sample_steps, seed=0, device=dev)
            d = x[unknown] - x0[unknown]
            rec[f"{name}_latent_mse"] = float((d[:, :-8] ** 2).mean())
            rec[f"{name}_flag_acc"] = float(((x[unknown, -8:] > 0) == (x0[unknown, -8:] > 0)).mean())
            occ = occupancy_metrics((x[unknown, -8:] > 0).any(-1), gt_occ)
            for suffix in ("acc", "precision", "recall", "f1", "iou"):
                rec[f"{name}_occ_{suffix}"] = occ[f"occ_{suffix}"]
            rec[f"{name}_pred_occ_rate"] = occ["pred_occ_rate"]

        if vae is not None and len(records) < render_limit:
            from gaussiandit.vae.codec import decode_latents
            from PIL import Image

            cells = 2 * s["blocks"][:, None, :] + SUBS[None] - np.asarray(s["phase"])[None, None] + s["lo"]
            xyz = np.asarray(ORIGIN) + cells * CELL
            lo, hi = xyz[..., :2].min((0, 1)), xyz[..., :2].max((0, 1)) + CELL
            gap = xyz[unknown].reshape(-1, 3)
            meta = batch["meta"][0]

            src_info = store.sources[i]
            a0, cnt = int(src_info["start"]), int(src_info["count"])
            all_coords = np.asarray(store.cells[a0:a0 + cnt], dtype=np.int64)
            all_occ = np.asarray(store.occupied[a0:a0 + cnt], dtype=bool)
            occ_coords = all_coords[all_occ] if all_occ.any() else all_coords
            occ_xyz = np.asarray(ORIGIN, dtype=np.float64) + (occ_coords.astype(np.float64) + 0.5) * float(CELL)

            src_g = source_gaussians(data, sid, dev)
            cam, cam_source, max_scale, gap_hit = _resolve_eval_camera(
                a,
                sid=sid,
                data_dir=data,
                src_means=src_g["means"],
                gap_xyz=gap,
                scene_domain=s.get("domain"),
                occ_xyz=occ_xyz,
            )
            rec["camera_source"] = cam_source
            box = (lo, hi) if cam_source == "synthetic" else None

            if cam_source != "synthetic" and gap_hit < 0.20:
                vis_s, target_pos = _build_camera_aligned_sample(store, i, cam, max_tokens=4096)
                vis_batch = collate([vis_s])
                pos_xy = vis_batch["pos"].numpy()[:, :2]
                lo_xy, hi_xy = pos_xy.min(0), pos_xy.max(0)
                span_xy = hi_xy - lo_xy
                half_xy = np.maximum(span_xy * 0.16, float(vis_s["cell"]) * 2.0)
                if np.all(span_xy > 2.0 * half_xy):
                    ctr_xy = np.clip(target_pos[:2], lo_xy + half_xy, hi_xy - half_xy)
                else:
                    ctr_xy = 0.5 * (lo_xy + hi_xy)
                vis_unknown = np.all(
                    (pos_xy >= ctr_xy - half_xy) & (pos_xy <= ctr_xy + half_xy), axis=1
                )
                if not vis_unknown.any() or vis_unknown.all():
                    vis_known = context_masks(vis_batch, np.random.default_rng([777, i]), 0.0, 1.0)
                    vis_unknown = ~vis_known.numpy()
                if not vis_unknown.any():
                    nearest = int(np.argmin(np.linalg.norm(vis_batch["pos"].numpy() - target_pos[None], axis=1)))
                    vis_unknown = np.zeros(len(pos_xy), dtype=bool)
                    vis_unknown[nearest] = True
                vis_batch["known"] = torch.from_numpy(~vis_unknown)
                vis_x0 = vis_batch["x0"].numpy().astype(np.float32)
                vis_meta = vis_batch["meta"][0]
                vis_unknown_mask = vis_unknown
                vis_tokens = {
                    name: generate(model, vis_batch, steps=sample_steps, seed=0, device=dev)
                    for name, model in models.items()
                }
                rec["render_camera_aligned_window"] = True
                rec["render_unknown_tokens"] = int(vis_unknown.sum())
            else:
                vis_x0 = x0
                vis_meta = meta
                vis_unknown_mask = unknown
                vis_tokens = tokens
                if cam_source != "synthetic":
                    rec["render_camera_aligned_window"] = False

            def _decode_for_render(tok_arr: np.ndarray) -> dict:
                if cam_source != "synthetic":
                    cells_out, z_out = splice_window_into_tile_latents(
                        store, i, tok_arr, vis_meta, lmap, cam=cam, halo_m=6.0
                    )
                    return decode_latents(
                        vae, cells_out, z_out, vis_meta["origin"], vis_meta["root_size"], dev
                    )
                return decode_tokens(vae, tok_arr, vis_meta, lmap, dev)

            vae_g = _decode_for_render(vis_x0)
            src_im = render_scene(src_g, cam, dev, box=box, max_scale=max_scale, bg=1.0)
            vae_im = render_scene(vae_g, cam, dev, box=box, max_scale=max_scale, bg=1.0)
            vae_m = compute_image_metrics(vae_im, src_im)
            rec["vae_vs_source_psnr"] = vae_m["psnr_db"]
            rec["vae_rgb_shift"] = vae_m["rgb_mean_shift"]
            rec["vae_yellow_bias"] = vae_m["yellow_bias"]

            panels: list[tuple[str, object]] = []
            gt_im = None
            img_path = cam.get("image_path")
            if img_path is not None and Path(img_path).is_file():
                gt_im = Image.open(img_path).convert("RGB")
                if gt_im.size != (cam["width"], cam["height"]):
                    gt_im = gt_im.resize((cam["width"], cam["height"]), Image.Resampling.BILINEAR)
                src_gt_m = compute_image_metrics(src_im, gt_im)
                vae_gt_m = compute_image_metrics(vae_im, gt_im)
                rec["source_vs_gt_psnr"] = src_gt_m["psnr_db"]
                rec["vae_vs_gt_psnr"] = vae_gt_m["psnr_db"]
                panels.append(("GT RGB", gt_im))

            panels.append(("source 3DGS", src_im))
            panels.append(("VAE", vae_im))
            tok_masked = vis_x0.copy()
            tok_masked[vis_unknown_mask, -8:] = -1.0
            masked_g = _decode_for_render(tok_masked)
            masked_im = render_scene(masked_g, cam, dev, box=box, max_scale=max_scale, bg=1.0)
            panels.append(("masked context", masked_im))
            gen_ims: dict[str, object] = {}
            for name in models:
                gen_g = _decode_for_render(vis_tokens[name])
                gen_im = render_scene(gen_g, cam, dev, box=box, max_scale=max_scale, bg=1.0)
                gen_ims[name] = gen_im
                panels.append((name, gen_im))

            if gt_im is not None:
                # Unobserved-region mask: pixels where carving the unknown tokens out of the
                # GT-token decode (vae_im) visibly changes the image (masked context).
                vae_arr = _to_float_rgb(vae_im)
                masked_arr = _to_float_rgb(masked_im)
                hole_mask = np.mean(np.abs(vae_arr - masked_arr), axis=-1) > UNOBS_DIFF_THRESHOLD
                n_hole = int(np.count_nonzero(hole_mask))
                rec["unobs_mask_pixels"] = n_hole
                rec["unobs_mask_ratio"] = float(n_hole / hole_mask.size) if hole_mask.size else 0.0
                if n_hole > 0:
                    masked_m = masked_image_metrics(masked_im, gt_im, hole_mask)
                    rec["masked_unobs_psnr"] = masked_m["psnr_db"]
                    rec["masked_unobs_l1"] = masked_m["l1"]
                    for name in models:
                        gen_arr = _to_float_rgb(gen_ims[name])
                        gen_m = masked_image_metrics(gen_arr, gt_im, hole_mask)
                        rec[f"{name}_unobs_psnr"] = gen_m["psnr_db"]
                        rec[f"{name}_unobs_l1"] = gen_m["l1"]
                        rec[f"{name}_unobs_yellow_bias"] = gen_m["yellow_bias"]
                        changed = np.mean(np.abs(gen_arr - masked_arr), axis=-1) > UNOBS_DIFF_THRESHOLD
                        rec[f"{name}_unobs_changed_frac"] = float(changed[hole_mask].mean())

            _compose_panel_strip(panels, out / f"{sid}.jpg")

        records.append(rec)
        print(json.dumps(rec), flush=True)

    if not records:
        raise SystemExit("EVAL FAILED: 没有可评测的场景")

    scalar_suffixes = (
        "_mse",
        "_acc",
        "_psnr",
        "_yellow_bias",
        "_l1",
        "_f1",
        "_iou",
        "_precision",
        "_recall",
        "_rate",
        "_frac",
        "_ratio",
        "_pixels",
    )
    all_keys = sorted({k for r in records for k in r if k.endswith(scalar_suffixes)})
    summary = dict(
        checkpoint=str(ckpt),
        step=step,
        scenes=len(records),
        camera_mode=getattr(a, "camera", "auto") or "auto",
        no_released=no_released,
    )
    if released_only:
        summary["released_only"] = True
    for k in all_keys:
        vals = [r[k] for r in records if k in r and r[k] is not None]
        if vals:
            summary[k] = float(np.mean(vals))
    shifts = [r["vae_rgb_shift"] for r in records if "vae_rgb_shift" in r]
    if shifts:
        summary["vae_rgb_shift"] = [float(x) for x in np.mean(np.asarray(shifts, dtype=np.float64), axis=0)]

    payload = dict(summary=summary, per_scene=records)
    with open(out / "metrics.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=1) + "\n")
    print("EVAL OK", json.dumps(summary, indent=1))
    return payload

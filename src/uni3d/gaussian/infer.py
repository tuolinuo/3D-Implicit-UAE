"""Unified standalone inference: unconditional, complete, edit, and recon."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from .common import GDIT, WEIGHTS, shrink_chunks

LATTICE = ((-5.12, -5.12, -1.28), 2.56, (4, 4, 2), 5, 1)


def _domain_preset(domain: str | None) -> tuple[float, float]:
    """Return (dist, max_scale) preset from cameras.DOMAIN_RENDER_PRESETS."""
    from .cameras import DOMAIN_RENDER_PRESETS

    key = (domain or "indoor").lower()
    if key not in DOMAIN_RENDER_PRESETS:
        key = "indoor"
    return DOMAIN_RENDER_PRESETS[key]


def resolve_scene_index(sources: list, scene_arg: str | int) -> int:
    """Resolve --scene as either integer index or exact source_id (handles str or dict entries)."""
    ids = [s["source_id"] if isinstance(s, dict) else s for s in sources]
    if isinstance(scene_arg, int):
        idx = scene_arg
    else:
        raw = str(scene_arg).strip()
        if raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit()):
            idx = int(raw)
        elif raw in ids:
            return ids.index(raw)
        else:
            raise ValueError(f"Scene '{raw}' not found in available sources (count={len(ids)})")
    if idx < 0 or idx >= len(ids):
        raise ValueError(f"Scene index {idx} out of range for {len(ids)} sources")
    return idx


def validate_infer_args(a) -> None:
    """Validate infer CLI arguments across all four modes."""
    mode = getattr(a, "mode", None)
    if mode not in ("unconditional", "complete", "edit", "recon"):
        raise ValueError(f"Unsupported infer mode: {mode!r}")

    strength = float(getattr(a, "strength", 0.8))
    if not (0.0 < strength <= 1.0):
        raise ValueError(f"--strength must be in (0, 1], got {strength}")

    box = getattr(a, "box", None)
    if box is not None:
        if len(box) != 6:
            raise ValueError(f"--box expects 6 floats (xmin ymin zmin xmax ymax zmax), got {len(box)}")
        xmin, ymin, zmin, xmax, ymax, zmax = map(float, box)
        if not (xmin < xmax and ymin < ymax and zmin < zmax):
            raise ValueError(f"--box requires min < max on all axes, got {box}")

    if mode == "complete" and not getattr(a, "out", None):
        raise ValueError("--mode complete requires --out (prepared data directory with latents/packed)")
    if mode in ("edit", "recon") and not (getattr(a, "out", None) or getattr(a, "ply", None)):
        raise ValueError(f"--mode {mode} requires --out or --ply")

    if getattr(a, "sample_steps", 50) <= 0:
        raise ValueError("--sample-steps must be positive")
    if getattr(a, "max_tokens", 4096) <= 0:
        raise ValueError("--max-tokens must be positive")


def box_token_mask(pos, box) -> np.ndarray:
    """Return boolean mask [N] of token positions inside (xmin, ymin, zmin, xmax, ymax, zmax)."""
    arr = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos, dtype=np.float32)
    xmin, ymin, zmin, xmax, ymax, zmax = map(float, box)
    lo = np.array([xmin, ymin, zmin], dtype=np.float32)
    hi = np.array([xmax, ymax, zmax], dtype=np.float32)
    return np.all((arr >= lo) & (arr <= hi), axis=-1)


def _auto_edit_box(pos: np.ndarray, frac: float = 0.4) -> tuple[float, float, float, float, float, float]:
    """Choose a centered 3D box covering `frac` of the xy extent and full z height."""
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    span = hi - lo
    center = (lo + hi) * 0.5
    half = span * (frac * 0.5)
    return (
        float(center[0] - half[0]),
        float(center[1] - half[1]),
        float(lo[2]),
        float(center[0] + half[0]),
        float(center[1] + half[1]),
        float(hi[2]),
    )


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OpenCV-style w2c 4x4 view matrix looking from eye toward target (z-up world)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    z = target - eye
    norm = np.linalg.norm(z)
    z = z / (norm if norm > 1e-8 else 1.0)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = np.stack([x, y, z], axis=0)
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def make_synthetic_cameras(
    means,
    dist: float | None = None,
    n_views: int = 4,
    width: int = 640,
    height: int = 480,
    fov_deg: float = 55.0,
    elevation_deg: float = 35.0,
) -> list[dict]:
    """Build scene-centered orbit cameras aimed directly at the 3DGS robust bounds."""
    arr = means.detach().cpu().numpy() if hasattr(means, "detach") else np.asarray(means, dtype=np.float64)
    if len(arr) == 0:
        center = np.zeros(3, dtype=np.float64)
        radius = 4.0
    else:
        lo = np.quantile(arr, 0.05, axis=0)
        hi = np.quantile(arr, 0.95, axis=0)
        center = 0.5 * (lo + hi)
        extent = np.linalg.norm(hi - lo)
        radius = float(max(extent * 0.85, 2.0))
    d = float(dist) if dist is not None else radius
    f = width / 2.0 / np.tan(np.radians(fov_deg) / 2.0)
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    el = np.radians(elevation_deg)
    cams = []
    for i in range(max(1, n_views)):
        az = np.radians(45.0 + i * (360.0 / max(1, n_views)))
        eye = center + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
        w2c = _look_at(eye, center).astype(np.float32)
        c2w = np.linalg.inv(w2c).astype(np.float32)
        cams.append(
            dict(
                viewmat=w2c,
                c2w=c2w,
                K=K,
                width=width,
                height=height,
                image_path=None,
                source_split="synthetic",
                frame_id=f"orbit_{i}",
            )
        )
    return cams


def select_cameras(
    a,
    sid: str | None = None,
    store_dir: Path | None = None,
    scene_means=None,
    max_views: int = 4,
) -> tuple[list[dict], str]:
    """Select rendering cameras according to --camera (auto|v4|official|synthetic)."""
    from .cameras import load_official_cameras, load_v4_cameras

    mode = getattr(a, "camera", "auto") or "auto"
    v4_root = Path(getattr(a, "v4_root", None) or ".")
    preset_dist, _ = _domain_preset(getattr(a, "domain", None))
    dist = getattr(a, "dist", None)

    if mode in ("auto", "v4") and sid:
        try:
            cams = load_v4_cameras(v4_root, sid, store_dir=store_dir, max_views=max_views)
            if cams:
                return cams, "v4"
        except Exception as exc:
            if mode == "v4":
                raise RuntimeError(f"Failed to load V4 cameras for '{sid}': {exc}") from exc

    if mode in ("auto", "official") and sid:
        try:
            cams = load_official_cameras(sid, gdit_root=GDIT, max_views=max_views)
            if cams:
                return cams, "official"
        except Exception as exc:
            if mode == "official":
                raise RuntimeError(f"Failed to load official cameras for '{sid}': {exc}") from exc

    syn_dist = float(dist) if dist is not None else (preset_dist if getattr(a, "domain", None) else None)
    cams = make_synthetic_cameras(scene_means if scene_means is not None else np.zeros((0, 3)), dist=syn_dist, n_views=max_views)
    return cams, "synthetic"


def partial_noise_sample(model, batch: dict, edit_mask, strength: float = 0.8, steps: int = 50, seed: int = 0, device="cuda") -> np.ndarray:
    """Rectified-flow SDEdit / masked resampling: noise tokens inside edit_mask to strength and denoise back to 0."""
    import torch
    from gaussiandit.dit.model import _shift
    from gaussiandit.dit.trainer import to_device

    dev = torch.device(device)
    b = to_device(batch, dev)
    m = getattr(model, "module", model)
    shift = float(m.cfg.get("t_shift", 3.0))
    x0 = b["x0"].float()
    n, d = x0.shape
    mask = torch.as_tensor(edit_mask, dtype=torch.bool, device=dev).reshape(n)
    known = ~mask

    gen = torch.Generator(device=dev).manual_seed(int(seed))
    eps = torch.randn(x0.shape, device=dev, generator=gen)
    # Build shifted flow-matching schedule from 1 -> 0, then start from the index matching `strength`.
    ts = _shift(torch.linspace(1.0, 0.0, steps + 1, device=dev), shift)
    start_idx = int(round((1.0 - float(strength)) * steps))
    start_idx = max(0, min(steps - 1, start_idx))
    t0 = ts[start_idx]
    x = torch.where(mask[:, None], (1.0 - t0) * x0 + t0 * eps, x0)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for i in range(start_idx, steps):
            t, tn = ts[i], ts[i + 1]
            tt = torch.full((n,), float(t), device=dev)
            if known.any():
                tk = torch.full((n,), 0.02, device=dev)
                knoise = torch.randn(x0.shape, device=dev, generator=gen)
                x = torch.where(known[:, None], (1.0 - tk[:, None]) * x0 + tk[:, None] * knoise, x)
                tt = torch.where(known, tk, tt)
            x0_hat = model(x, tt, b["pos"], b["seq_counts"])["x0"].float()
            v = (x - x0_hat) / t.clamp_min(1e-5)
            if tn <= 0:
                x = x0_hat
                break
            x = x + (tn - t) * v
    out = torch.where(known[:, None], x0, x)
    return out.float().cpu().numpy()


def _source_gaussians(data_dir: Path, sid: str, device) -> dict:
    import torch

    d = data_dir / "store" / sid
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    g = {
        k: np.load(d / "gaussians" / f"{k}.npy").astype(np.float32)
        for k in ("means", "log_scales", "quats", "colors", "opacities")
    }
    g["means"] = g["means"] + np.asarray(meta["translation"], np.float32)
    g["scales"] = np.exp(g.pop("log_scales"))
    return {k: torch.tensor(v, device=device) for k, v in g.items()}


def _save_panel(panels: list[tuple[str, object]], path: Path) -> None:
    from PIL import Image, ImageDraw

    if not panels:
        return
    h = max(im.height for _, im in panels)
    gap = 10
    total_w = sum(im.width for _, im in panels) + gap * (len(panels) - 1)
    canvas = Image.new("RGB", (total_w, h), "white")
    x = 0
    for title, im in panels:
        draw = ImageDraw.Draw(im)
        draw.text((10, 10), title, fill="black")
        canvas.paste(im, (x, 0))
        x += im.width + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


def _load_gt_image(cam: dict, target_size: tuple[int, int]):
    from PIL import Image

    img_path = cam.get("image_path")
    if not img_path:
        return None
    p = Path(img_path)
    if not p.is_file():
        return None
    return Image.open(p).convert("RGB").resize(target_size, Image.BILINEAR)


def resolve_checkpoint_path(path: str | Path, prefer_subdir: str | None = None) -> str:
    """Resolve a checkpoint file, HF model dir, or trainer run dir (with latest.json) to a loadable path."""
    p = Path(path)
    if not p.is_dir():
        return str(path)
    if prefer_subdir:
        sub = p / prefer_subdir
        if (sub / "config.json").is_file() and (sub / "model.safetensors").is_file():
            return str(sub)
    if (p / "config.json").is_file() and (p / "model.safetensors").is_file():
        return str(p)
    latest = p / "latest.json"
    if latest.is_file():
        info = json.loads(latest.read_text(encoding="utf-8"))
        ckpt = p / info["checkpoint"]
        if not ckpt.is_file():
            raise FileNotFoundError(f"latest.json in {p} points to missing checkpoint: {ckpt}")
        return str(ckpt)
    return str(path)


def _load_dit_and_vae(a, dev, need_dit: bool = True, packed_store=None):
    from gaussiandit.dit.sampling import load_dit
    from gaussiandit.vae.codec import load_vae

    shrink_chunks()
    vae_path = resolve_checkpoint_path(a.vae or WEIGHTS / "GaussianVAE", prefer_subdir="vae")
    vae, vae_cfg, vae_info = load_vae(vae_path, dev)
    if not need_dit:
        return None, None, None, 0, vae, vae_cfg, vae_info

    dit_path = resolve_checkpoint_path(a.ckpt or WEIGHTS / "GaussianDiT-B")
    model, cfg, lmap, step = load_dit(dit_path, dev)
    if lmap is None and packed_store is not None:
        lmap = packed_store.map
    if lmap is None:
        raise SystemExit("DiT checkpoint has no latent_map: pass --out with latents/packed or use a checkpoint with latent_map")
    return model, cfg, lmap, step, vae, vae_cfg, vae_info


def _resolve_save_dir(a) -> Path:
    if a.save:
        d = Path(a.save).resolve()
    elif a.out:
        d = Path(a.out).resolve() / "infer" / a.mode
    else:
        d = Path("infer_outputs").resolve() / a.mode
    d.mkdir(parents=True, exist_ok=True)
    return d


def _max_scale(a) -> float:
    if getattr(a, "cut", None) is not None:
        return float(a.cut)
    _, preset_cut = _domain_preset(getattr(a, "domain", None))
    return preset_cut


def _infer_unconditional(a, save_dir: Path, dev) -> dict:
    from gaussiandit.dit.sampling import decode_tokens, empty_box, generate
    from gaussiandit.dit.tokens import collate
    from gaussiandit.utils import export_ply
    from .cameras import render_scene

    model, _, lmap, step, vae, _, _ = _load_dit_and_vae(a, dev, need_dit=True)
    size_m = (6.4, 4.8, 2.88)
    max_sc = _max_scale(a)
    items = []
    for seed in a.seeds:
        sample = empty_box(size_m=size_m, latent=len(lmap.mean))
        batch = collate([sample])
        tokens = generate(model, batch, steps=a.sample_steps, seed=seed, device=dev)
        scene = decode_tokens(vae, tokens, batch["meta"][0], lmap, dev)
        ply_path = save_dir / f"uncond_seed{seed}.ply"
        export_ply(ply_path, scene)

        cams = make_synthetic_cameras(scene["means"], dist=a.dist, n_views=4)
        panels = []
        for idx, cam in enumerate(cams):
            im = render_scene(scene, cam, dev, max_scale=max_sc, bg=1.0)
            panels.append((f"seed={seed} view={idx}", im))
        img_path = save_dir / f"uncond_seed{seed}.jpg"
        _save_panel(panels, img_path)

        items.append(
            dict(
                seed=int(seed),
                occupied_cells=int((tokens[:, -8:] > 0).sum()),
                gaussians=int(len(scene["means"])),
                ply=str(ply_path),
                image=str(img_path),
            )
        )
        print(json.dumps(items[-1]), flush=True)
    return dict(mode="unconditional", dit_step=int(step), size_m=list(size_m), results=items)


def _infer_complete(a, save_dir: Path, dev) -> dict:
    from gaussiandit.dit.sampling import decode_tokens, generate
    from gaussiandit.dit.tokens import PackedScenes, SampleConfig, collate, sample_scene
    from gaussiandit.dit.trainer import context_masks
    from gaussiandit.utils import export_ply
    from .cameras import compute_image_metrics, render_scene

    data_dir = Path(a.out).resolve()
    packed = PackedScenes(data_dir / "latents/packed" / a.split)
    source_ids = [r["source_id"] if isinstance(r, dict) else r for r in packed.sources]
    idx = resolve_scene_index(source_ids, a.scene)
    sid = source_ids[idx]
    model, _, lmap, step, vae, _, _ = _load_dit_and_vae(a, dev, need_dit=True, packed_store=packed)

    rng = np.random.default_rng([777, idx])
    s = sample_scene(packed, idx, rng, SampleConfig(max_tokens=a.max_tokens, random_phase=False))
    batch = collate([s])
    if a.box is not None:
        unknown_mask = box_token_mask(batch["pos"], a.box)
        import torch

        batch["known"] = torch.from_numpy(~unknown_mask)
    else:
        batch["known"] = context_masks(batch, rng, 0.0, 1.0)
    known = batch["known"].numpy()
    unknown = ~known
    x0 = batch["x0"].numpy().astype(np.float32)
    meta = batch["meta"][0]
    src_g = _source_gaussians(data_dir, sid, dev) if (data_dir / "store" / sid / "meta.json").is_file() else None
    vae_g = decode_tokens(vae, x0, meta, lmap, dev)
    only_known = np.where(known[:, None], x0, np.concatenate([np.zeros_like(x0[:, :-8]), -np.ones_like(x0[:, -8:])], axis=1))
    known_g = decode_tokens(vae, only_known, meta, lmap, dev)

    ref_means = src_g["means"] if src_g is not None else vae_g["means"]
    cams, cam_source = select_cameras(a, sid=sid, store_dir=data_dir / "store" / sid, scene_means=ref_means, max_views=2)
    max_sc = _max_scale(a)
    results = []
    for seed in a.seeds:
        tokens = generate(model, batch, steps=a.sample_steps, seed=seed, device=dev)
        gen_g = decode_tokens(vae, tokens, meta, lmap, dev)
        ply_path = save_dir / f"{sid}_complete_seed{seed}.ply"
        export_ply(ply_path, gen_g)
        export_ply(save_dir / f"{sid}_known.ply", known_g)
        export_ply(save_dir / f"{sid}_vae.ply", vae_g)

        d = tokens[unknown] - x0[unknown] if unknown.any() else np.zeros((1, tokens.shape[1]), np.float32)
        rec = dict(
            scene=sid,
            seed=int(seed),
            camera_source=cam_source,
            unknown_tokens=int(unknown.sum()),
            latent_mse=float((d[:, :-8] ** 2).mean()) if unknown.any() else 0.0,
            flag_acc=float(((tokens[unknown, -8:] > 0) == (x0[unknown, -8:] > 0)).mean()) if unknown.any() else 1.0,
            ply=str(ply_path),
        )
        cam = cams[0]
        panels = []
        gt = _load_gt_image(cam, (cam["width"], cam["height"]))
        if gt is not None:
            panels.append(("GT RGB", gt))
        if src_g is not None:
            panels.append(("source", render_scene(src_g, cam, dev, max_scale=max_sc, bg=1.0)))
        im_known = render_scene(known_g, cam, dev, max_scale=max_sc, bg=1.0)
        im_vae = render_scene(vae_g, cam, dev, max_scale=max_sc, bg=1.0)
        im_gen = render_scene(gen_g, cam, dev, max_scale=max_sc, bg=1.0)
        panels.extend([("known", im_known), ("VAE", im_vae), (f"complete s={seed}", im_gen)])
        rec["gen_vs_vae"] = compute_image_metrics(im_gen, im_vae)
        img_path = save_dir / f"{sid}_complete_seed{seed}.jpg"
        _save_panel(panels, img_path)
        rec["image"] = str(img_path)
        results.append(rec)
        print(json.dumps(rec), flush=True)
    return dict(mode="complete", dit_step=int(step), scene=sid, camera_source=cam_source, results=results)


def _encode_ply_to_temp_store(ply_path: Path, tmp_root: Path, domain: str) -> dict:
    from gaussiandit.data.sources import build_store
    from gaussiandit.data.store import Lattice
    from gaussiandit.data.units import source_units

    sid = ply_path.stem
    store_root = tmp_root / "store"
    build_store(dict(source_id=sid, domain=domain, path=str(ply_path), reader="3dgs_ply"), str(store_root), Lattice(*LATTICE))
    row = dict(source_id=sid, domain=domain, store=str(store_root / sid))
    row["units"] = source_units(row)
    return row


def _infer_edit(a, save_dir: Path, dev) -> dict:
    from gaussiandit.dit.sampling import decode_tokens
    from gaussiandit.dit.tokens import LatentMap, PackedScenes, SampleConfig, collate, make_scene, sample_scene, token_array, tokenize
    from gaussiandit.utils import export_ply
    from gaussiandit.vae.codec import encode_source
    from .cameras import compute_image_metrics, render_scene

    max_sc = _max_scale(a)
    data_dir = Path(a.out).resolve() if a.out else None
    tmp_ctx = None
    try:
        if data_dir and (data_dir / "latents/packed" / a.split / "index.json").is_file():
            packed = PackedScenes(data_dir / "latents/packed" / a.split)
            source_ids = [r["source_id"] if isinstance(r, dict) else r for r in packed.sources]
            idx = resolve_scene_index(source_ids, a.scene)
            sid = source_ids[idx]
            model, _, lmap, step, vae, _, _ = _load_dit_and_vae(a, dev, need_dit=True, packed_store=packed)
            rng = np.random.default_rng([777, idx])
            s = sample_scene(packed, idx, rng, SampleConfig(max_tokens=a.max_tokens, random_phase=False))
            batch = collate([s])
            store_dir = data_dir / "store" / sid
            src_g = _source_gaussians(data_dir, sid, dev) if (store_dir / "meta.json").is_file() else None
        else:
            if not a.ply:
                raise SystemExit("INFER FAILED: --mode edit requires --out with packed latents or --ply")
            ply_path = Path(a.ply).resolve()
            sid = ply_path.stem
            model, _, lmap, step, vae, vae_cfg, _ = _load_dit_and_vae(a, dev, need_dit=True)
            tmp_ctx = tempfile.TemporaryDirectory(prefix="gdit_edit_")
            row = _encode_ply_to_temp_store(ply_path, Path(tmp_ctx.name), a.domain or "indoor")
            arr = encode_source(vae, vae_cfg, row, dev)
            feats = lmap.encode(arr["z"])
            occ = np.unpackbits(arr["occ8"], axis=1).any(axis=1)
            meta = dict(cell=float(vae_cfg.lattice.root_size) / 2 ** vae_cfg.dense.cell_depth, dense_margin=vae_cfg.dense.dense_margin,
                        origin=[float(x) for x in vae_cfg.lattice.origin], root_size=float(vae_cfg.lattice.root_size))
            sc = make_scene(arr["coords32"].astype(np.int64), feats, occ, meta)
            tok = tokenize(sc)
            s = dict(x0=token_array(tok), pos=tok["pos"], void=~tok["present"], blocks=tok["blocks"], phase=tok["phase"],
                     lo=sc.lo, source_id=sid, domain=row["domain"], cell=meta["cell"], origin=meta["origin"], root_size=meta["root_size"])
            batch = collate([s])
            store_dir = Path(row["store"])
            src_g = _source_gaussians(Path(tmp_ctx.name), sid, dev)

        pos = batch["pos"].numpy()
        box = tuple(map(float, a.box)) if a.box is not None else _auto_edit_box(pos, frac=0.4)
        edit_mask = box_token_mask(pos, box)
        if not edit_mask.any():
            raise SystemExit(f"INFER FAILED: edit --box {box} selects 0 tokens")

        x0 = batch["x0"].numpy().astype(np.float32)
        meta = batch["meta"][0]
        before_g = decode_tokens(vae, x0, meta, lmap, dev)
        ref_means = src_g["means"] if src_g is not None else before_g["means"]
        cams, cam_source = select_cameras(a, sid=sid, store_dir=store_dir, scene_means=ref_means, max_views=2)
        cam = cams[0]
        im_before = render_scene(before_g, cam, dev, max_scale=max_sc, bg=1.0)

        results = []
        for seed in a.seeds:
            tokens = partial_noise_sample(
                model,
                batch,
                edit_mask=edit_mask,
                strength=a.strength,
                steps=a.sample_steps,
                seed=seed,
                device=dev,
            )
            after_g = decode_tokens(vae, tokens, meta, lmap, dev)
            ply_path = save_dir / f"{sid}_edit_s{seed}_str{a.strength:.2f}.ply"
            export_ply(ply_path, after_g)
            im_after = render_scene(after_g, cam, dev, max_scale=max_sc, bg=1.0)
            panels = []
            gt = _load_gt_image(cam, (cam["width"], cam["height"]))
            if gt is not None:
                panels.append(("GT RGB", gt))
            panels.extend([("before (VAE)", im_before), (f"edited s={seed} str={a.strength:.2f}", im_after)])
            img_path = save_dir / f"{sid}_edit_s{seed}_str{a.strength:.2f}.jpg"
            _save_panel(panels, img_path)
            rec = dict(
                scene=sid,
                seed=int(seed),
                strength=float(a.strength),
                box=list(box),
                edited_tokens=int(edit_mask.sum()),
                total_tokens=int(len(edit_mask)),
                camera_source=cam_source,
                after_vs_before=compute_image_metrics(im_after, im_before),
                ply=str(ply_path),
                image=str(img_path),
            )
            results.append(rec)
            print(json.dumps(rec), flush=True)
        return dict(mode="edit", dit_step=int(step), scene=sid, box=list(box), strength=float(a.strength), results=results)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _infer_recon(a, save_dir: Path, dev) -> dict:
    from gaussiandit.data.units import read_manifest
    from gaussiandit.utils import export_ply
    from gaussiandit.vae.codec import reconstruct_source
    from .cameras import compute_image_metrics, render_scene

    _, _, _, _, vae, vae_cfg, vae_info = _load_dit_and_vae(a, dev, need_dit=False)
    max_sc = _max_scale(a)
    tmp_ctx = None
    try:
        if a.ply:
            ply_path = Path(a.ply).resolve()
            tmp_ctx = tempfile.TemporaryDirectory(prefix="gdit_recon_")
            row = _encode_ply_to_temp_store(ply_path, Path(tmp_ctx.name), a.domain or "indoor")
            data_dir = Path(tmp_ctx.name)
        else:
            data_dir = Path(a.out).resolve()
            manifest_path = data_dir / "manifests" / f"{a.split}.jsonl"
            if manifest_path.is_file():
                rows = read_manifest(str(manifest_path))
                sources = [r["source_id"] for r in rows]
                idx = resolve_scene_index(sources, a.scene)
                row = rows[idx]
            else:
                store_root = data_dir / "store"
                sources = sorted(p.name for p in store_root.iterdir() if (p / "meta.json").is_file())
                idx = resolve_scene_index(sources, a.scene)
                sid = sources[idx]
                from gaussiandit.data.units import source_units

                row = dict(source_id=sid, domain=a.domain or "rubble", store=str(store_root / sid))
                row["units"] = source_units(row)

        sid = row["source_id"]
        src_g = _source_gaussians(data_dir, sid, dev)
        rec_g = reconstruct_source(vae, vae_cfg, row, dev)
        rec_g = {k: v.to(dev) for k, v in rec_g.items()}
        ply_path = save_dir / f"{sid}_vae_recon.ply"
        export_ply(ply_path, rec_g)

        cams, cam_source = select_cameras(a, sid=sid, store_dir=Path(row["store"]), scene_means=src_g["means"], max_views=2)
        syn_cams = make_synthetic_cameras(src_g["means"], dist=a.dist or _domain_preset(a.domain or row.get("domain"))[0], n_views=1)
        all_cams = cams[:1] + ([syn_cams[0]] if cam_source != "synthetic" else [])

        view_metrics = []
        img_paths = []
        for vi, cam in enumerate(all_cams):
            im_src = render_scene(src_g, cam, dev, max_scale=max_sc, bg=1.0)
            im_rec = render_scene(rec_g, cam, dev, max_scale=max_sc, bg=1.0)
            gt = _load_gt_image(cam, (cam["width"], cam["height"]))
            panels = []
            vm = dict(view=vi, source=cam["source_split"], frame_id=cam.get("frame_id", f"v{vi}"))
            if gt is not None:
                panels.append(("GT RGB", gt))
                vm["source_vs_gt"] = compute_image_metrics(im_src, gt)
                vm["vae_vs_gt"] = compute_image_metrics(im_rec, gt)
            vm["vae_vs_source"] = compute_image_metrics(im_rec, im_src)
            panels.extend([("source 3DGS", im_src), ("VAE recon", im_rec)])
            tag = "real" if vi == 0 and cam_source != "synthetic" else "overview"
            out_img = save_dir / f"{sid}_recon_{tag}.jpg"
            _save_panel(panels, out_img)
            img_paths.append(str(out_img))
            view_metrics.append(vm)

        summary = dict(
            mode="recon",
            scene=sid,
            domain=a.domain or row.get("domain"),
            vae=vae_info,
            camera_source=cam_source,
            source_gaussians=int(len(src_g["means"])),
            recon_gaussians=int(len(rec_g["means"])),
            ply=str(ply_path),
            images=img_paths,
            views=view_metrics,
        )
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def infer(a) -> dict:
    """Entry point for `python -m uni3d.gaussian infer`."""
    validate_infer_args(a)
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = _resolve_save_dir(a)
    if a.mode == "unconditional":
        summary = _infer_unconditional(a, save_dir, dev)
    elif a.mode == "complete":
        summary = _infer_complete(a, save_dir, dev)
    elif a.mode == "edit":
        summary = _infer_edit(a, save_dir, dev)
    elif a.mode == "recon":
        summary = _infer_recon(a, save_dir, dev)
    else:
        raise ValueError(f"Unsupported mode: {a.mode}")

    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"INFER OK {save_dir}", flush=True)
    return summary

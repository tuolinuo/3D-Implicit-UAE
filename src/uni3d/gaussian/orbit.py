"""3D multi-angle orbit rendering: contact sheets and optional GIFs for store / PLY Gaussians.

Reads a prepared `store/<sid>` scene (translated store frame) and/or 3DGS `.ply` files, builds
scene-centered orbit cameras with `cameras.build_synthetic_camera`, rasterizes every
(object, camera) cell with `cameras.render_scene`, and writes:

  <save>/<label>_orbit.jpg     per-object contact sheet (one row, one column per camera)
  <save>/orbit_all.jpg         all-objects comparison sheet (only when >1 object)
  <save>/<label>_orbit.gif     animated orbit (only with --gif; failures recorded in `skipped`)
  <save>/summary.json          metadata (objects, views, elevations, files, n_gaussians, ...)

`gsplat`, `PIL` and the PLY reader are imported lazily / inside helpers so CPU unit tests can
mock `render_scene` without a GPU.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from . import cameras as _cameras
from .cameras import build_synthetic_camera, render_scene

__all__ = [
    "orbit",
    "orbit_cameras",
    "load_ply_gaussians",
    "load_store_gaussians",
    "render_orbit_images",
    "render_orbit_sheet",
]

# Kept so tests may monkeypatch either `uni3d.gaussian.orbit.render_scene` or
# `uni3d.gaussian.cameras.render_scene`; `_render_one` honours whichever was replaced.
_ORIGINAL_RENDER_SCENE = render_scene

_INT_RE = re.compile(r"[+-]?\d+")
_UNSAFE_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f\s]')
_RESERVED_STEMS = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _as_means(means) -> np.ndarray:
    """Coerce a means array-like (numpy or torch tensor) to `(N, 3)` float64."""
    arr = means.detach().cpu().numpy() if hasattr(means, "detach") else np.asarray(means)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return arr.reshape(-1, 3)


def _robust_target(means) -> np.ndarray:
    """Per-axis midpoint of the 5%/95% quantile range (matches `build_synthetic_camera`)."""
    arr = _as_means(means)
    if len(arr) == 0:
        return np.zeros(3, dtype=np.float64)
    lo = np.quantile(arr, 0.05, axis=0)
    hi = np.quantile(arr, 0.95, axis=0)
    return 0.5 * (lo + hi)


def _normalize_elevations(elevations) -> list[float]:
    """Accept a scalar or any iterable of elevations (degrees). `None` -> `[20.0]`."""
    if elevations is None:
        return [20.0]
    if isinstance(elevations, (int, float, np.integer, np.floating)):
        return [float(elevations)]
    return [float(e) for e in elevations]


def orbit_cameras(
    means,
    n_views: int = 8,
    elevations=(20.0,),
    width: int = 480,
    height: int = 360,
    fov_deg: float = 55.0,
    dist: float | None = None,
    target=None,
) -> list[dict]:
    """Build `n_views` evenly spaced azimuth cameras for every elevation.

    The default target is the robust scene center `0.5 * (q05 + q95)` per axis. Azimuths are
    `360 * i / n_views` degrees starting at 0; the result is ordered elevation-major and always
    has exactly `n_views * len(elevations)` entries. Each dict is a `render_scene`-compatible
    camera from `cameras.build_synthetic_camera` with a descriptive `frame_id`
    (`orbit_elevation<deg>_azimuth<deg>`) plus `elevation_deg` / `azimuth_deg` / `orbit_index`.
    """
    n_views = int(n_views)
    if n_views < 1:
        raise ValueError(f"n_views must be >= 1, got {n_views}")
    elevs = _normalize_elevations(elevations)
    tgt = np.asarray(target, dtype=np.float64).reshape(3) if target is not None else _robust_target(means)
    d_arg = None if dist is None else float(dist)
    cams: list[dict] = []
    for el in elevs:
        for i in range(n_views):
            az = 360.0 * i / n_views
            cam = build_synthetic_camera(
                means,
                target=tgt,
                dist=d_arg,
                width=int(width),
                height=int(height),
                fov_deg=float(fov_deg),
                elevation_deg=float(el),
                azimuth_deg=float(az),
            )
            cam["frame_id"] = f"orbit_elevation{float(el)}_azimuth{float(az)}"
            cam["elevation_deg"] = float(el)
            cam["azimuth_deg"] = float(az)
            cam["orbit_index"] = len(cams)
            cams.append(cam)
    return cams


def load_ply_gaussians(path) -> dict:
    """Read a standard 3DGS PLY via `read_3dgs_ply` into `render_scene`-ready float32 arrays.

    Returns exactly `{means, scales, quats, colors, opacities}` with `scales = exp(log_scales)`
    (linear, metres); every array is numpy float32 and can be passed straight to `torch.as_tensor`.
    """
    from gaussiandit.data.sources import read_3dgs_ply

    g, _rec = read_3dgs_ply(path)
    log_scales = np.asarray(g["log_scales"], dtype=np.float32).reshape(-1, 3)
    with np.errstate(over="ignore"):
        scales = np.exp(log_scales).astype(np.float32)
    return {
        "means": np.asarray(g["means"], dtype=np.float32).reshape(-1, 3),
        "scales": scales,
        "quats": np.asarray(g["quats"], dtype=np.float32).reshape(-1, 4),
        "colors": np.asarray(g["colors"], dtype=np.float32).reshape(-1, 3),
        "opacities": np.asarray(g["opacities"], dtype=np.float32).reshape(-1),
    }


def load_store_gaussians(store_dir) -> dict:
    """Load `store/<sid>/gaussians/*.npy` in the translated store frame (`means + meta["translation"]`).

    Same convention as `evaluate.source_gaussians` / `infer._source_gaussians`, but plain numpy
    float32 plus linear `scales = exp(log_scales)` (no torch device transfer).
    """
    d = Path(store_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    g = {
        k: np.load(d / "gaussians" / f"{k}.npy").astype(np.float32)
        for k in ("means", "log_scales", "quats", "colors", "opacities")
    }
    trans = meta.get("translation")
    if trans is not None:
        g["means"] = g["means"] + np.asarray(trans, dtype=np.float32).reshape(3)
    g["scales"] = np.exp(g.pop("log_scales")).astype(np.float32)
    g["opacities"] = g["opacities"].reshape(-1)
    return g


def _render_one(g, cam, device, max_scale, bg):
    """Call the active `render_scene` binding (module alias or patched `cameras.render_scene`)."""
    fn = render_scene
    if fn is _ORIGINAL_RENDER_SCENE and _cameras.render_scene is not _ORIGINAL_RENDER_SCENE:
        fn = _cameras.render_scene
    return fn(g, cam, device, max_scale=max_scale, bg=bg)


def render_orbit_images(objects, cams, device, max_scale=None, bg: float = 1.0) -> list[list]:
    """Render every (object, camera) cell: rows = objects, columns = cameras (raw PIL images).

    The title is NOT drawn here (see `render_orbit_sheet`); use the row lists for GIF frames.
    """
    objects = list(objects)
    cams = list(cams)
    if not objects:
        raise ValueError("render_orbit_images requires at least one (label, gaussians) object")
    if not cams:
        raise ValueError("render_orbit_images requires at least one camera")
    return [
        [_render_one(g, cam, device, max_scale=max_scale, bg=bg) for cam in cams]
        for _label, g in objects
    ]


def _cell_title(label, cam, index: int) -> str:
    fid = cam.get("frame_id") if isinstance(cam, dict) else None
    return f"{label} | {fid}" if fid not in (None, "") else f"{label} | view{index}"


def _annotate_image(img, title: str, pad: int = 4):
    """Draw a readable top-left title (white plate + black text) on a copy of `img`."""
    from PIL import Image, ImageDraw

    out = img.convert("RGB").copy() if hasattr(img, "convert") else Image.fromarray(np.asarray(img)).convert("RGB")
    draw = ImageDraw.Draw(out)
    font = None
    try:
        from PIL import ImageFont

        font = ImageFont.load_default(size=14)
    except Exception:
        font = None
    try:
        bbox = draw.textbbox((pad, pad), title, font=font)
    except Exception:
        bbox = (pad, pad, pad + 7 * len(title), pad + 16)
    x0, y0 = max(0, int(bbox[0]) - 2), max(0, int(bbox[1]) - 2)
    x1, y1 = min(out.width, int(bbox[2]) + 2), min(out.height, int(bbox[3]) + 2)
    if x1 > x0 and y1 > y0:
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(255, 255, 255))
    draw.text((pad, pad), title, fill=(0, 0, 0), font=font)
    return out


def _compose_grid(rows, gap: int = 0):
    """Compose equal-or-varying size PIL images into a row-major contact sheet (white background)."""
    from PIL import Image

    if not rows or not rows[0]:
        raise ValueError("cannot compose an empty contact sheet")
    ncols = len(rows[0])
    if any(len(row) != ncols for row in rows):
        raise ValueError("contact sheet rows must all have the same number of cells")
    widths = [max(row[c].width for row in rows) for c in range(ncols)]
    heights = [max(im.height for im in row) for row in rows]
    total_w = sum(widths) + gap * (ncols - 1)
    total_h = sum(heights) + gap * (len(rows) - 1)
    sheet = Image.new("RGB", (max(1, total_w), max(1, total_h)), (255, 255, 255))
    y = 0
    for r, row in enumerate(rows):
        x = 0
        for c, im in enumerate(row):
            sheet.paste(im.convert("RGB"), (x, y))
            x += widths[c] + gap
        y += heights[r] + gap
    return sheet


def _titled_grid(labels, cams, rows):
    """Annotate every rendered cell with `label | frame_id`; keep row-major layout."""
    out = []
    for label, row in zip(labels, rows):
        out.append([_annotate_image(im, _cell_title(label, cam, i)) for i, (im, cam) in enumerate(zip(row, cams))])
    return out


def render_orbit_sheet(objects, cams, device, max_scale=None, bg: float = 1.0):
    """Render and return one contact sheet: rows = objects, columns = cameras.

    Every cell is `cameras.render_scene(...)` with the top-left title `"<object label> | <frame_id>"`.
    With uniform camera sizes the sheet is exactly `len(cams) * width` by `len(objects) * height`.
    """
    objects = list(objects)
    cams = list(cams)
    raw_rows = render_orbit_images(objects, cams, device, max_scale=max_scale, bg=bg)
    titled = _titled_grid([label for label, _g in objects], cams, raw_rows)
    return _compose_grid(titled, gap=0)


def _safe_stem(label) -> str:
    """Turn an arbitrary object label into a Windows-safe filename stem."""
    s = _UNSAFE_FILENAME.sub("_", str(label)).strip().rstrip(". ")
    if not s:
        return "object"
    if s.split(".")[0].upper() in _RESERVED_STEMS:
        s = "_" + s
    return s


def _unique_labels(raw_labels) -> list[str]:
    """Make labels unique (second duplicate gets `_2`, ...) so summary maps and files are unambiguous."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in raw_labels:
        base = str(raw)
        cand, k = base, 2
        while cand in seen:
            cand = f"{base}_{k}"
            k += 1
        seen.add(cand)
        out.append(cand)
    return out


def _unique_stems(stems) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in stems:
        cand, k = raw, 2
        while cand in seen:
            cand = f"{raw}_{k}"
            k += 1
        seen.add(cand)
        out.append(cand)
    return out


def _store_dirs(store_root: Path) -> list[Path]:
    """Sorted scene directories under `out/store` (prefer ones carrying meta.json)."""
    dirs = sorted((p for p in store_root.iterdir() if p.is_dir()), key=lambda p: p.name)
    with_meta = [p for p in dirs if (p / "meta.json").is_file()]
    return with_meta or dirs


def _load_source(out, scene):
    """Resolve `--out`/`--scene` and load the source store Gaussians.

    Returns `(info, warnings)` where info is None (with a human-readable warning) when no source
    can be resolved; `scene` may be a source_id, a numeric index into sorted `out/store/*`, or
    None (defaults to index 0). A corrupt store that exists but fails to load is a SystemExit.
    """
    warnings: list[str] = []
    if out in (None, ""):
        if scene not in (None, ""):
            warnings.append(f"--scene {scene!r} ignored because --out was not supplied")
        return None, warnings
    store_root = Path(out) / "store"
    if not store_root.is_dir():
        warnings.append(f"--out has no store directory: {store_root}")
        return None, warnings
    dirs = _store_dirs(store_root)
    if not dirs:
        warnings.append(f"no scene stores found under {store_root}")
        return None, warnings
    raw = "0" if scene is None or str(scene).strip() == "" else str(scene).strip()
    if _INT_RE.fullmatch(raw):
        idx = int(raw)
        if idx < 0:
            idx += len(dirs)
        if idx < 0 or idx >= len(dirs):
            warnings.append(f"scene index {raw} is out of range for {len(dirs)} store(s) under {store_root}")
            return None, warnings
        d = dirs[idx]
        sid = d.name
    else:
        d = store_root / raw
        sid = raw
        if not (d / "meta.json").is_file():
            found = None
            for cand in dirs:
                try:
                    meta = json.loads((cand / "meta.json").read_text(encoding="utf-8"))
                except Exception:
                    continue
                if str(meta.get("source_id")) == raw:
                    found = cand
                    break
            if found is None:
                warnings.append(f"scene {raw!r} not found under {store_root}")
                return None, warnings
            d = found
    try:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        g = load_store_gaussians(d)
    except Exception as exc:
        raise SystemExit(f"orbit: failed to load store scene {d}: {exc}") from exc
    if not sid:
        sid = d.name
    return {"sid": str(meta.get("source_id") or sid), "store_dir": d, "meta": meta, "g": g}, warnings


def _parse_ply_entry(entry) -> tuple[str, str]:
    """Parse one `--ply` value: `LABEL=PATH` or a bare `PATH` (label = file stem)."""
    text = str(entry)
    if "=" in text:
        label, path = text.split("=", 1)
        label, path = label.strip(), path.strip()
        if not label or not path:
            raise SystemExit(f"orbit: invalid --ply value {entry!r}; expected LABEL=PATH or PATH")
        return label, path
    path = text.strip()
    if not path:
        raise SystemExit(f"orbit: invalid --ply value {entry!r}; expected LABEL=PATH or PATH")
    return (Path(path).stem or "object"), path


def _badge_frame(img, index: int, total: int):
    """Copy a GIF frame and draw a bottom-right `i/N` counter.

    Pillow coalesces identical consecutive GIF frames into one; the counter keeps every camera
    a distinct frame even when two mocked / identical renders would otherwise collapse.
    """
    from PIL import ImageDraw

    frame = img.convert("RGB").copy()
    if total <= 1:
        return frame
    draw = ImageDraw.Draw(frame)
    font = None
    try:
        from PIL import ImageFont

        font = ImageFont.load_default(size=14)
    except Exception:
        font = None
    text = f"{index + 1}/{total}"
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
    except Exception:
        bbox = (0, 0, 7 * len(text), 16)
    tw, th = int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
    pad = 3
    bx = max(0, frame.width - tw - 2 * pad)
    by = max(0, frame.height - th - 2 * pad)
    draw.rectangle(
        [max(0, bx - pad), max(0, by - pad), min(frame.width - 1, bx + tw + pad), min(frame.height - 1, by + th + pad)],
        fill=(255, 255, 255),
    )
    draw.text((bx - int(bbox[0]), by - int(bbox[1])), text, fill=(0, 0, 0), font=font)
    return frame


def _save_gif(path: Path, frames, duration_ms: int = 120) -> None:
    """Write an animated GIF (separate seam so tests can force a failure without crashing orbit)."""
    if not frames:
        raise ValueError("no frames to write to GIF")
    path.parent.mkdir(parents=True, exist_ok=True)
    badged = [_badge_frame(im, i, len(frames)) for i, im in enumerate(frames)]
    badged[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=badged[1:],
        duration=int(duration_ms),
        loop=0,
    )


def orbit(a) -> dict:
    """Entry point for `python -m uni3d.gaussian orbit --save DIR ...` (see `__main__.py`)."""
    save_arg = getattr(a, "save", None)
    if not save_arg:
        raise SystemExit("orbit: --save is required")
    save_dir = Path(save_arg).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    n_views = int(getattr(a, "views", 8) if getattr(a, "views", 8) is not None else 8)
    elevs = _normalize_elevations(getattr(a, "elevations", None))
    width = int(getattr(a, "width", 480) if getattr(a, "width", 480) is not None else 480)
    height = int(getattr(a, "height", 360) if getattr(a, "height", 360) is not None else 360)
    fov = float(getattr(a, "fov", 55.0) if getattr(a, "fov", 55.0) is not None else 55.0)
    dist = getattr(a, "dist", None)
    dist = None if dist is None else float(dist)
    max_scale = getattr(a, "max_scale", None)
    max_scale = None if max_scale is None else float(max_scale)
    want_gif = bool(getattr(a, "gif", False))
    if n_views < 1:
        raise SystemExit(f"orbit: --views must be >= 1, got {n_views}")
    if not elevs:
        raise SystemExit("orbit: --elevations must contain at least one angle")

    out_arg = getattr(a, "out", None)
    scene_arg = getattr(a, "scene", None)
    source, warnings = _load_source(out_arg, scene_arg)

    raw_objects: list[tuple[str, dict]] = []
    kinds: list[str] = []
    paths: list[str] = []
    if source is not None:
        raw_objects.append(("source", source["g"]))
        kinds.append("source")
        paths.append(str(source["store_dir"]))
    ply_entries = getattr(a, "ply", None) or []
    if isinstance(ply_entries, str):
        ply_entries = [ply_entries]
    for entry in ply_entries:
        label, path = _parse_ply_entry(entry)
        p = Path(path)
        if not p.is_file():
            raise SystemExit(f"orbit: PLY file not found: {p}")
        try:
            g = load_ply_gaussians(p)
        except Exception as exc:
            raise SystemExit(f"orbit: failed to load PLY {p}: {exc}") from exc
        raw_objects.append((label, g))
        kinds.append("ply")
        paths.append(str(p))

    for w in warnings:
        print(f"orbit: warning: {w}", file=sys.stderr, flush=True)
    if not raw_objects:
        raise SystemExit("orbit: no objects to render (pass --out/--scene and/or --ply)")

    labels = _unique_labels([lab for lab, _g in raw_objects])
    objects = [(labels[i], raw_objects[i][1]) for i in range(len(raw_objects))]
    stems = _unique_stems([_safe_stem(label) for label in labels])

    means_for_cams = source["g"]["means"] if source is not None else objects[0][1]["means"]
    target = _robust_target(means_for_cams)
    cams = orbit_cameras(
        means_for_cams,
        n_views=n_views,
        elevations=elevs,
        width=width,
        height=height,
        fov_deg=fov,
        dist=dist,
        target=target,
    )

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_rows = render_orbit_images(objects, cams, device, max_scale=max_scale, bg=1.0)
    titled = _titled_grid(labels, cams, raw_rows)

    files: list[str] = []
    sheets: list[str] = []
    jpg_paths: list[str] = []
    for r, label in enumerate(labels):
        jpg = save_dir / f"{stems[r]}_orbit.jpg"
        _compose_grid([titled[r]], gap=0).save(jpg, format="JPEG", quality=92)
        jpg_paths.append(str(jpg))
        sheets.append(str(jpg))
        files.append(str(jpg))
    if len(objects) > 1:
        combined = save_dir / "orbit_all.jpg"
        _compose_grid(titled, gap=0).save(combined, format="JPEG", quality=92)
        sheets.append(str(combined))
        files.append(str(combined))

    gif_paths: list[str | None] = [None] * len(objects)
    skipped: list[dict] = []
    if want_gif:
        for r, label in enumerate(labels):
            gif = save_dir / f"{stems[r]}_orbit.gif"
            try:
                _save_gif(gif, titled[r])
            except Exception as exc:
                skipped.append(
                    {"label": label, "kind": "gif", "path": str(gif), "error": f"{type(exc).__name__}: {exc}"}
                )
                try:
                    gif.unlink(missing_ok=True)
                except OSError:
                    pass
                print(f"orbit: warning: GIF skipped for {label!r}: {exc}", file=sys.stderr, flush=True)
                continue
            gif_paths[r] = str(gif)
            files.append(str(gif))

    object_entries: list[dict] = []
    n_by_label: dict[str, int] = {}
    for r, label in enumerate(labels):
        n_g = int(np.asarray(objects[r][1]["means"]).shape[0])
        n_by_label[label] = n_g
        entry = {
            "label": label,
            "kind": kinds[r],
            "path": paths[r],
            "n_gaussians": n_g,
            "orbit_jpg": jpg_paths[r],
            "orbit_gif": gif_paths[r],
        }
        if kinds[r] == "source":
            entry["sid"] = source["sid"]
        object_entries.append(entry)

    c2w0 = np.asarray(cams[0]["c2w"], dtype=np.float64)
    cam_distance = float(np.linalg.norm(c2w0[:3, 3] - target))
    summary = {
        "command": "orbit",
        "save": str(save_dir),
        "out": str(Path(out_arg)) if out_arg not in (None, "") else None,
        "scene": source["sid"] if source is not None else None,
        "objects": object_entries,
        "object_labels": labels,
        "n_gaussians": int(sum(n_by_label.values())),
        "n_gaussians_by_label": n_by_label,
        "total_gaussians": int(sum(n_by_label.values())),
        "views": n_views,
        "elevations": elevs,
        "n_cameras": len(cams),
        "frame_ids": [str(cam.get("frame_id", "")) for cam in cams],
        "width": width,
        "height": height,
        "fov": fov,
        "dist": dist,
        "camera_distance": cam_distance,
        "max_scale": max_scale,
        "target": [float(x) for x in target.reshape(3)],
        "gif": want_gif,
        "files": files,
        "sheets": sheets,
        "skipped": skipped,
        "warnings": warnings,
    }
    summary_path = save_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"ORBIT OK {save_dir}", flush=True)
    return summary

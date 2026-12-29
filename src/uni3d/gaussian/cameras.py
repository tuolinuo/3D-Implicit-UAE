"""Camera loading, coordinate-frame similarity transforms, rendering, and RGB diagnostics.

Supports:
  1. V4 captured cameras (`subsets/mv8/*.jsonl`, `subsets/mv16/*.jsonl`) mapped into the
     GaussianDiT store frame via the exact similarity transform `x' = s * R @ x + t (+ meta["translation"])`.
  2. Official GaussianDiT cached cameras (`assets/view_cache/{test,val,train}/<sid>.json`).
  3. Auto-framed synthetic overview/orbit cameras parameterized by `DOMAIN_RENDER_PRESETS`.
  4. Quantitative RGB / PSNR / yellow-bias diagnostics (`compute_image_metrics`).

GPU-only rasterization (`gsplat`) and `PIL` are lazy-imported so CPU unit tests run without CUDA.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .common import GDIT, SPLITS

# (synthetic_camera_distance_m, max_gaussian_scale_cut_m)
DOMAIN_RENDER_PRESETS: dict[str, tuple[float, float]] = {
    "indoor": (6.0, 1000.0),
    "rubble": (20.0, 1000.0),
    "whu_omvs": (60.0, 50.0),
    "sciart": (120.0, 100.0),
    "matrixcity": (500.0, 400.0),
}


def _slug(text: Any) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "item"


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenCV world-to-camera (w2c) 4x4 matrix (+X right, +Y down, +Z forward)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    fnorm = float(np.linalg.norm(forward))
    if fnorm < 1e-12:
        forward = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        forward = forward / fnorm
    up_vec = np.asarray(up, dtype=np.float64)
    if abs(float(np.dot(forward, up_vec))) > 0.999 * float(np.linalg.norm(up_vec)):
        up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, up_vec)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    down = np.cross(forward, right)
    view = np.eye(4, dtype=np.float64)
    view[:3, :3] = np.stack([right, down, forward], axis=0)
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def transform_of(manifest: dict) -> tuple[float, np.ndarray, np.ndarray]:
    """Extract V4 3DGS similarity transform `x_metric = s * R @ x_raw + t` (metres, z-up).

    Matches `uni3d.gaussian.data.transform_of` bit-for-bit:
      - `s = float(manifest.get("meters_per_unit", 1.0))`
      - `R = frame["rotation"]`, `t = frame["translation_m"]`
      - If `frame["axes"][2] == "down"`, left-multiplies by `F = diag([1, -1, -1])`.
        Note `det(F) = +1` (180-deg rotation about +X), preserving right-handed SO(3).
    """
    s = float(manifest.get("meters_per_unit", 1.0))
    frame = manifest.get("grid", {}).get("frame")
    R = np.array(frame["rotation"], dtype=np.float64) if frame and "rotation" in frame else np.eye(3, dtype=np.float64)
    t = np.array(frame["translation_m"], dtype=np.float64) if frame and "translation_m" in frame else np.zeros(3, dtype=np.float64)
    if frame and len(frame.get("axes", ())) >= 3 and frame["axes"][2] == "down":
        F = np.diag([1.0, -1.0, -1.0])
        R = F @ R
        t = F @ t
    return s, R, t


def transform_c2w_to_store(
    c2w,
    s: float = 1.0,
    R=None,
    t=None,
    meta_translation=None,
) -> np.ndarray:
    """Transform V4 OpenCV camera-to-world pose(s) into the GaussianDiT store frame.

    Mathematical alignment proof:
      1. Raw 3DGS point `p` is mapped to metric z-up world by `data.py`:
             p_metric = s * R @ p + t
      2. `build_store` writes `p_metric` to `store/<sid>/gaussians/means.npy` and records
         `meta["translation"]` (`T_meta`). Both `SourceStore.gather()`, `decode_tokens()`,
         `reconstruct_source()`, and `evaluate.source_gaussians()` add `+ T_meta`, so all
         evaluated Gaussians live in the translated store frame:
             p_store = p_metric + T_meta = s * R @ p + t + T_meta
      3. For an OpenCV c2w matrix `C = [[R_c, o_c], [0, 1]]` (`det(R_c) = +1`), setting:
             R_c' = R @ R_c
             o_c' = s * (R @ o_c) + t (+ T_meta if meta_translation is provided)
         yields a valid rigid SE(3) pose (`R_c'^T R_c' = I`, `det(R_c') = det(R)det(R_c) = +1`)
         whose camera-frame coordinates for `p_store` satisfy:
             p_cam' = R_c'^T (p_store - o_c')
                    = R_c^T R^T (s * R @ (p - o_c))
                    = s * R_c^T (p - o_c)
                    = s * p_cam
         Hence homogeneous perspective division `K @ p_cam'` cancels `s > 0`, producing
         the EXACT same pixel coordinates `(u, v)` and positive depth `z_cam' = s * z_cam`.

    Args:
        c2w: Array-like `(4, 4)` or `(..., 4, 4)` OpenCV camera-to-world matrix.
        s: Positive uniform scale (`meters_per_unit`).
        R: `(3, 3)` proper orthogonal rotation matrix (`det(R) == +1`), default `I_3`.
        t: `(3,)` translation in metres, default `0`.
        meta_translation: Optional `(3,)` `meta["translation"]` vector from `store/<sid>/meta.json`.
            Pass `meta["translation"]` when rendering Gaussians in the translated store frame
            (`source_gaussians`, `decode_tokens`, `reconstruct_source`); pass `None` when
            rendering untranslated metric-world coordinates (`means.npy` without `+ meta["translation"]`).

    Returns:
        `np.ndarray` of shape matching `c2w` (`dtype=float64`) representing transformed `c2w`.
    """
    c2w_arr = np.asarray(c2w, dtype=np.float64)
    if c2w_arr.ndim < 2 or c2w_arr.shape[-2:] != (4, 4):
        raise ValueError(f"c2w must have shape (..., 4, 4), got {c2w_arr.shape}")
    s_val = float(s)
    if not np.isfinite(s_val) or s_val <= 0.0:
        raise ValueError(f"Scale s must be finite and > 0, got {s}")

    R_mat = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64)
    if R_mat.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {R_mat.shape}")
    t_vec = np.zeros(3, dtype=np.float64) if t is None else np.asarray(t, dtype=np.float64).reshape(3)
    if meta_translation is not None:
        t_vec = t_vec + np.asarray(meta_translation, dtype=np.float64).reshape(3)

    out = np.zeros_like(c2w_arr, dtype=np.float64)
    out[..., :3, :3] = np.einsum("ij,...jk->...ik", R_mat, c2w_arr[..., :3, :3])
    out[..., :3, 3] = s_val * np.einsum("ij,...j->...i", R_mat, c2w_arr[..., :3, 3]) + t_vec
    out[..., 3, 3] = 1.0
    return out


def project_points(points, pose_4x4, K, *, is_c2w: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points `[N, 3]` into OpenCV pixel coordinates `uv [N, 2]` and depths `z [N]`."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    mat = np.asarray(pose_4x4, dtype=np.float64)
    w2c = np.linalg.inv(mat) if is_c2w else mat
    K_mat = np.asarray(K, dtype=np.float64)
    cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    safe_z = np.where(np.abs(z) > 1e-12, z, 1e-12)
    pix = (cam / safe_z[:, None]) @ K_mat.T
    return pix[:, :2], z


def _manifest_file(v4_root: Path, views: int, split: str) -> Path | None:
    nested = v4_root / "subsets" / f"mv{views}" / f"{split}.jsonl"
    if nested.is_file():
        return nested
    flat = v4_root / "subsets" / f"mv{views}_{split}.jsonl"
    if flat.is_file():
        return flat
    return None


def _resolve_store_and_records(store_dir: str | Path | None, sid: str) -> tuple[Path | None, list[Path]]:
    """Locate `<scene_store_dir>` (containing `meta.json`) and candidate `splits/records.jsonl` files."""
    if store_dir is None:
        return None, []
    p = Path(store_dir)
    scene_store = None
    candidates_records: list[Path] = []
    if (p / "meta.json").is_file():
        scene_store = p
        candidates_records.extend([
            p.parent.parent / "splits" / "records.jsonl",
            p.parent / "splits" / "records.jsonl",
        ])
    elif (p / sid / "meta.json").is_file():
        scene_store = p / sid
        candidates_records.extend([
            p.parent / "splits" / "records.jsonl",
            p / "splits" / "records.jsonl",
        ])
    elif (p / "store" / sid / "meta.json").is_file():
        scene_store = p / "store" / sid
        candidates_records.append(p / "splits" / "records.jsonl")
    else:
        candidates_records.extend([
            p / "splits" / "records.jsonl",
            p.parent / "splits" / "records.jsonl",
            p.parent.parent / "splits" / "records.jsonl",
        ])
    return scene_store, [c for c in candidates_records if c.is_file()]


def _resolve_scene_identity(
    v4_root: Path,
    sid_or_gs_key: str,
    record_files: list[Path],
    scene_store: Path | None,
) -> dict[str, Any]:
    """Resolve `gs_key`, `dataset`, `tile`, `model`, and `meta_translation` for a scene."""
    info: dict[str, Any] = {
        "sid": sid_or_gs_key,
        "gs_key": sid_or_gs_key if "/" in sid_or_gs_key else None,
        "dataset": sid_or_gs_key.split("/")[0] if "/" in sid_or_gs_key else None,
        "tile": None,
        "model": None,
        "meta_translation": None,
    }

    if scene_store is not None and (scene_store / "meta.json").is_file():
        meta = json.loads((scene_store / "meta.json").read_text(encoding="utf-8"))
        if "translation" in meta:
            info["meta_translation"] = np.asarray(meta["translation"], dtype=np.float64)
        if not info["dataset"] and meta.get("domain"):
            info["dataset"] = str(meta["domain"])

    # 1. Check splits/records.jsonl (written by data.py, includes disambiguated sciart sids)
    for rec_file in record_files:
        with open(rec_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("sid") == sid_or_gs_key or rec.get("gs_key") == sid_or_gs_key:
                    info["gs_key"] = rec.get("gs_key") or info["gs_key"]
                    info["dataset"] = rec.get("dataset") or (
                        rec["gs_key"].split("/")[0] if rec.get("gs_key") else info["dataset"]
                    )
                    info["tile"] = rec.get("tile") or info["tile"]
                    info["model"] = rec.get("model") or info["model"]
                    break
        if info["model"] is not None:
            break

    # 2. Check V4 subsets/3dgs/index.jsonl if model or gs_key is still unresolved
    index_jsonl = v4_root / "subsets" / "3dgs" / "index.jsonl"
    if (info["model"] is None or info["gs_key"] is None) and index_jsonl.is_file():
        base_slug = sid_or_gs_key.split("__", 1)[0]
        suffix_slug = sid_or_gs_key.split("__", 1)[1] if "__" in sid_or_gs_key else None
        matches = []
        with open(index_jsonl, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                gk = row.get("gs_key", "")
                if gk == sid_or_gs_key or gk == info["gs_key"] or _slug(gk) == sid_or_gs_key or _slug(gk) == base_slug:
                    matches.append(row)
        if matches:
            chosen = matches[0]
            if suffix_slug:
                for row in matches:
                    if _slug(row.get("model", "")) == suffix_slug or suffix_slug.startswith(_slug(row.get("model", ""))):
                        chosen = row
                        break
            info["gs_key"] = info["gs_key"] or chosen.get("gs_key")
            info["dataset"] = info["dataset"] or (chosen["gs_key"].split("/")[0] if chosen.get("gs_key") else None)
            info["tile"] = info["tile"] or chosen.get("tile")
            info["model"] = info["model"] or chosen.get("model")

    if not info["dataset"] and info["gs_key"] and "/" in info["gs_key"]:
        info["dataset"] = info["gs_key"].split("/")[0]
    if not info["dataset"]:
        for dom in ("whu_omvs", "matrixcity", "rubble", "sciart"):
            if sid_or_gs_key.startswith(dom + "_") or sid_or_gs_key.startswith(dom + "/"):
                info["dataset"] = dom
                break
    return info


def _resolve_image_path(v4_root: Path, rel_path: str | None) -> Path | None:
    if not rel_path:
        return None
    p = Path(rel_path)
    if p.parts[:2] == ("data", "nvs_dataset_v3"):
        p = p.relative_to("data/nvs_dataset_v3")
    if ".." in p.parts:
        return None
    full = p if p.is_absolute() else (v4_root / p)
    return full if full.is_file() else None


def _infer_view_size(view: dict, row: dict, K: np.ndarray, image_path: Path | None) -> tuple[int, int]:
    if "width" in view and "height" in view:
        return int(view["width"]), int(view["height"])
    if "width" in row and "height" in row:
        return int(row["width"]), int(row["height"])
    if image_path is not None and image_path.is_file():
        try:
            from PIL import Image

            with Image.open(image_path) as im:
                return int(im.width), int(im.height)
        except Exception:
            pass
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if 240.0 <= cx <= 272.0 and 240.0 <= cy <= 272.0:
        return 512, 512
    if cx > 0 and cy > 0:
        return int(round((cx + 0.5) * 2)) if cx % 1.0 == 0.5 else int(round(cx * 2)), (
            int(round((cy + 0.5) * 2)) if cy % 1.0 == 0.5 else int(round(cy * 2))
        )
    return 512, 512


def _frustum_hit_ratio(
    sample_pts_store: np.ndarray,
    raw_c2ws: list[np.ndarray],
    Ks: list[np.ndarray],
    sizes: list[tuple[int, int]],
    s: float,
    R: np.ndarray,
    t: np.ndarray,
    meta_translation: np.ndarray | None,
) -> float:
    if len(sample_pts_store) == 0 or not raw_c2ws:
        return 0.0
    ratios = []
    for c2w_raw, K, (w, h) in zip(raw_c2ws[:4], Ks[:4], sizes[:4]):
        c2w_st = transform_c2w_to_store(c2w_raw, s=s, R=R, t=t, meta_translation=meta_translation)
        uv, z = project_points(sample_pts_store, c2w_st, K, is_c2w=True)
        hit = (z > 0.01) & (uv[:, 0] >= 0.0) & (uv[:, 0] < float(w)) & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(h))
        ratios.append(float(hit.mean()))
    return float(np.mean(ratios))


def load_v4_cameras(
    v4_root: str | Path,
    sid_or_gs_key: str,
    store_dir: str | Path | None = None,
    max_views: int = 4,
) -> list[dict]:
    """Load real captured V4 cameras for `sid_or_gs_key`, transformed into store frame.

    Searches `subsets/mv8/{test,val,train}.jsonl` and `subsets/mv16/{test,val,train}.jsonl`,
    resolving disambiguated `sciart` scene IDs via `splits/records.jsonl` when present,
    similarity parameters `(s, R, t)` via `subsets/3dgs/<model>/manifest.json`, and
    centering offset `meta["translation"]` via `store/<sid>/meta.json`.
    """
    root = Path(v4_root)
    if not root.is_dir() or max_views <= 0:
        return []

    scene_store, record_files = _resolve_store_and_records(store_dir, sid_or_gs_key)
    ident = _resolve_scene_identity(root, sid_or_gs_key, record_files, scene_store)
    gs_key = ident["gs_key"]
    dataset = ident["dataset"]
    tile_name = str(ident["tile"]).split("/")[-1] if ident["tile"] else None
    base_slug = _slug(gs_key) if gs_key else sid_or_gs_key.split("__", 1)[0]
    meta_translation = ident["meta_translation"]

    # Load 3DGS model manifest similarity transform (s, R, t)
    s, R, t = 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    z_down = False
    if ident["model"]:
        manifest_json = root / "subsets" / "3dgs" / ident["model"] / "manifest.json"
        if manifest_json.is_file():
            manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
            s, R, t = transform_of(manifest)
            frame = manifest.get("grid", {}).get("frame")
            z_down = bool(frame and len(frame.get("axes", ())) >= 3 and frame["axes"][2] == "down")

    # Search V4 mv8 and mv16 manifests in priority order: test -> val -> train
    collected: list[tuple[str, dict, dict]] = []
    seen_keys: set[tuple] = set()
    for split in ("test", "val", "train"):
        for n_views in (8, 16):
            mf = _manifest_file(root, n_views, split)
            if mf is None:
                continue
            with open(mf, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    row_ds = row.get("dataset") or row.get("scene", "")
                    if str(row_ds).startswith("whu_area"):
                        row_ds = "whu_omvs"
                    if dataset and row_ds and row_ds != dataset:
                        continue
                    row_gk = row.get("gs_key")
                    row_tile = str(row.get("tile", "")).split("/")[-1] if row.get("tile") is not None else ""
                    matched = False
                    if gs_key and row_gk == gs_key:
                        matched = True
                    elif row_gk and _slug(row_gk) == base_slug:
                        matched = True
                    elif tile_name and row_tile == tile_name:
                        matched = True
                    elif not gs_key and not tile_name and row_tile and base_slug.endswith(_slug(row_tile)):
                        matched = True
                    if not matched:
                        continue
                    for idx, v in enumerate(row.get("views", [])):
                        dedup_id = (split, v.get("camera"), v.get("frame"), v.get("image", idx))
                        if dedup_id in seen_keys:
                            continue
                        seen_keys.add(dedup_id)
                        collected.append((split, row, v))
        if collected:
            break

    if not collected:
        return []

    # Prioritize views whose RGB image file exists on disk, then spread evenly up to max_views
    with_img = [item for item in collected if _resolve_image_path(root, item[2].get("image")) is not None]
    pool = with_img if with_img else collected
    if len(pool) > max_views:
        indices = np.linspace(0, len(pool) - 1, num=max_views, dtype=int).tolist()
        selected = [pool[i] for i in indices]
    else:
        selected = pool[:max_views]

    raw_c2ws = [np.asarray(v["c2w"], dtype=np.float64) for _, _, v in selected]
    Ks = [np.asarray(v["K"], dtype=np.float64) for _, _, v in selected]
    img_paths = [_resolve_image_path(root, v.get("image")) for _, _, v in selected]
    sizes = [_infer_view_size(v, r, K, ip) for (_, r, v), K, ip in zip(selected, Ks, img_paths)]

    # Primary transform is the exact 3DGS manifest similarity transform (s, R, t) + meta_translation.
    # If stored Gaussians are available on disk and 0% fall in frustum under (s, R, t) (which happens
    # if an mv8 manifest had already converted c2w to metric/z-up), check canonical metric candidates.
    chosen_s, chosen_R, chosen_t = s, R, t
    means_npy = scene_store / "gaussians" / "means.npy" if scene_store is not None else None
    if means_npy is not None and means_npy.is_file():
        raw_means = np.load(means_npy, mmap_mode="r")
        if len(raw_means) > 0:
            step = max(1, len(raw_means) // 2048)
            pts = np.asarray(raw_means[::step], dtype=np.float64)
            if meta_translation is not None:
                pts = pts + meta_translation
            primary_hit = _frustum_hit_ratio(pts, raw_c2ws, Ks, sizes, s, R, t, meta_translation)
            if primary_hit <= 1e-4:
                candidates = [
                    (1.0, R, t),
                    (1.0, np.diag([1.0, -1.0, -1.0]) if z_down else np.eye(3), np.zeros(3)),
                    (1.0, np.eye(3), np.zeros(3)),
                ]
                best_hit = primary_hit
                for cs, cR, ct in candidates:
                    h_ratio = _frustum_hit_ratio(pts, raw_c2ws, Ks, sizes, cs, cR, ct, meta_translation)
                    if h_ratio > best_hit + 1e-3:
                        best_hit = h_ratio
                        chosen_s, chosen_R, chosen_t = cs, cR, ct

    cameras: list[dict] = []
    for idx, ((split, _row, view), c2w_raw, K, ip, (width, height)) in enumerate(
        zip(selected, raw_c2ws, Ks, img_paths, sizes)
    ):
        c2w_store = transform_c2w_to_store(
            c2w_raw,
            s=chosen_s,
            R=chosen_R,
            t=chosen_t,
            meta_translation=meta_translation,
        )
        w2c_store = np.linalg.inv(c2w_store)
        cameras.append(
            dict(
                viewmat=w2c_store.astype(np.float32),
                c2w=c2w_store.astype(np.float32),
                K=K.astype(np.float32),
                width=int(width),
                height=int(height),
                image_path=ip,
                source_split=split,
                frame_id=view.get("frame", view.get("camera", idx)),
            )
        )
    return cameras


def load_official_cameras(
    sid: str,
    gdit_root: str | Path | None = None,
    max_views: int = 4,
) -> list[dict]:
    """Load official cached interior/overview cameras from `assets/view_cache/{test,val,train}/<sid>.json`."""
    if max_views <= 0 or not sid:
        return []
    root = Path(gdit_root) if gdit_root is not None else GDIT
    cache_root = root / "assets" / "view_cache"
    if not cache_root.is_dir():
        return []

    for split in ("test", "val", "train"):
        f = cache_root / split / f"{sid}.json"
        if not f.is_file():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        viewmats = data.get("viewmats", [])
        if not viewmats:
            return []
        width = int(data.get("width", 384))
        height = int(data.get("height", 288))
        fovs = data.get("fov", [90.0] * len(viewmats))
        kinds = data.get("kinds", ["interior"] * len(viewmats))
        cams: list[dict] = []
        for idx, vm_raw in enumerate(viewmats[:max_views]):
            w2c = np.asarray(vm_raw, dtype=np.float64)
            c2w = np.linalg.inv(w2c)
            fov_x = float(fovs[idx] if idx < len(fovs) else fovs[-1])
            fx = (width / 2.0) / np.tan(np.deg2rad(fov_x) / 2.0)
            K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            cams.append(
                dict(
                    viewmat=w2c.astype(np.float32),
                    c2w=c2w.astype(np.float32),
                    K=K,
                    width=width,
                    height=height,
                    image_path=None,
                    source_split=split,
                    frame_id=f"{kinds[idx] if idx < len(kinds) else 'view'}_{idx}",
                )
            )
        return cams
    return []


def build_synthetic_camera(
    means,
    *,
    target=None,
    dist: float | None = None,
    domain: str | None = None,
    width: int = 640,
    height: int = 480,
    fov_deg: float = 55.0,
    elevation_deg: float = 35.0,
    azimuth_deg: float = 45.0,
) -> dict:
    """Build an auto-framed synthetic camera dict compatible with `render_scene`."""
    arr = means.detach().cpu().numpy() if hasattr(means, "detach") else np.asarray(means, dtype=np.float64)
    if target is not None:
        tgt = np.asarray(target, dtype=np.float64).reshape(3)
    elif len(arr) > 0:
        lo = np.quantile(arr, 0.05, axis=0)
        hi = np.quantile(arr, 0.95, axis=0)
        tgt = 0.5 * (lo + hi)
    else:
        tgt = np.zeros(3, dtype=np.float64)

    if dist is not None:
        d = float(dist)
    elif domain and domain.lower() in DOMAIN_RENDER_PRESETS:
        d = DOMAIN_RENDER_PRESETS[domain.lower()][0]
    elif len(arr) > 0:
        lo = np.quantile(arr, 0.05, axis=0)
        hi = np.quantile(arr, 0.95, axis=0)
        d = float(np.clip(np.linalg.norm(hi - lo) * 0.9, 4.0, 500.0))
    else:
        d = 10.0

    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    eye = tgt + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    w2c = look_at(eye, tgt).astype(np.float32)
    c2w = np.linalg.inv(w2c).astype(np.float32)
    f = (width / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return dict(
        viewmat=w2c,
        c2w=c2w,
        K=K,
        width=int(width),
        height=int(height),
        image_path=None,
        source_split="synthetic",
        frame_id="synthetic_0",
    )


def render_scene(
    g: dict,
    camera_or_pose,
    device,
    box=None,
    max_scale: float | None = None,
    bg: float = 1.0,
):
    """Rasterize 3D Gaussians `g` from `camera_or_pose` into a `PIL.Image` (lazy-imports `gsplat` & `PIL`)."""
    import torch
    from gsplat import rasterization
    from PIL import Image

    dev = torch.device(device)
    means = torch.as_tensor(g["means"], dtype=torch.float32, device=dev)
    quats = torch.as_tensor(g["quats"], dtype=torch.float32, device=dev)
    if "scales" in g:
        scales = torch.as_tensor(g["scales"], dtype=torch.float32, device=dev)
    else:
        scales = torch.exp(torch.as_tensor(g["log_scales"], dtype=torch.float32, device=dev))
    colors = torch.as_tensor(g["colors"], dtype=torch.float32, device=dev)
    opacities = torch.as_tensor(g["opacities"], dtype=torch.float32, device=dev).reshape(-1)

    if isinstance(camera_or_pose, dict):
        if "viewmat" in camera_or_pose:
            w2c = np.asarray(camera_or_pose["viewmat"], dtype=np.float32)
        elif "w2c" in camera_or_pose:
            w2c = np.asarray(camera_or_pose["w2c"], dtype=np.float32)
        elif "c2w" in camera_or_pose:
            w2c = np.linalg.inv(np.asarray(camera_or_pose["c2w"], dtype=np.float64)).astype(np.float32)
        else:
            raise ValueError("Camera dict must contain 'viewmat', 'w2c', or 'c2w'")
        K_np = np.asarray(camera_or_pose["K"], dtype=np.float32)
        W = int(camera_or_pose.get("width", 640))
        H = int(camera_or_pose.get("height", 480))
    elif isinstance(camera_or_pose, (tuple, list)) and len(camera_or_pose) == 4:
        w2c_in, K_in, W_in, H_in = camera_or_pose
        w2c = np.asarray(w2c_in, dtype=np.float32)
        K_np = np.asarray(K_in, dtype=np.float32)
        W, H = int(W_in), int(H_in)
    else:
        w2c = np.asarray(camera_or_pose, dtype=np.float32)
        W, H = 640, 480
        f = (W / 2.0) / np.tan(np.radians(55.0) / 2.0)
        K_np = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    keep = torch.ones(len(means), dtype=torch.bool, device=dev)
    if box is not None and len(means) > 0:
        if len(box) == 2:
            lo = torch.as_tensor(box[0], dtype=torch.float32, device=dev)
            hi = torch.as_tensor(box[1], dtype=torch.float32, device=dev)
            dims = lo.numel()
            keep &= ((means[:, :dims] >= lo) & (means[:, :dims] <= hi)).all(dim=1)
        elif len(box) == 6:
            lo = torch.tensor(box[:3], dtype=torch.float32, device=dev)
            hi = torch.tensor(box[3:], dtype=torch.float32, device=dev)
            keep &= ((means >= lo) & (means <= hi)).all(dim=1)
        elif len(box) == 4:
            lo = torch.tensor(box[:2], dtype=torch.float32, device=dev)
            hi = torch.tensor(box[2:], dtype=torch.float32, device=dev)
            keep &= ((means[:, :2] >= lo) & (means[:, :2] <= hi)).all(dim=1)
    if max_scale is not None and len(means) > 0:
        keep &= scales.max(dim=1).values < float(max_scale)

    bg_val = float(bg)
    if int(keep.sum()) == 0:
        blank = np.full((H, W, 3), int(round(np.clip(bg_val, 0.0, 1.0) * 255.0)), dtype=np.uint8)
        return Image.fromarray(blank)

    V = torch.as_tensor(w2c, dtype=torch.float32, device=dev)
    K_t = torch.as_tensor(K_np, dtype=torch.float32, device=dev)
    rgb, alpha, _ = rasterization(
        means=means[keep],
        quats=torch.nn.functional.normalize(quats[keep], dim=1),
        scales=scales[keep],
        opacities=opacities[keep],
        colors=colors[keep],
        viewmats=V[None],
        Ks=K_t[None],
        width=W,
        height=H,
        near_plane=0.01,
        far_plane=4000.0,
    )
    img = rgb[0] + (1.0 - alpha[0]) * bg_val
    return Image.fromarray((img.clamp(0.0, 1.0).detach().cpu().numpy() * 255.0).round().astype(np.uint8))


def _to_float_rgb(img) -> np.ndarray:
    """Convert `np.ndarray` (`uint8` or `float` `[0, 1]`) or `PIL.Image` into `(H, W, 3)` `float64` in `[0, 1]`."""
    if hasattr(img, "convert") and hasattr(img, "size"):
        arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
        return np.clip(arr, 0.0, 1.0)
    arr = np.asarray(img)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D RGB image array (H, W, 3), got shape {arr.shape}")
    if arr.shape[-1] != 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected 3 RGB channels on last axis, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        out = arr.astype(np.float64) / 255.0
    else:
        out = arr.astype(np.float64)
        if out.size > 0 and float(np.nanmax(out)) > 1.0 + 1e-3:
            out = out / 255.0
    return np.clip(out, 0.0, 1.0)


def compute_image_metrics(pred_img, ref_img) -> dict[str, Any]:
    """Compute PSNR, L1, per-channel RGB mean shift `[dR, dG, dB]`, and `yellow_bias`.

    `yellow_bias = (dR + dG) / 2 - dB` measures warm yellow/amber shift relative to blue:
      - `> 0`: prediction is warmer / yellower than reference (e.g. indoor-prior VAE on outdoor grass/rubble)
      - `~ 0`: neutral color balance
      - `< 0`: prediction is cooler / bluer than reference
    """
    pred = _to_float_rgb(pred_img)
    ref = _to_float_rgb(ref_img)
    if pred.shape != ref.shape:
        from PIL import Image

        ref_uint8 = (ref * 255.0).round().astype(np.uint8)
        resized = Image.fromarray(ref_uint8).resize((pred.shape[1], pred.shape[0]), Image.Resampling.BILINEAR)
        ref = np.asarray(resized, dtype=np.float64) / 255.0

    diff = pred - ref
    mse = float(np.mean(np.square(diff)))
    psnr_db = float(-10.0 * np.log10(max(mse, 1e-10)))
    l1 = float(np.mean(np.abs(diff)))
    dr, dg, db = (float(x) for x in diff.mean(axis=(0, 1)))
    yellow_bias = float(0.5 * (dr + dg) - db)
    return dict(
        psnr_db=psnr_db,
        l1=l1,
        rgb_mean_shift=[dr, dg, db],
        yellow_bias=yellow_bias,
    )

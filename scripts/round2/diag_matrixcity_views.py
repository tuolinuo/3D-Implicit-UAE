#!/usr/bin/env python3
"""Diagnose matrixcity V4 camera alignment: render source 3DGS for EVERY v4 view and PSNR vs its own GT.

Usage (on a05, after activating the gd env):
    source ~/gd_env.sh
    cd ~/3D-Implicit-UAE
    export PYTHONPATH="$PWD/src:$HOME/GaussianDiT/src:$HOME/GaussianDiT"
    CUDA_VISIBLE_DEVICES=1 python scripts/round2/diag_matrixcity_views.py

Output: one line per candidate view: index, frame_id, source_vs_gt PSNR, K fx. If one view is clearly
better (e.g. >10 dB) the eval camera picker chose the wrong view; if all views are ~5 dB the
camera/K/frame transform (or image<->camera pairing) needs fixing.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from PIL import Image

import uni3d.gaussian.evaluate as E
from uni3d.gaussian.cameras import compute_image_metrics, load_v4_cameras, render_scene


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-root", default=os.environ.get("V4_ROOT", "/xmnt/mnt_nfs_qynas_v4/hongjiacheng/qylab_3dgs_data/nvs_dataset_v4"))
    ap.add_argument("--data", default=str(Path.home() / "gd/v4_matrixcity_proxytest"))
    ap.add_argument("--scenes", nargs="*", default=None, help="sid list; default = all v4_matrixcity test scenes")
    ap.add_argument("--max-views", type=int, default=32)
    ap.add_argument("--max-scale", type=float, default=400.0)
    args = ap.parse_args()

    data = Path(args.data)
    v4 = Path(args.v4_root)
    sid_file = data / "manifests/test.jsonl"
    if args.scenes:
        sids = list(args.scenes)
    elif sid_file.is_file():
        import json
        sids = [json.loads(l)["source_id"] for l in sid_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        raise SystemExit(f"missing {sid_file}; pass --scenes explicitly")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, "v4", v4, "data", data, flush=True)
    for sid in sids:
        g = E.source_gaussians(data, sid, dev)
        cams = load_v4_cameras(v4, sid, store_dir=data / "store" / sid, max_views=args.max_views)
        print("==", sid, "cams", len(cams), flush=True)
        best = None
        for i, cam in enumerate(cams):
            im = render_scene(g, cam, dev, max_scale=args.max_scale, bg=1.0)
            gt = Image.open(cam["image_path"]).convert("RGB")
            if gt.size != (cam["width"], cam["height"]):
                gt = gt.resize((cam["width"], cam["height"]), Image.Resampling.BILINEAR)
            psnr = float(compute_image_metrics(im, gt)["psnr_db"])
            line = f"  view[{i:02d}] frame={cam.get('frame_id')} psnr={psnr:.2f} dB fx={float(cam['K'][0][0]):.1f} size={cam['width']}x{cam['height']} img={Path(cam['image_path']).name}"
            print(line, flush=True)
            if best is None or psnr > best[0]:
                best = (psnr, i, cam)
        if best:
            print(f"  BEST view[{best[1]}] frame={best[2].get('frame_id')} source_vs_gt={best[0]:.2f} dB  (eval currently picks by gap visibility, not by GT)", flush=True)


if __name__ == "__main__":
    main()

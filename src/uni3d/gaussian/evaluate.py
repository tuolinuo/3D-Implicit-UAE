"""测试集补全评测:发布权重 vs 微调权重。输出指标和对比图(推理结果)。"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from gaussiandit.dit.sampling import CELL, ORIGIN, decode_tokens, generate, load_dit
from gaussiandit.dit.tokens import SUBS, PackedScenes, SampleConfig, collate, sample_scene
from gaussiandit.dit.trainer import context_masks

from .common import WEIGHTS, shrink_chunks

TITLES = ("source (known+unknown)", "VAE", "released", "finetuned")


def look_at(eye, target):
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, y, z])
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def render(g, target, dist, box, device):
    from gsplat import rasterization
    lo, hi = (torch.tensor(v, dtype=torch.float32, device=device) for v in box)
    keep = ((g["means"][:, :2] >= lo) & (g["means"][:, :2] <= hi)).all(1) & (g["scales"].max(1).values < 2.0)
    W, H = 640, 480
    f = W / 2 / np.tan(np.radians(55) / 2)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32, device=device)
    el, az = np.radians(50), np.radians(45)
    eye = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    V = torch.tensor(look_at(eye, target), dtype=torch.float32, device=device)
    rgb, alpha, _ = rasterization(means=g["means"][keep], quats=torch.nn.functional.normalize(g["quats"][keep], dim=1),
                                  scales=g["scales"][keep], opacities=g["opacities"][keep].reshape(-1),
                                  colors=g["colors"][keep], viewmats=V[None], Ks=K[None], width=W, height=H)
    img = rgb[0] + (1 - alpha[0])
    return Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def source_gaussians(data, sid, device):
    d = data / "store" / sid
    meta = json.loads((d / "meta.json").read_text())
    g = {k: np.load(d / "gaussians" / f"{k}.npy").astype(np.float32)
         for k in ("means", "log_scales", "quats", "colors", "opacities")}
    g["means"] = g["means"] + np.asarray(meta["translation"], np.float32)
    g["scales"] = np.exp(g.pop("log_scales"))
    return {k: torch.tensor(v, device=device) for k, v in g.items()}


def evaluate(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, run = Path(a.out).resolve(), Path(a.run).resolve()
    out = run / "eval"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = run / json.loads((run / "latest.json").read_text())["checkpoint"]
    released, _, lmap, _ = load_dit(str(a.init or WEIGHTS / "GaussianDiT-B"), dev)
    tuned, _, _, step = load_dit(str(ckpt), dev)
    models = dict(released=released, finetuned=tuned)
    store = PackedScenes(data / "latents/packed/test")
    vae = None
    if a.render:
        from gaussiandit.vae.codec import load_vae
        shrink_chunks()
        vae = load_vae(str(WEIGHTS / "GaussianVAE"), dev)[0]

    records = []
    for i in range(min(a.scenes, len(store))):
        rng = np.random.default_rng([777, i])
        s = sample_scene(store, i, rng, SampleConfig(max_tokens=4096, random_phase=False))
        batch = collate([s])
        batch["known"] = context_masks(batch, rng, 0.0, 1.0)       # 框内未知,框外已知
        unknown = ~batch["known"].numpy()
        if not unknown.any():
            continue
        x0 = batch["x0"].numpy().astype(np.float32)
        rec, tokens = dict(scene=s["source_id"], unknown_tokens=int(unknown.sum())), {}
        for name, model in models.items():
            x = tokens[name] = generate(model, batch, steps=a.sample_steps, seed=0, device=dev)
            d = x[unknown] - x0[unknown]
            rec[f"{name}_latent_mse"] = float((d[:, :-8] ** 2).mean())
            rec[f"{name}_flag_acc"] = float(((x[unknown, -8:] > 0) == (x0[unknown, -8:] > 0)).mean())
        records.append(rec)
        print(json.dumps(rec), flush=True)

        if vae is not None and len(records) <= a.render:
            cells = 2 * s["blocks"][:, None, :] + SUBS[None] - np.asarray(s["phase"])[None, None] + s["lo"]
            xyz = np.asarray(ORIGIN) + cells * CELL                     # [块, 8, 3]
            lo, hi = xyz[..., :2].min((0, 1)), xyz[..., :2].max((0, 1)) + CELL
            gap = xyz[unknown].reshape(-1, 3)
            meta = batch["meta"][0]
            scenes = [source_gaussians(data, s["source_id"], dev)]
            for t in (x0, tokens["released"], tokens["finetuned"]):
                scenes.append(decode_tokens(vae, t, meta, lmap, dev))
            src = scenes[0]["means"]
            near = src[(src[:, 0] > gap[:, 0].min()) & (src[:, 0] < gap[:, 0].max())
                       & (src[:, 1] > gap[:, 1].min()) & (src[:, 1] < gap[:, 1].max())]
            z = float(near[:, 2].median()) if len(near) else float(np.median(gap[:, 2]))
            target = np.array([*(gap[:, :2].min(0) + gap[:, :2].max(0)) / 2, z])
            dist = float(np.clip((gap[:, :2].max(0) - gap[:, :2].min(0)).max() * 1.3, 8, 40))
            row = Image.new("RGB", (640 * 4 + 30, 480), "white")
            for j, (title, g) in enumerate(zip(TITLES, scenes)):
                im = render(g, target, dist, (lo, hi), dev)
                ImageDraw.Draw(im).text((10, 10), title, fill="black")
                row.paste(im, (j * 650, 0))
            row.save(out / f"{s['source_id']}.jpg", quality=92)

    if not records:
        raise SystemExit("EVAL FAILED: 没有可评测的场景")
    summary = dict(checkpoint=str(ckpt), step=step, scenes=len(records),
                   **{k: float(np.mean([r[k] for r in records]))
                      for k in records[0] if k.endswith(("_mse", "_acc"))})
    (out / "metrics.json").write_text(json.dumps(dict(summary=summary, per_scene=records), indent=1))
    print("EVAL OK", json.dumps(summary, indent=1))

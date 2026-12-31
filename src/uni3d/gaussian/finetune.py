"""GaussianDiT training (pretrained finetune or --scratch) and GaussianVAE finetuning (--decoder-only)."""
from __future__ import annotations

import json
import os
import signal
import time
from collections import Counter
from pathlib import Path

from .common import GDIT, WEIGHTS

ARCH_CHOICES = ("b", "l")


def load_model_config(arch: str = "b") -> tuple[dict, dict]:
    """Load official DiT JSON config for arch in {'b', 'l'}. Returns (full_cfg, model_cfg)."""
    if arch not in ARCH_CHOICES:
        raise ValueError(f"Unsupported DiT arch '{arch}'; expected one of {ARCH_CHOICES}")
    path = GDIT / f"configs/dit/gaussiandit_{arch}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing official DiT config: {path}")
    full = json.loads(path.read_text(encoding="utf-8"))
    return full, dict(full["model"])


def _count_val_scenes(packed: Path) -> int:
    idx_path = packed / "val/index.json"
    if not idx_path.is_file():
        return 0
    return len(json.loads(idx_path.read_text(encoding="utf-8"))["sources"])


def make_config(a, model_cfg: dict) -> dict:
    """Build a GaussianDiT trainer config dict compatible with config_from_dict()."""
    packed = Path(a.out).resolve() / "latents/packed"
    n_val = _count_val_scenes(packed)
    steps = int(a.steps)
    scratch = bool(getattr(a, "scratch", False))
    arch = getattr(a, "arch", "b") or "b"
    batch_tokens = int(getattr(a, "batch_tokens", 8192))
    workers = int(getattr(a, "workers", 2))
    lr_override = getattr(a, "lr", None)
    lr = float(lr_override) if lr_override is not None else (1e-4 if scratch else 2e-5)
    warmup = max(1, min(500, steps // 10))

    common = dict(
        total_updates=steps,
        ckpt_every=min(500, steps),
        keep_every=steps,
        log_every=max(1, min(50, steps // 10)),
        val_every=min(500, steps),
        val_scenes=min(8, n_val),
        data=dict(
            train=str(packed / "train"),
            val=str(packed / "val"),
            batch_tokens=batch_tokens,
            max_tokens=min(4096, batch_tokens),
            workers=workers,
            accum=1,
        ),
        model=dict(model_cfg),
    )
    if scratch:
        base_cfg, _ = load_model_config(arch)
        optim = dict(base_cfg.get("optim", {}))
        optim.update(lr=lr, warmup=warmup)
        data = dict(base_cfg.get("data", {}))
        data.update(common["data"])
        data.setdefault("random_phase", True)
        cfg = dict(
            seed=base_cfg.get("seed", 0),
            **common,
            context=dict(base_cfg.get("context", dict(p_half=0.25, p_box=0.15))),
            optim=optim,
        )
        cfg["data"] = data
        return cfg

    common["optim"] = dict(lr=lr, warmup=warmup)
    return common


def initial_checkpoint(path: str | Path, init: str | Path, cfg: dict, device: str = "cpu") -> None:
    """Create a step-0 trainer checkpoint initialized from released weights with matching AdamW groups."""
    import torch
    from gaussiandit.dit.model import build_model
    from gaussiandit.dit.sampling import load_dit
    from gaussiandit.dit.trainer import config_from_dict

    released = load_dit(str(init), device)[0]
    full = config_from_dict(cfg)
    model = build_model(full["model"])
    model.load_state_dict(released.state_dict())
    o = full["optim"]
    # Parameter grouping must match gaussiandit.dit.trainer.train() exactly for --resume.
    decay = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    other = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [dict(params=decay, weight_decay=o["weight_decay"]), dict(params=other, weight_decay=0.0)],
        lr=o["lr"],
        betas=tuple(o["betas"]),
        eps=o["eps"],
    ).state_dict()
    use_fused = torch.cuda.is_available()
    for group in opt["param_groups"]:
        group["fused"] = use_fused
        group["foreach"] = None
    sd = model.state_dict()
    torch.save(
        dict(
            model=sd,
            opt=opt,
            ema={k: v.detach().float().clone() for k, v in sd.items()},
            step=0,
            restarts=-1,
        ),
        str(path),
    )


def finetune(a) -> None:
    """Run GaussianDiT training: pretrained finetune (default) or from scratch (--scratch --arch {b,l})."""
    from gaussiandit.dit.sampling import load_dit
    from gaussiandit.dit.trainer import train

    run = Path(a.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    scratch = bool(getattr(a, "scratch", False))
    arch = getattr(a, "arch", "b") or "b"
    config = run / "finetune.json"
    resume = None

    if scratch:
        _, model_cfg = load_model_config(arch)
        cfg = make_config(a, model_cfg)
        config.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        print(f"Training GaussianDiT-{arch.upper()} from scratch (lr={cfg['optim']['lr']})", flush=True)
    else:
        init = Path(a.init) if getattr(a, "init", None) else WEIGHTS / "GaussianDiT-B"
        cfg = make_config(a, dict(load_dit(str(init), "cpu")[0].cfg))
        config.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        if not (run / "latest.json").exists():
            resume = run / "init.pt"
            initial_checkpoint(resume, init, cfg)
            print(f"Initialized from pretrained weights: {init} (lr={cfg['optim']['lr']})", flush=True)

    status = train(str(config), str(run), str(resume) if resume else None)
    if status == "finished":
        (run / "init.pt").unlink(missing_ok=True)
        latest = json.loads((run / "latest.json").read_text(encoding="utf-8"))
        print(f"TRAIN OK {run / latest['checkpoint']}", flush=True)
    else:
        print("TRAIN INTERRUPTED: rerun the exact same command to resume", flush=True)


def configure_vae_trainable(model, decoder_only: bool = True) -> dict:
    """Freeze backbone always; freeze encoder when decoder_only=True so DiT latents stay aligned."""
    if hasattr(model, "backbone") and model.backbone is not None:
        model.backbone.requires_grad_(False)
        model.backbone.eval()
    if hasattr(model, "encoder") and model.encoder is not None:
        model.encoder.requires_grad_(not decoder_only)
        if decoder_only:
            model.encoder.eval()
    if hasattr(model, "decoder") and model.decoder is not None:
        model.decoder.requires_grad_(True)

    stats = {}
    for name in ("backbone", "encoder", "decoder"):
        mod = getattr(model, name, None)
        if mod is None:
            continue
        total = sum(p.numel() for p in mod.parameters())
        trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        stats[name] = dict(total=int(total), trainable=int(trainable), frozen=int(total - trainable))
    return stats


def make_vae_config(a, base_cfg: dict, train_rows: list[dict]) -> dict:
    """Adapt an official VAEConfig dict for single-GPU finetuning on prepared V4 manifests."""
    out = Path(a.out).resolve()
    train_manifest = out / "manifests/train.jsonl"
    val_manifest = out / "manifests/val.jsonl"
    counts = Counter()
    for row in train_rows:
        n_units = len(row.get("units", ())) or 1
        counts[row["domain"]] += n_units
    total_units = sum(counts.values())
    if total_units <= 0:
        raise ValueError("No training units found in train manifest for VAE finetuning")
    probs = {d: c / total_units for d, c in sorted(counts.items())}

    steps = int(a.steps)
    lr = float(a.lr if getattr(a, "lr", None) is not None else 1e-5)
    warmup = max(1, min(200, steps // 10))
    cfg = json.loads(json.dumps(base_cfg))
    cfg["world_size"] = 1
    cfg.setdefault("data", {}).update(
        train_manifest=str(train_manifest),
        val_manifest=str(val_manifest) if val_manifest.is_file() and val_manifest.stat().st_size > 0 else "",
        domain_probabilities=probs,
    )
    cfg.setdefault("optim", {}).update(lr=lr)
    cfg.setdefault("schedule", {}).update(
        total_updates=steps,
        warmup=warmup,
        backbone_frozen=steps + 1,
        backbone_warmup=1,
        decay_at=steps + 1,
    )
    return cfg


def _vae_lr(update: int, base_lr: float, warmup: int) -> float:
    return base_lr * min(1.0, (update + 1) / max(1, warmup))


def finetune_vae(a) -> None:
    """Finetune GaussianVAE on V4 data (decoder-only by default to preserve DiT latent alignment)."""
    import torch
    from torch.utils.data import DataLoader
    from gaussiandit.data.units import read_manifest
    from gaussiandit.utils import json_write, torch_write
    from gaussiandit.vae.codec import load_vae
    from gaussiandit.vae.config import VAEConfig
    from gaussiandit.vae.loss import to_device, visit_loss
    from gaussiandit.vae.trainer import CHECKPOINT_KIND, VisitStream

    out = Path(a.out).resolve()
    run = Path(a.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    train_manifest = out / "manifests/train.jsonl"
    if not train_manifest.is_file():
        raise SystemExit(f"TRAIN-VAE FAILED: missing manifest {train_manifest}")

    decoder_only = False if getattr(a, "full_vae", False) else bool(getattr(a, "decoder_only", True))
    init = Path(a.init) if getattr(a, "init", None) else WEIGHTS / "GaussianVAE"
    # torch.cuda.set_device() rejects an index-less torch.device("cuda");
    # CUDA_VISIBLE_DEVICES already selects the physical GPU, so use local index 0.
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    train_rows = read_manifest(str(train_manifest))
    if not train_rows:
        raise SystemExit(f"TRAIN-VAE FAILED: empty manifest {train_manifest}")

    model, base_cfg, _ = load_vae(str(init), dev)
    cfg_dict = make_vae_config(a, base_cfg.as_dict(), train_rows)
    cfg = VAEConfig.from_dict(cfg_dict)
    json_write(run / "config.json", cfg.as_dict())

    param_stats = configure_vae_trainable(model, decoder_only=decoder_only)
    print(json.dumps(dict(event="vae_trainable", decoder_only=decoder_only, **param_stats)), flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise SystemExit("TRAIN-VAE FAILED: no trainable parameters")

    o, s = cfg.optim, cfg.schedule
    opt = torch.optim.AdamW(trainable_params, lr=o.lr, betas=tuple(o.betas), weight_decay=o.weight_decay)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    update = 0

    latest_path = run / "latest.json"
    if latest_path.exists():
        ck_rel = json.loads(latest_path.read_text(encoding="utf-8"))["checkpoint"]
        ck = torch.load(run / ck_rel, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        ema = {k: v.to(dev) for k, v in ck["ema"].items()}
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        update = int(ck["update"])
        print(json.dumps(dict(event="vae_resumed", checkpoint=ck_rel, update=update)), flush=True)
        del ck

    total = int(s.total_updates)
    ckpt_every = max(1, min(500, total))
    log_every = max(1, min(20, total // 10))
    stop = {"flag": False}

    def _handle_stop(*_):
        stop["flag"] = True

    for sig_name in ("SIGTERM", "SIGINT", "SIGUSR1"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_stop)

    def save_ckpt(status: str) -> Path:
        ckpt_path = run / "checkpoints" / f"step_{update:07d}.pt"
        torch_write(
            ckpt_path,
            dict(
                kind=CHECKPOINT_KIND,
                config=cfg.as_dict(),
                update=update,
                world_size=1,
                decoder_only=decoder_only,
                model=model.state_dict(),
                ema=ema,
                optimizer=opt.state_dict(),
                optimizer_groups=["decoder" if decoder_only else "heads"],
            ),
        )
        json_write(
            latest_path,
            dict(checkpoint=str(ckpt_path.relative_to(run)), update=update, status=status),
        )
        rolling = sorted((run / "checkpoints").glob("step_*.pt"))
        for old in rolling[:-3]:
            old.unlink(missing_ok=True)
        return ckpt_path

    def export_hf(export_dir: Path) -> Path:
        live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(live[k].dtype) for k, v in ema.items()}, strict=True)
        model.eval()
        model.save_pretrained(export_dir, cfg, update=update)
        model.load_state_dict(live, strict=True)
        return export_dir

    # Start visit_loss past structure_steps + app_ramp so render loss (color/DSSIM/alpha) is active immediately.
    loss_update_base = max(cfg.dense.structure_steps + cfg.dense.app_ramp, cfg.dense.pred_mask_start)
    units = [(si, u) for si, r in enumerate(train_rows) for u in r["units"]]
    unit_domains = [train_rows[si]["domain"] for si, _ in units]
    workers = int(getattr(a, "workers", 2))

    if update < total:
        stream = VisitStream(train_rows, units, unit_domains, cfg, 0, 1, update, total)
        loader = DataLoader(
            stream,
            batch_size=None,
            num_workers=workers,
            prefetch_factor=2 if workers else None,
            collate_fn=lambda x: x,
        )
        acc, t0, bad_loss, bad_grad = {}, time.time(), 0, 0
        for item in loader:
            u = int(item["update"])
            if item["error"]:
                raise RuntimeError(f"VAE visit {item['visit']} failed: {item['error']}")
            lr_now = _vae_lr(u, o.lr, s.warmup)
            for g in opt.param_groups:
                g["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            model.train()
            if decoder_only and hasattr(model, "encoder"):
                model.encoder.eval()
            b = to_device(item["batch"], dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss, terms, _ = visit_loss(
                    model,
                    b,
                    frozen=True,
                    weights=cfg.render_loss,
                    update=loss_update_base + u,
                )
            if torch.isfinite(loss):
                loss.backward()
                bad_loss = 0
                for k, v in terms.items():
                    acc[k] = acc.get(k, 0.0) + float(v.detach())
            else:
                bad_loss += 1
                if bad_loss >= 10:
                    raise RuntimeError("10 consecutive non-finite VAE losses")
                continue
            del b
            norm = torch.nn.utils.clip_grad_norm_(trainable_params, o.grad_clip, error_if_nonfinite=False)
            if torch.isfinite(norm):
                opt.step()
                with torch.no_grad():
                    for key, val in model.state_dict().items():
                        if val.is_floating_point():
                            ema[key].lerp_(val, 1 - o.ema)
                        else:
                            ema[key].copy_(val)
                bad_grad = 0
            else:
                bad_grad += 1
                opt.zero_grad(set_to_none=True)
                if bad_grad >= 5:
                    raise RuntimeError("5 consecutive non-finite VAE gradients")
            update = u + 1
            acc["_n"] = acc.get("_n", 0) + 1
            if update % log_every == 0 or update == total:
                n = acc.pop("_n")
                rec = dict(
                    update=update,
                    lr=lr_now,
                    decoder_only=decoder_only,
                    **{k: round(acc[k] / n, 6) for k in sorted(acc) if k in ("loss", "render", "render_l1", "render_dssim", "param")},
                    grad_norm=round(float(norm), 5),
                    sec_per_step=round((time.time() - t0) / max(1, n), 3),
                )
                with (run / "metrics.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                acc, t0 = {}, time.time()
            if stop["flag"]:
                save_ckpt("interrupted")
                print("TRAIN-VAE INTERRUPTED: rerun the exact same command to resume", flush=True)
                return
            if update % ckpt_every == 0 or update == total:
                save_ckpt("finished" if update == total else "running")

    export_dir = export_hf(run / "vae")
    print(f"TRAIN-VAE OK {export_dir}", flush=True)

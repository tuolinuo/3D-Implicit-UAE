"""从发布权重开始微调。做法:写一个 step 0 的断点,交给官方训练器的 --resume,不改官方代码。"""
import json
from pathlib import Path

import torch

from gaussiandit.dit.model import build_model
from gaussiandit.dit.sampling import load_dit
from gaussiandit.dit.trainer import config_from_dict, train

from .common import WEIGHTS


def make_config(a, model_cfg):
    packed = Path(a.out).resolve() / "latents/packed"
    n_val = len(json.loads((packed / "val/index.json").read_text())["sources"])
    steps = a.steps
    return dict(total_updates=steps, ckpt_every=min(500, steps), keep_every=steps,
                log_every=max(1, min(50, steps // 10)), val_every=min(500, steps), val_scenes=min(8, n_val),
                data=dict(train=str(packed / "train"), val=str(packed / "val"), batch_tokens=a.batch_tokens,
                          max_tokens=min(4096, a.batch_tokens), workers=a.workers, accum=1),
                optim=dict(lr=a.lr, warmup=max(1, min(500, steps // 10))), model=model_cfg)


def initial_checkpoint(path, init, cfg, device="cpu"):
    released = load_dit(str(init), device)[0]
    full = config_from_dict(cfg)
    model = build_model(full["model"])
    model.load_state_dict(released.state_dict())
    o = full["optim"]
    # 参数分组必须和官方训练器完全一致,否则 --resume 载入优化器会失败
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    other = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=o["weight_decay"]), dict(params=other, weight_decay=0.0)],
                            lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"]).state_dict()
    for group in opt["param_groups"]:
        group["fused"] = torch.cuda.is_available()
        group["foreach"] = None
    sd = model.state_dict()
    torch.save(dict(model=sd, opt=opt, ema={k: v.detach().float().clone() for k, v in sd.items()},
                    step=0, restarts=-1), path)


def finetune(a):
    run = Path(a.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    init = Path(a.init) if a.init else WEIGHTS / "GaussianDiT-B"
    cfg = make_config(a, dict(load_dit(str(init), "cpu")[0].cfg))
    config = run / "finetune.json"
    config.write_text(json.dumps(cfg, indent=1))
    resume = None
    if not (run / "latest.json").exists():
        resume = run / "init.pt"
        initial_checkpoint(resume, init, cfg)
        print(f"从发布权重初始化: {init}", flush=True)
    status = train(str(config), str(run), str(resume) if resume else None)
    if status == "finished":
        (run / "init.pt").unlink(missing_ok=True)
        print(f"TRAIN OK {run / json.loads((run / 'latest.json').read_text())['checkpoint']}")
    else:
        print(f"TRAIN INTERRUPTED: 原样重跑同一条命令即可续训")

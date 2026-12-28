"""GaussianDiT 统一入口:prepare -> latents -> train -> eval。"""
import argparse
from pathlib import Path

from .common import V4


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "latents", "pack", "train", "eval"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True, help="数据工作目录")
        if name == "prepare":
            s.add_argument("--root", default=V4)
            s.add_argument("--dataset", default="rubble")
            s.add_argument("--limit", type=int, help="只取少量瓦片试跑")
            s.add_argument("--min-gaussians", type=int, default=50000)
            s.add_argument("--workers", type=int, default=4)
        if name in ("train", "eval"):
            s.add_argument("--run", required=True, help="实验目录")
            s.add_argument("--init", help="起始权重目录,默认发布的 GaussianDiT-B")
        if name == "train":
            s.add_argument("--steps", type=int, required=True)
            s.add_argument("--lr", type=float, default=2e-5)
            s.add_argument("--batch-tokens", type=int, default=8192)
            s.add_argument("--workers", type=int, default=2)
        if name == "eval":
            s.add_argument("--scenes", type=int, default=12)
            s.add_argument("--render", type=int, default=4, help="画前几个场景的对比图,0 为不画")
            s.add_argument("--sample-steps", type=int, default=50)
    a = p.parse_args()
    if a.cmd == "prepare":
        from .data import prepare as fn
    elif a.cmd == "latents":
        from .latents import latents as fn
    elif a.cmd == "pack":
        from .latents import pack as fn
    elif a.cmd == "train":
        from .finetune import finetune as fn
    else:
        from .evaluate import evaluate as fn
    fn(a)


if __name__ == "__main__":
    main()

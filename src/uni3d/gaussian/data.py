"""V4 3DGS 瓦片 -> 米制、z 朝上 -> GaussianDiT store 和清单。只用 CPU,可中断后重跑。"""
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np

from gaussiandit.data.sources import build_store, read_3dgs_ply
from gaussiandit.data.store import Lattice
from gaussiandit.utils import export_ply

from .common import SPLITS, script

LATTICE = ((-5.12, -5.12, -1.28), 2.56, (4, 4, 2), 5, 1)      # 与发布的 VAE 一致


def mat2quat(m):
    K = np.array([[m[0,0]+m[1,1]+m[2,2], m[2,1]-m[1,2], m[0,2]-m[2,0], m[1,0]-m[0,1]],
                  [m[2,1]-m[1,2], m[0,0]-m[1,1]-m[2,2], m[0,1]+m[1,0], m[0,2]+m[2,0]],
                  [m[0,2]-m[2,0], m[0,1]+m[1,0], m[1,1]-m[0,0]-m[2,2], m[1,2]+m[2,1]],
                  [m[1,0]-m[0,1], m[0,2]+m[2,0], m[1,2]+m[2,1], m[2,2]-m[0,0]-m[1,1]]]) / 3
    return np.linalg.eigh(K)[1][:, -1]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b.T
    return np.stack([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw], 1)


def transform_of(manifest):
    """模型坐标 -> 米制、z 朝上:x' = s R x + t。"""
    s = float(manifest.get("meters_per_unit", 1.0))
    frame = manifest.get("grid", {}).get("frame")
    R = np.array(frame["rotation"], float) if frame else np.eye(3)
    t = np.array(frame["translation_m"], float) if frame else np.zeros(3)
    if frame and frame["axes"][2] == "down":
        F = np.diag([1.0, -1.0, -1.0])
        R, t = F @ R, F @ t
    return s, R, t


def v4_splits(root, rows):
    """沿用 V4 多视角清单的划分,同一瓦片出现多次时 test 优先,其次 val。"""
    by_key = {r["gs_key"]: r["gs_key"] for r in rows}
    by_tile = {r["tile"]: r["gs_key"] for r in rows}
    dataset = rows[0]["gs_key"].split("/")[0]
    found = {}
    for split in SPLITS:                       # train, val, test:后写的覆盖先写的
        for views in (8, 16):
            f = root / "subsets" / f"mv{views}" / f"{split}.jsonl"
            if not f.exists():
                continue
            for line in open(f):
                m = json.loads(line)
                if m.get("dataset") != dataset:
                    continue
                key = by_key.get(m.get("gs_key")) or by_tile.get(str(m.get("tile")).split("/")[-1])
                if key:
                    found[key] = split
    return found


def assign_splits(root, rows):
    found = v4_splits(root, rows)
    out = {r["gs_key"]: found.get(r["gs_key"], "train") for r in rows}
    source = f"V4 清单({len(found)}/{len(rows)} 个瓦片有记录,其余归 train)"
    if not {"train", "val", "test"} <= set(out.values()):
        # 清单对不上时按空间位置划分:x 最大的一带做测试,其次做验证
        order = sorted(rows, key=lambda r: (r["bounds_xy_m"][0][0], r["bounds_xy_m"][0][1]))
        n = len(order)
        k = max(1, n // 10)
        out = {r["gs_key"]: ("test" if i >= n - k else "val" if i >= n - 2 * k else "train")
               for i, r in enumerate(order)}
        source = "按空间位置(V4 清单缺少某个划分)"
    return out, source


def work(job):
    row, sid, root, out, min_rows = job
    store = out / "store" / sid
    if (store / "meta.json").is_file():
        return sid, "ok"
    base = root / "subsets/3dgs" / row["model"]
    try:
        g, rec = read_3dgs_ply(base / "tiles/64m" / row["ply"])
        if rec["rows"] < min_rows:
            return sid, "sparse"
        s, R, t = transform_of(json.loads((base / "manifest.json").read_text()))
        means = (s * g["means"].astype(np.float64) @ R.T + t).astype(np.float32)
        new = dict(means=means, scales=(np.exp(g["log_scales"]) * s).astype(np.float32),
                   quats=qmul(mat2quat(R), g["quats"].astype(np.float64)).astype(np.float32),
                   colors=g["colors"].astype(np.float32), opacities=g["opacities"].astype(np.float32))
        tmp = out / "tmp" / f"{sid}.ply"
        export_ply(tmp, new)
        build_store(dict(source_id=sid, domain=row["gs_key"].split("/")[0], path=str(tmp), reader="3dgs_ply"),
                    str(out / "store"), Lattice(*LATTICE))
        tmp.unlink()
        return sid, "ok"
    except Exception as e:
        return sid, f"failed: {type(e).__name__}: {e}"


def prepare(a):
    root, out = Path(a.root), Path(a.out)
    rows = [json.loads(l) for l in open(root / "subsets/3dgs/index.jsonl")]
    rows = [r for r in rows if r["gs_key"].split("/")[0] == a.dataset]
    if not rows:
        raise SystemExit(f"index.jsonl 里没有数据集 {a.dataset}")
    splits, source = assign_splits(root, rows)
    print(f"划分来源: {source}; {dict(Counter(splits.values()))}", flush=True)
    rows.sort(key=lambda r: r["gs_key"])
    if a.limit:
        n = dict(test=max(1, a.limit // 5), val=max(1, a.limit // 10))
        n["train"] = max(1, a.limit - n["test"] - n["val"])
        rows = [r for s in SPLITS for r in sorted((r for r in rows if splits[r["gs_key"]] == s),
                                                  key=lambda r: -r["count"])[:n[s]]]
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    jobs = [(r, r["gs_key"].replace("/", "_"), root, out, a.min_gaussians) for r in rows]
    status = {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, (sid, st) in enumerate(pool.imap_unordered(work, jobs)):
            status[sid] = st
            print(f"[{i + 1}/{len(jobs)}] {sid} {st}", flush=True)
    failed = [k for k, v in status.items() if v.startswith("failed")]
    (out / "splits").mkdir(exist_ok=True)
    lines = ["source_id\tsplit\tdomain"] + [f"{sid}\t{splits[r['gs_key']]}\t{a.dataset}"
                                            for r, sid, *_ in jobs if status[sid] == "ok"]
    (out / "splits/sources.tsv").write_text("\n".join(lines) + "\n")
    script("data/build_manifests.py", "--store", out.resolve() / "store", "--splits", out.resolve() / "splits",
           "--out", out.resolve() / "manifests", "--workers", a.workers)
    count = {s: len((out / f"manifests/{s}.jsonl").read_text().splitlines()) for s in SPLITS}
    if failed or not all(count.values()):
        raise SystemExit(f"PREPARE FAILED: failed={len(failed)} scenes={count}")
    print(f"PREPARE OK train={count['train']} val={count['val']} test={count['test']} "
          f"sparse_skipped={sum(v == 'sparse' for v in status.values())}")

"""V4 3DGS 瓦片 / 官方 store -> 米制、z 朝上 -> GaussianDiT store 和清单。只用 CPU,可中断后重跑。"""
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import GDIT, SPLITS, resolve_min_gaussians, script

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


def _slug(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "item"


def _row_summary(row):
    return {
        "gs_key": row.get("gs_key"),
        "tile": row.get("tile"),
        "model": row.get("model"),
        "ply": row.get("ply"),
        "count": row.get("count"),
        "bounds_xy_m": row.get("bounds_xy_m"),
    }


def _dedup_rows(rows, policy="disambiguate"):
    """Detect duplicate gs_key rows, drop exact duplicates, and resolve distinct conflicts.

    Returns ``(entries, stats)`` where ``entries`` is a list of ``(row, sid)`` pairs
    with guaranteed unique ``sid`` values across all entries.
    """
    if policy not in ("disambiguate", "first"):
        raise ValueError(f"Unsupported dedup_policy: {policy!r} (expected 'disambiguate' or 'first')")

    groups = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[row["gs_key"]].append((idx, row))

    exact_dropped = 0
    distinct_groups = 0
    distinct_dropped = 0
    entries = []
    used_sids = set()

    for gs_key, items in groups.items():
        if len(items) == 1:
            row = items[0][1]
            sid = _slug(gs_key)
            if sid in used_sids:
                k = 1
                while f"{sid}__{k}" in used_sids:
                    k += 1
                sid = f"{sid}__{k}"
            used_sids.add(sid)
            entries.append((row, sid))
            continue

        # Log diagnostic comparing all rows sharing gs_key
        print(
            f"[DUP] gs_key={gs_key} count={len(items)} "
            f"rows={json.dumps([_row_summary(r) for _, r in items], ensure_ascii=False)}",
            flush=True,
        )

        # 1) Deduplicate exact (gs_key, model, ply) matches
        seen_exact = set()
        unique_items = []
        for _, row in items:
            sig = (row.get("gs_key"), row.get("model"), row.get("ply"))
            if sig in seen_exact:
                exact_dropped += 1
                print(
                    f"[DUP] exact-drop gs_key={gs_key} model={row.get('model')} ply={row.get('ply')}",
                    flush=True,
                )
                continue
            seen_exact.add(sig)
            unique_items.append(row)

        if len(unique_items) == 1:
            row = unique_items[0]
            sid = _slug(gs_key)
            if sid in used_sids:
                k = 1
                while f"{sid}__{k}" in used_sids:
                    k += 1
                sid = f"{sid}__{k}"
            used_sids.add(sid)
            entries.append((row, sid))
            continue

        # 2) Distinct rows sharing gs_key (different model or ply)
        distinct_groups += 1
        base_sid = _slug(gs_key)
        if policy == "first":
            kept = unique_items[0]
            distinct_dropped += len(unique_items) - 1
            print(
                f"[DUP] policy=first keep={json.dumps(_row_summary(kept), ensure_ascii=False)} "
                f"dropped={len(unique_items) - 1}",
                flush=True,
            )
            sid = base_sid
            if sid in used_sids:
                k = 1
                while f"{sid}__{k}" in used_sids:
                    k += 1
                sid = f"{sid}__{k}"
            used_sids.add(sid)
            entries.append((kept, sid))
        else:
            for idx, row in enumerate(unique_items):
                model = row.get("model")
                suffix = _slug(model) if model else str(idx)
                sid = f"{base_sid}__{suffix}"
                if sid in used_sids:
                    sid = f"{base_sid}__{suffix}_{idx}"
                k = 1
                while sid in used_sids:
                    sid = f"{base_sid}__{suffix}_{idx}_{k}"
                    k += 1
                used_sids.add(sid)
                print(
                    f"[DUP] policy=disambiguate gs_key={gs_key} -> sid={sid} "
                    f"model={model} ply={row.get('ply')}",
                    flush=True,
                )
                entries.append((row, sid))

    stats = {
        "exact_dropped": exact_dropped,
        "distinct_groups": distinct_groups,
        "distinct_dropped": distinct_dropped,
    }
    return entries, stats


def v4_splits(root, rows):
    """沿用 V4 多视角清单的划分,同一瓦片出现多次时 test 优先,其次 val。"""
    root = Path(root)
    if not rows:
        return {}
    by_key = {r["gs_key"]: r["gs_key"] for r in rows}
    by_tile = {}
    datasets = set()
    for r in rows:
        ds = r["gs_key"].split("/")[0]
        datasets.add(ds)
        tile = r.get("tile")
        if tile is not None:
            by_tile[(ds, str(tile).split("/")[-1])] = r["gs_key"]
    found = {}
    for split in SPLITS:                       # train, val, test:后写的覆盖先写的
        for views in (8, 16):
            f = root / "subsets" / f"mv{views}" / f"{split}.jsonl"
            if not f.exists():
                continue
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    m = json.loads(line)
                    ds = m.get("dataset")
                    if ds not in datasets:
                        continue
                    gs_key = m.get("gs_key")
                    tile_name = str(m.get("tile", "")).split("/")[-1]
                    key = by_key.get(gs_key) or by_tile.get((ds, tile_name))
                    if key:
                        found[key] = split
    return found


def assign_splits(root, rows, strict_manifest=False, val_as_test=False):
    found = v4_splits(root, rows)
    total_keys = len({r["gs_key"] for r in rows})
    if val_as_test:
        # matrixcity has no V4 test manifest: use its manifest val tile(s) as proxy test.
        has_test = any(v == "test" for v in found.values())
        n_val = sum(v == "val" for v in found.values())
        if not has_test and n_val:
            found = {k: ("test" if v == "val" else v) for k, v in found.items()}
            source = f"V4 清单 val→test 代理({len(found)}/{total_keys} 个瓦片有记录, 无 test)"
        else:
            source = f"V4 清单 val-as-test({len(found)}/{total_keys} 个瓦片有记录)"
        return dict(found), source
    if strict_manifest:
        out = dict(found)
        unlisted = total_keys - len(out)
        source = f"V4 清单 strict ({len(out)}/{total_keys} 个瓦片有记录, unlisted_skipped={unlisted})"
        return out, source

    out = {r["gs_key"]: found.get(r["gs_key"], "train") for r in rows}
    source = f"V4 清单({len(found)}/{total_keys} 个瓦片有记录,其余归 train)"
    if not {"train", "val", "test"} <= set(out.values()):
        # 清单对不上时按空间位置划分:x 最大的一带做测试,其次做验证
        def _sort_key(r):
            b = r.get("bounds_xy_m")
            if b and len(b) > 0 and len(b[0]) >= 2:
                return (b[0][0], b[0][1], r["gs_key"])
            return (0.0, 0.0, r["gs_key"])

        seen = {}
        for r in rows:
            if r["gs_key"] not in seen:
                seen[r["gs_key"]] = r
        order = sorted(seen.values(), key=_sort_key)
        n = len(order)
        k = max(1, n // 10)
        out = {r["gs_key"]: ("test" if i >= n - k else "val" if i >= n - 2 * k else "train")
               for i, r in enumerate(order)}
        source = "按空间位置(V4 清单缺少某个划分)"
    return out, source


def work(job):
    row, sid, root, out, min_rows = job
    root = Path(root)
    out = Path(out)
    store = out / "store" / sid
    if (store / "meta.json").is_file():
        return sid, "ok"
    from gaussiandit.data.sources import build_store, read_3dgs_ply
    from gaussiandit.data.store import Lattice
    from gaussiandit.utils import export_ply

    base = root / "subsets/3dgs" / row["model"]
    ply_path = base / "tiles/64m" / row["ply"]
    if not ply_path.is_file():
        alt = base / row["ply"]
        if alt.is_file():
            ply_path = alt
    tmp_path = None
    try:
        g, rec = read_3dgs_ply(ply_path)
        if rec["rows"] < min_rows:
            return sid, "sparse"
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        s, R, t = transform_of(manifest)
        means = (s * g["means"].astype(np.float64) @ R.T + t).astype(np.float32)
        new = dict(
            means=means,
            scales=(np.exp(g["log_scales"]) * s).astype(np.float32),
            quats=qmul(mat2quat(R), g["quats"].astype(np.float64)).astype(np.float32),
            colors=g["colors"].astype(np.float32),
            opacities=g["opacities"].astype(np.float32),
        )
        tmp_dir = out / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=tmp_dir, prefix=f"{sid}_", suffix=".ply")
        os.close(fd)
        export_ply(tmp_path, new)
        domain = row.get("dataset") or row["gs_key"].split("/")[0]
        build_store(
            dict(source_id=sid, domain=domain, path=str(tmp_path), reader="3dgs_ply"),
            str(out / "store"),
            Lattice(*LATTICE),
        )
        return sid, "ok"
    except Exception as e:
        return sid, f"failed: {type(e).__name__}: {e}"
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)


def _write_text_lf(path, content):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def _selected_domains(dataset_arg):
    token = str(dataset_arg).strip()
    if token.lower() == "all":
        return None
    return {d.strip() for d in token.split(",") if d.strip()}


def prepare(a):
    root, out = Path(a.root), Path(a.out)
    index_path = root / "subsets/3dgs/index.jsonl"
    with open(index_path, encoding="utf-8") as fh:
        all_rows = [json.loads(l) for l in fh if l.strip()]

    wanted = _selected_domains(a.dataset)
    if wanted is None:
        rows = all_rows
    else:
        rows = [r for r in all_rows if r["gs_key"].split("/")[0] in wanted]
    if not rows:
        raise SystemExit(f"index.jsonl 里没有数据集 {a.dataset}")

    dedup_policy = getattr(a, "dedup_policy", "disambiguate")
    strict_manifest = bool(getattr(a, "strict_manifest", False))
    val_as_test = bool(getattr(a, "val_as_test", False))
    if val_as_test:
        strict_manifest = True  # only manifest-covered tiles can be re-split without a test manifest
    min_override = getattr(a, "min_gaussians", None)

    entries, dup_stats = _dedup_rows(rows, policy=dedup_policy)
    if dup_stats["exact_dropped"] or dup_stats["distinct_groups"]:
        print(f"[DUP] summary: {dup_stats}", flush=True)

    splits, source = assign_splits(root, [r for r, _ in entries], strict_manifest=strict_manifest, val_as_test=val_as_test)
    unlisted_skipped = 0
    if strict_manifest:
        kept = []
        for r, sid in entries:
            if r["gs_key"] in splits:
                kept.append((r, sid))
            else:
                unlisted_skipped += 1
        entries = kept
        print(f"unlisted_skipped={unlisted_skipped}", flush=True)
        if not entries:
            raise SystemExit(f"PREPARE FAILED: strict-manifest matched 0 tiles for {a.dataset}")

    split_counts = Counter(splits[r["gs_key"]] for r, _ in entries)
    print(f"划分来源: {source}; {dict(split_counts)}", flush=True)

    entries.sort(key=lambda pair: (pair[0]["gs_key"], pair[1]))
    limit = getattr(a, "limit", None)
    full_by_split = {}
    quota = None
    if limit:
        quota = dict(test=max(1, limit // 5), val=max(1, limit // 10))
        quota["train"] = max(1, limit - quota["test"] - quota["val"])
        full_by_split = {
            s: sorted(
                (pair for pair in entries if splits[pair[0]["gs_key"]] == s),
                key=lambda pair: -(pair[0].get("count") or 0),
            )
            for s in SPLITS
        }
        entries = [pair for s in SPLITS for pair in full_by_split[s][: quota[s]]]

    (out / "tmp").mkdir(parents=True, exist_ok=True)

    def _job_of(pair):
        r, sid = pair
        domain = r["gs_key"].split("/")[0]
        min_rows = resolve_min_gaussians(domain, override=min_override)
        return (r, sid, root, out, min_rows)

    jobs = [_job_of(pair) for pair in entries]
    workers = getattr(a, "workers", 4)
    status = {}

    def _run_jobs(job_list):
        if workers <= 1:
            for i, job in enumerate(job_list):
                sid, st = work(job)
                status[sid] = st
                print(f"[{i + 1}/{len(job_list)}] {sid} {st}", flush=True)
        else:
            with mp.get_context("spawn").Pool(workers) as pool:
                for i, (sid, st) in enumerate(pool.imap_unordered(work, job_list)):
                    status[sid] = st
                    print(f"[{i + 1}/{len(job_list)}] {sid} {st}", flush=True)

    _run_jobs(jobs)

    if quota is not None:
        # --limit 是试点配额：若某 split 按 index count 排序的头部候选其实是稀疏瓦片
        # （真实 PLY 行数 < 阈值，work() 返回 sparse），就依次试该 split 的下一个候选，
        # 直到凑够 quota[s] 个 ok 或候选用完。避免 sciart 的 test 候选恰好全是稀疏时直接失败。
        scheduled = {sid for _, sid, *_ in jobs}
        for s in SPLITS:
            ok_count = sum(1 for r, sid in entries if splits[r["gs_key"]] == s and status.get(sid) == "ok")
            pool = [p for p in full_by_split[s] if p[1] not in scheduled]
            while ok_count < quota[s] and pool:
                need = quota[s] - ok_count
                batch = pool[:need]
                pool = pool[need:]
                scheduled.update(p[1] for p in batch)
                entries.extend(batch)
                new_jobs = [_job_of(p) for p in batch]
                jobs.extend(new_jobs)
                print(f"[limit-fallback] split={s} trying {len(batch)} more candidate(s) (need {need})", flush=True)
                _run_jobs(new_jobs)
                ok_count = sum(1 for r, sid in entries if splits[r["gs_key"]] == s and status.get(sid) == "ok")

    failed = [k for k, v in status.items() if v.startswith("failed")]
    (out / "splits").mkdir(parents=True, exist_ok=True)

    tsv_lines = ["source_id\tsplit\tdomain"]
    record_lines = []
    for r, sid, *_ in jobs:
        if status[sid] != "ok":
            continue
        domain = r.get("dataset") or r["gs_key"].split("/")[0]
        sp = splits[r["gs_key"]]
        tsv_lines.append(f"{sid}\t{sp}\t{domain}")
        record_lines.append(json.dumps({
            "sid": sid,
            "gs_key": r["gs_key"],
            "tile": r.get("tile"),
            "model": r.get("model"),
            "ply": r.get("ply"),
            "count": r.get("count"),
            "bounds_xy_m": r.get("bounds_xy_m"),
            "split": sp,
            "dataset": domain,
        }, ensure_ascii=False))

    _write_text_lf(out / "splits/sources.tsv", "\n".join(tsv_lines) + "\n")
    _write_text_lf(out / "splits/records.jsonl", ("\n".join(record_lines) + "\n") if record_lines else "")

    script("data/build_manifests.py", "--store", out.resolve() / "store", "--splits", out.resolve() / "splits",
           "--out", out.resolve() / "manifests", "--workers", workers)
    count = {
        s: len([l for l in (out / f"manifests/{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
        for s in SPLITS
    }
    if val_as_test and count['val'] == 0 and count['test'] > 0:
        # latents/pack expect all three manifests; duplicate the promoted test manifest as val.
        shutil.copyfile(out / "manifests/test.jsonl", out / "manifests/val.jsonl")
        count["val"] = count["test"]
        print("VAL-AS-TEST: copied manifests/test.jsonl -> manifests/val.jsonl (matrixcity proxy test)", flush=True)
    if failed or not all(count.values()):
        raise SystemExit(
            f"PREPARE FAILED: failed={len(failed)} scenes={count} unlisted_skipped={unlisted_skipped}"
        )
    print(
        f"PREPARE OK train={count['train']} val={count['val']} test={count['test']} "
        f"sparse_skipped={sum(v == 'sparse' for v in status.values())} "
        f"unlisted_skipped={unlisted_skipped}"
    )


def _load_official_split_map(splits_dir):
    """Read split mapping from ``sources.tsv`` and/or ``{train,val,test}.txt``."""
    splits_dir = Path(splits_dir)
    split_map = {}  # sid -> (split, domain)

    tsv = splits_dir / "sources.tsv"
    if tsv.is_file():
        lines = [l for l in tsv.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            cols = lines[0].split("\t")
            for line in lines[1:]:
                row = dict(zip(cols, line.split("\t")))
                sid = row.get("source_id")
                sp = row.get("split")
                if sid and sp in SPLITS:
                    domain = row.get("domain") or sid.split("_")[0]
                    split_map[sid] = (sp, domain)

    for sp in SPLITS:
        txt = splits_dir / f"{sp}.txt"
        if txt.is_file():
            for line in txt.read_text(encoding="utf-8").splitlines():
                sid = line.strip()
                if sid and sid not in split_map:
                    split_map[sid] = (sp, sid.split("_")[0])

    return split_map


def _link_or_copy_scene(src, dst):
    """Link a scene directory into the merged store, falling back to copytree on Windows."""
    if dst.exists() or dst.is_symlink():
        return "exists"
    try:
        os.symlink(src.resolve(), dst, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        shutil.copytree(src, dst)
        return "copy"


def _infer_scene_domain(scene_dir, sid):
    meta_path = Path(scene_dir) / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("domain"):
                return str(meta["domain"])
        except Exception:
            pass
    return sid.split("_")[0]


def official(a):
    """Merge one or more official stores, match against splits, and build manifests."""
    out = Path(a.out)
    store_dir = out / "store"
    store_dir.mkdir(parents=True, exist_ok=True)

    stores = getattr(a, "stores", []) or []
    link_counts = Counter()
    for st_raw in stores:
        st = Path(st_raw)
        if not st.is_dir():
            print(f"[WARN] store directory does not exist, skipping: {st}", flush=True)
            continue
        if (st / "meta.json").is_file():
            candidates = [st]
        else:
            candidates = sorted(p for p in st.iterdir() if p.is_dir() and (p / "meta.json").is_file())
        for src in candidates:
            how = _link_or_copy_scene(src, store_dir / src.name)
            link_counts[how] += 1

    available = sorted(p for p in store_dir.iterdir() if (p.is_dir() or p.is_symlink()) and (p / "meta.json").is_file())
    if not available:
        raise SystemExit(f"OFFICIAL FAILED: no valid scenes (with meta.json) found in stores={stores}")
    print(f"Merged store scenes={len(available)} link_stats={dict(link_counts)}", flush=True)

    splits_dir = Path(a.splits_dir) if getattr(a, "splits_dir", None) else GDIT / "assets/splits/full_A"
    split_map = _load_official_split_map(splits_dir)
    if not split_map:
        raise SystemExit(f"OFFICIAL FAILED: no split definitions found in {splits_dir}")

    matched = {s: [] for s in SPLITS}
    unmatched = []
    domains = {}
    for p in available:
        sid = p.name
        if sid in split_map:
            sp, dom = split_map[sid]
            matched[sp].append(sid)
            domains[sid] = dom
        else:
            unmatched.append(sid)
            domains[sid] = _infer_scene_domain(p, sid)

    counts = {s: len(matched[s]) for s in SPLITS}
    unmatched_preview = unmatched if len(unmatched) <= 50 else unmatched[:20]
    print(f"matched={counts}, unmatched={unmatched_preview} (total_unmatched={len(unmatched)})", flush=True)

    if not all(counts.values()):
        missing_splits = [s for s in SPLITS if counts[s] == 0]
        if getattr(a, "fallback_split", False):
            banner = "=" * 72
            print(banner, flush=True)
            print("WARNING: FALLBACK SPLIT FOR PIPELINE SMOKE TEST ONLY", flush=True)
            print(f"Official split missing {missing_splits} (matched={counts}).", flush=True)
            print("Partitioning available scenes 80/10/10 deterministically (seed=0).", flush=True)
            print("DO NOT use these metrics for paper or benchmark reporting!", flush=True)
            print(banner, flush=True)

            all_sids = [p.name for p in available]
            if len(all_sids) < 3:
                raise SystemExit(
                    f"OFFICIAL FAILED: --fallback-split requires at least 3 scenes, found {len(all_sids)}"
                )
            rng = random.Random(0)
            shuffled = list(all_sids)
            rng.shuffle(shuffled)
            n = len(shuffled)
            n_val = max(1, round(n * 0.1))
            n_test = max(1, round(n * 0.1))
            while n_val + n_test >= n:
                if n_test >= n_val and n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
            n_train = n - n_val - n_test
            matched = {
                "train": sorted(shuffled[:n_train]),
                "val": sorted(shuffled[n_train:n_train + n_val]),
                "test": sorted(shuffled[n_train + n_val:]),
            }
            counts = {s: len(matched[s]) for s in SPLITS}
            print(f"fallback_split={counts}", flush=True)
        else:
            raise SystemExit(
                f"OFFICIAL FAILED: missing split(s) {missing_splits}; matched={counts}, "
                f"total_unmatched={len(unmatched)}, splits_dir={splits_dir}. "
                f"InteriorGS train/val download requires gated dataset approval "
                f"(check `hf auth whoami` and run the official download script). "
                f"For pipeline smoke testing only, pass --fallback-split."
            )

    tsv_lines = ["source_id\tsplit\tdomain"]
    for sp in SPLITS:
        for sid in matched[sp]:
            tsv_lines.append(f"{sid}\t{sp}\t{domains[sid]}")
    _write_text_lf(out / "splits/sources.tsv", "\n".join(tsv_lines) + "\n")

    workers = getattr(a, "workers", 4)
    script("data/build_manifests.py", "--store", out.resolve() / "store", "--splits", out.resolve() / "splits",
           "--out", out.resolve() / "manifests", "--workers", workers)
    manifest_counts = {
        s: len([l for l in (out / f"manifests/{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
        for s in SPLITS
    }
    if not all(manifest_counts.values()):
        raise SystemExit(f"OFFICIAL FAILED: empty manifest split(s) {manifest_counts}")
    print(f"OFFICIAL OK train={manifest_counts['train']} val={manifest_counts['val']} test={manifest_counts['test']}")

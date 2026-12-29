"""Comprehensive CPU unit tests for `uni3d.gaussian` (compatible with unittest & pytest)."""
from __future__ import annotations

import contextlib
import gc
import io
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

from gaussiandit.data.sources import build_store
from gaussiandit.data.store import Lattice
from gaussiandit.dit.model import build_model
from gaussiandit.dit.sampling import load_dit
from gaussiandit.dit.tokens import LatentMap, PackedScenes, SampleConfig, collate, pack_split, sample_scene
from gaussiandit.dit.trainer import config_from_dict
from gaussiandit.utils import export_ply

import uni3d.gaussian.adapter as adapter_mod
import uni3d.gaussian.cameras as cameras_mod
import uni3d.gaussian.common as common_mod
import uni3d.gaussian.data as data_mod
import uni3d.gaussian.evaluate as evaluate_mod
import uni3d.gaussian.finetune as finetune_mod
import uni3d.gaussian.infer as infer_mod
import uni3d.gaussian.latents as latents_mod
from uni3d.gaussian.__main__ import build_parser

REAL_GDIT_ROOT = Path(__import__("gaussiandit").__file__).resolve().parents[2]
LATTICE_SPEC = ((-5.12, -5.12, -1.28), 2.56, (4, 4, 2), 5, 1)


def _make_synthetic_gaussians(n: int = 64, seed: int = 0, offset=(0.0, 0.0, 0.0)) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    off = np.asarray(offset, dtype=np.float32).reshape(1, 3)
    means = rng.uniform(-1.2, 1.2, size=(n, 3)).astype(np.float32) + off
    means[:, 2] = np.abs(means[:, 2]) + 0.1
    scales = rng.uniform(0.03, 0.12, size=(n, 3)).astype(np.float32)
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    colors = rng.uniform(0.1, 0.9, size=(n, 3)).astype(np.float32)
    opacities = rng.uniform(0.3, 0.95, size=(n,)).astype(np.float32)
    return dict(means=means, scales=scales, quats=quats, colors=colors, opacities=opacities)


def _write_ply(path: Path, n: int = 64, seed: int = 0, offset=(0.0, 0.0, 0.0)) -> dict[str, np.ndarray]:
    g = _make_synthetic_gaussians(n=n, seed=seed, offset=offset)
    export_ply(path, g)
    return g


def _build_mini_store(store_root: Path, sid: str, domain: str = "arkitscenes", n: int = 64, seed: int = 0) -> Path:
    with tempfile.TemporaryDirectory() as td:
        ply_path = Path(td) / f"{sid}.ply"
        _write_ply(ply_path, n=n, seed=seed)
        build_store(
            dict(source_id=sid, domain=domain, path=str(ply_path), reader="3dgs_ply"),
            str(store_root),
            Lattice(*LATTICE_SPEC),
        )
    return store_root / sid


def _write_synthetic_latent_npz(path: Path, sid: str, split: str, domain: str = "rubble", latent_dim: int = 8, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    coords32 = np.array(
        [[x, y, z] for x in range(2) for y in range(2) for z in range(2)],
        dtype=np.int32,
    )
    z = rng.normal(loc=0.5, scale=1.5, size=(len(coords32), latent_dim)).astype(np.float16)
    occ8 = np.full((len(coords32), 8), 255, dtype=np.uint8)
    meta = dict(
        source_id=sid,
        domain=domain,
        split=split,
        cell=0.32,
        dense_margin=1,
        origin=[-5.12, -5.12, -1.28],
        root_size=2.56,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, coords32=coords32, z=z, occ8=occ8, meta=json.dumps(meta))


class TestCLIParserAndCommon(unittest.TestCase):
    """Test CLI parser across all 8 subcommands, negative flags, and common.py helpers."""

    def setUp(self) -> None:
        self.parser = build_parser()

    def test_all_eight_subcommands_positive(self) -> None:
        a = self.parser.parse_args(["prepare", "--out", "/tmp/out", "--dataset", "sciart,rubble", "--strict-manifest", "--dedup-policy", "first"])
        self.assertEqual(a.cmd, "prepare")
        self.assertEqual(a.dataset, "sciart,rubble")
        self.assertTrue(a.strict_manifest)
        self.assertEqual(a.dedup_policy, "first")
        self.assertIsNone(a.min_gaussians)

        a = self.parser.parse_args(["official", "--out", "/tmp/off", "--stores", "/s1", "/s2", "--fallback-split", "--workers", "2"])
        self.assertEqual(a.cmd, "official")
        self.assertEqual(a.stores, ["/s1", "/s2"])
        self.assertTrue(a.fallback_split)
        self.assertEqual(a.workers, 2)

        a = self.parser.parse_args(["latents", "--out", "/tmp/lat", "--scratch-stats", "--recompute-stats", "--rank", "1", "--world-size", "4"])
        self.assertEqual(a.cmd, "latents")
        self.assertTrue(a.scratch_stats)
        self.assertTrue(a.recompute_stats)
        self.assertEqual(a.rank, 1)
        self.assertEqual(a.world_size, 4)

        a = self.parser.parse_args(["pack", "--out", "/tmp/lat", "--scratch-stats", "--recompute-stats"])
        self.assertEqual(a.cmd, "pack")
        self.assertTrue(a.scratch_stats)
        self.assertTrue(a.recompute_stats)

        a = self.parser.parse_args(["train", "--out", "/tmp/d", "--run", "/tmp/r", "--scratch", "--arch", "l", "--steps", "5000"])
        self.assertEqual(a.cmd, "train")
        self.assertTrue(a.scratch)
        self.assertEqual(a.arch, "l")
        self.assertEqual(a.steps, 5000)
        self.assertIsNone(a.lr)

        a = self.parser.parse_args(["train-vae", "--out", "/tmp/d", "--run", "/tmp/rv", "--steps", "2000"])
        self.assertEqual(a.cmd, "train-vae")
        self.assertTrue(a.decoder_only)
        self.assertFalse(a.full_vae)
        self.assertAlmostEqual(a.lr, 1e-5)

        a = self.parser.parse_args(["eval", "--out", "/tmp/d", "--run", "/tmp/r", "--no-released", "--camera", "v4", "--domain", "rubble", "--vae", "/tmp/vae"])
        self.assertEqual(a.cmd, "eval")
        self.assertTrue(a.no_released)
        self.assertEqual(a.camera, "v4")
        self.assertEqual(a.domain, "rubble")
        self.assertEqual(a.vae, "/tmp/vae")

        a = self.parser.parse_args([
            "infer", "--mode", "edit", "--out", "/tmp/d", "--save", "/tmp/s",
            "--box", "-1", "-1", "0", "1", "1", "2", "--strength", "0.9", "--seeds", "0", "1", "2",
            "--camera", "official", "--domain", "indoor",
        ])
        self.assertEqual(a.cmd, "infer")
        self.assertEqual(a.mode, "edit")
        self.assertEqual(a.box, [-1.0, -1.0, 0.0, 1.0, 1.0, 2.0])
        self.assertAlmostEqual(a.strength, 0.9)
        self.assertEqual(a.seeds, [0, 1, 2])

    def test_cli_negative_flags_and_missing_required(self) -> None:
        bad_argvs = [
            [],
            ["unknown-subcmd"],
            ["prepare"],  # missing --out
            ["prepare", "--out", "x", "--dedup-policy", "invalid_policy"],
            ["official", "--out", "x"],  # missing --stores
            ["latents"],  # missing --out
            ["pack"],  # missing --out
            ["train", "--out", "x", "--run", "y"],  # missing --steps
            ["train", "--out", "x", "--run", "y", "--steps", "10", "--arch", "xl"],
            ["train-vae", "--out", "x", "--run", "y"],  # missing --steps
            ["eval", "--out", "x"],  # missing --run
            ["eval", "--out", "x", "--run", "y", "--camera", "satellite"],
            ["infer"],  # missing --mode
            ["infer", "--mode", "teleport"],
            ["infer", "--mode", "recon", "--domain", "cyberpunk"],
            ["infer", "--mode", "edit", "--box", "1", "2", "3"],  # wrong box arity
        ]
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with contextlib.redirect_stderr(buf), self.assertRaises(SystemExit):
                    self.parser.parse_args(argv)

    def test_resolve_min_gaussians_and_gdit_discovery(self) -> None:
        self.assertEqual(common_mod.resolve_min_gaussians("rubble"), 50000)
        self.assertEqual(common_mod.resolve_min_gaussians("sciart"), 5000)
        self.assertEqual(common_mod.resolve_min_gaussians("whu_omvs"), 5000)
        self.assertEqual(common_mod.resolve_min_gaussians("matrixcity"), 5000)
        self.assertEqual(common_mod.resolve_min_gaussians("rubble,sciart"), 5000)
        self.assertEqual(common_mod.resolve_min_gaussians("all"), 5000)
        self.assertEqual(common_mod.resolve_min_gaussians("rubble", override=1234), 1234)
        self.assertEqual(common_mod.resolve_min_gaussians("sciart", override=0), 0)
        self.assertTrue((common_mod.GDIT / "configs/dit/gaussiandit_b.json").is_file())


class TestDataDedupStrictAndOfficial(unittest.TestCase):
    """Test sciart duplicate handling (workers=2), --strict-manifest, and official() against real full_A."""

    def _create_synthetic_v4_sciart(self, root: Path) -> None:
        manifest = {
            "meters_per_unit": 1.0,
            "grid": {
                "frame": {
                    "axes": ["right", "forward", "down"],
                    "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "translation_m": [0.0, 0.0, 0.0],
                }
            },
        }
        for idx, model_name in enumerate(("sciart_model_a", "sciart_model_b")):
            mdir = root / "subsets/3dgs" / model_name
            (mdir / "tiles/64m").mkdir(parents=True, exist_ok=True)
            (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for tile_idx, ply_name in enumerate(("tile_dup.ply", "tile_val.ply", "tile_test.ply", "tile_unlisted.ply")):
                _write_ply(
                    mdir / "tiles/64m" / ply_name,
                    n=64,
                    seed=100 + idx * 10 + tile_idx,
                    offset=(idx * 0.4, tile_idx * 0.3, 0.0),
                )

        # index.jsonl includes:
        # 1) Exact duplicate (sciart/tile_dup, sciart_model_a, tile_dup.ply) twice
        # 2) Distinct-model duplicate sharing gs_key=sciart/tile_dup (sciart_model_b, tile_dup.ply)
        # 3) Listed val & test tiles
        # 4) Unlisted tile (sciart/tile_unlisted) absent from mv8 manifests
        rows = [
            {"gs_key": "sciart/tile_dup", "tile": "tile_dup", "model": "sciart_model_a", "ply": "tile_dup.ply", "count": 64, "bounds_xy_m": [[0.0, 0.0], [10.0, 10.0]]},
            {"gs_key": "sciart/tile_dup", "tile": "tile_dup", "model": "sciart_model_a", "ply": "tile_dup.ply", "count": 64, "bounds_xy_m": [[0.0, 0.0], [10.0, 10.0]]},
            {"gs_key": "sciart/tile_dup", "tile": "tile_dup", "model": "sciart_model_b", "ply": "tile_dup.ply", "count": 64, "bounds_xy_m": [[0.5, 0.5], [10.5, 10.5]]},
            {"gs_key": "sciart/tile_val", "tile": "tile_val", "model": "sciart_model_a", "ply": "tile_val.ply", "count": 64, "bounds_xy_m": [[20.0, 0.0], [30.0, 10.0]]},
            {"gs_key": "sciart/tile_test", "tile": "tile_test", "model": "sciart_model_a", "ply": "tile_test.ply", "count": 64, "bounds_xy_m": [[40.0, 0.0], [50.0, 10.0]]},
            {"gs_key": "sciart/tile_unlisted", "tile": "tile_unlisted", "model": "sciart_model_a", "ply": "tile_unlisted.ply", "count": 64, "bounds_xy_m": [[60.0, 0.0], [70.0, 10.0]]},
        ]
        idx_file = root / "subsets/3dgs/index.jsonl"
        idx_file.parent.mkdir(parents=True, exist_ok=True)
        idx_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        mv8_dir = root / "subsets/mv8"
        mv8_dir.mkdir(parents=True, exist_ok=True)
        (mv8_dir / "train.jsonl").write_text(json.dumps({"dataset": "sciart", "gs_key": "sciart/tile_dup", "tile": "tile_dup"}) + "\n", encoding="utf-8")
        (mv8_dir / "val.jsonl").write_text(json.dumps({"dataset": "sciart", "gs_key": "sciart/tile_val", "tile": "tile_val"}) + "\n", encoding="utf-8")
        (mv8_dir / "test.jsonl").write_text(json.dumps({"dataset": "sciart", "gs_key": "sciart/tile_test", "tile": "tile_test"}) + "\n", encoding="utf-8")

    def test_prepare_sciart_duplicates_workers2_and_strict_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            v4_root = base / "v4"
            self._create_synthetic_v4_sciart(v4_root)

            # 1. Default (strict_manifest=False, dedup_policy="disambiguate", workers=2):
            #    - Exact duplicate dropped (1)
            #    - Distinct model duplicate disambiguated into 2 unique sids across workers=2 with zero temp collision
            #    - Unlisted tile assigned to train (train = 2 disambiguated + 1 unlisted = 3, val = 1, test = 1)
            out_default = base / "out_default"
            args_default = types.SimpleNamespace(
                root=str(v4_root),
                out=str(out_default),
                dataset="sciart",
                limit=None,
                min_gaussians=32,
                workers=2,
                strict_manifest=False,
                dedup_policy="disambiguate",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                data_mod.prepare(args_default)
            log = buf.getvalue()

            self.assertIn("[DUP] gs_key=sciart/tile_dup count=3", log)
            self.assertIn("[DUP] exact-drop", log)
            self.assertIn("[DUP] policy=disambiguate", log)
            self.assertIn("PREPARE OK train=3 val=1 test=1", log)
            self.assertEqual(list((out_default / "tmp").glob("*.ply")), [])

            records = [
                json.loads(l)
                for l in (out_default / "splits/records.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(records), 5)
            dup_records = [r for r in records if r["gs_key"] == "sciart/tile_dup"]
            self.assertEqual(len(dup_records), 2)
            self.assertEqual({r["model"] for r in dup_records}, {"sciart_model_a", "sciart_model_b"})
            self.assertEqual(len({r["sid"] for r in dup_records}), 2)

            tsv_rows = [
                l.split("\t")
                for l in (out_default / "splits/sources.tsv").read_text(encoding="utf-8").splitlines()[1:]
                if l.strip()
            ]
            self.assertEqual(len(tsv_rows), 5)
            self.assertTrue(all(r[2] == "sciart" for r in tsv_rows))
            self.assertIn("sciart_tile_unlisted", {r[0] for r in tsv_rows if r[1] == "train"})

            # 2. Strict manifest (strict_manifest=True, dedup_policy="first"):
            #    - Unlisted tile skipped (unlisted_skipped=1)
            #    - Distinct duplicate collapsed to first model (train = 1, val = 1, test = 1)
            out_strict = base / "out_strict"
            args_strict = types.SimpleNamespace(
                root=str(v4_root),
                out=str(out_strict),
                dataset="sciart",
                limit=None,
                min_gaussians=32,
                workers=1,
                strict_manifest=True,
                dedup_policy="first",
            )
            buf_strict = io.StringIO()
            with contextlib.redirect_stdout(buf_strict):
                data_mod.prepare(args_strict)
            log_strict = buf_strict.getvalue()

            self.assertIn("[DUP] policy=first", log_strict)
            self.assertIn("unlisted_skipped=1", log_strict)
            self.assertIn("PREPARE OK train=1 val=1 test=1", log_strict)
            strict_records = [
                json.loads(l)
                for l in (out_strict / "splits/records.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(strict_records), 3)
            self.assertNotIn("sciart/tile_unlisted", {r["gs_key"] for r in strict_records})

    def test_official_zero_train_failure_and_fallback_split_against_real_full_a(self) -> None:
        splits_dir = REAL_GDIT_ROOT / "assets/splits/full_A"
        self.assertTrue(splits_dir.is_dir(), f"Missing real full_A splits at {splits_dir}")
        val_ids = [l.strip() for l in (splits_dir / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        test_ids = [l.strip() for l in (splits_dir / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            store_a = base / "store_a"
            store_b = base / "store_b"
            # Simulate the real 0-train situation: 2 test scenes, 1 val scene, 1 unmatched scene across 2 stores
            _build_mini_store(store_a, test_ids[0], domain="arkitscenes", seed=1)
            _build_mini_store(store_a, val_ids[0], domain="arkitscenes", seed=2)
            _build_mini_store(store_b, test_ids[1], domain="arkitscenes", seed=3)
            _build_mini_store(store_b, "unmatched_custom_scene_000", domain="custom", seed=4)

            # 1. Without --fallback-split: must fail with actionable 0-train diagnostic
            out_fail = base / "official_fail"
            args_fail = types.SimpleNamespace(
                out=str(out_fail),
                stores=[str(store_a), str(store_b)],
                splits_dir=None,  # uses default GDIT / "assets/splits/full_A"
                fallback_split=False,
                workers=1,
            )
            buf_fail = io.StringIO()
            with contextlib.redirect_stdout(buf_fail), self.assertRaises(SystemExit) as ctx:
                data_mod.official(args_fail)
            err_msg = str(ctx.exception)
            out_log = buf_fail.getvalue()
            self.assertIn("matched={'train': 0, 'val': 1, 'test': 2}", out_log)
            self.assertIn("unmatched_custom_scene_000", out_log)
            self.assertIn("InteriorGS", err_msg)
            self.assertIn("--fallback-split", err_msg)

            # 2. With --fallback-split: merges stores, prints loud smoke-test warning, builds manifests, succeeds
            out_ok = base / "official_smoke"
            args_ok = types.SimpleNamespace(
                out=str(out_ok),
                stores=[str(store_a), str(store_b)],
                splits_dir=None,
                fallback_split=True,
                workers=1,
            )
            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                data_mod.official(args_ok)
            log_ok = buf_ok.getvalue()
            self.assertIn("WARNING: FALLBACK SPLIT FOR PIPELINE SMOKE TEST ONLY", log_ok)
            self.assertIn("OFFICIAL OK train=2 val=1 test=1", log_ok)
            for sp in ("train", "val", "test"):
                self.assertTrue((out_ok / f"manifests/{sp}.jsonl").is_file())


class TestFinetuneAndVAEFreeze(unittest.TestCase):
    """Test --scratch config generation (b & l), step-0 checkpoint creation on CPU, and VAE decoder-only freeze."""

    def test_scratch_and_pretrained_configs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            (out_dir / "latents/packed/val").mkdir(parents=True)
            (out_dir / "latents/packed/val/index.json").write_text(
                json.dumps({"sources": [{"source_id": "s0"}, {"source_id": "s1"}]}),
                encoding="utf-8",
            )

            for arch, (expected_w, expected_d) in (("b", (1024, 16)), ("l", (1280, 20))):
                _, model_cfg = finetune_mod.load_model_config(arch)
                a = types.SimpleNamespace(out=str(out_dir), steps=5000, scratch=True, arch=arch, lr=None, batch_tokens=8192, workers=2)
                cfg = finetune_mod.make_config(a, model_cfg)
                merged = config_from_dict(cfg)
                self.assertEqual(merged["model"]["width"], expected_w)
                self.assertEqual(merged["model"]["depth"], expected_d)
                self.assertEqual(merged["model"]["token_dim"], 4104)
                self.assertAlmostEqual(merged["optim"]["lr"], 1e-4)
                self.assertEqual(merged["val_scenes"], 2)

            a_ft = types.SimpleNamespace(out=str(out_dir), steps=2000, scratch=False, arch="b", lr=None, batch_tokens=4096, workers=2)
            cfg_ft = finetune_mod.make_config(a_ft, {"token_dim": 72, "width": 64, "depth": 2, "head_dim": 32})
            self.assertAlmostEqual(cfg_ft["optim"]["lr"], 2e-5)

    def test_initial_checkpoint_creation_and_scratch_no_init_on_cpu(self) -> None:
        tiny_model_cfg = {"token_dim": 72, "width": 64, "depth": 2, "head_dim": 32, "t_shift": 6.0, "flag_weight": 16.0}
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            init_dir = base / "released_tiny_dit"
            tiny_dit = build_model(tiny_model_cfg)
            with torch.no_grad():
                tiny_dit.out.weight.normal_(std=0.02)
            tiny_dit.save_pretrained(init_dir, latent_map={"mean": [0.0] * 8, "scale": 1.0})

            out_dir = base / "data"
            (out_dir / "latents/packed/val").mkdir(parents=True)
            (out_dir / "latents/packed/val/index.json").write_text(json.dumps({"sources": [{"source_id": "v0"}]}), encoding="utf-8")

            a_ft = types.SimpleNamespace(
                out=str(out_dir),
                run=str(base / "run_ft"),
                init=str(init_dir),
                scratch=False,
                arch="b",
                steps=10,
                lr=None,
                batch_tokens=256,
                workers=0,
            )
            cfg = finetune_mod.make_config(a_ft, tiny_model_cfg)
            ckpt_path = base / "init.pt"
            finetune_mod.initial_checkpoint(ckpt_path, init_dir, cfg, device="cpu")
            self.assertTrue(ckpt_path.is_file())

            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ck["step"], 0)
            self.assertEqual(ck["restarts"], -1)
            self.assertEqual(len(ck["opt"]["param_groups"]), 2)

            # Verify exact parameter-group compatibility with gaussiandit.dit.trainer's AdamW
            full = config_from_dict(cfg)
            fresh = build_model(full["model"])
            fresh.load_state_dict(ck["model"])
            decay = [p for _, p in fresh.named_parameters() if p.requires_grad and p.ndim >= 2]
            other = [p for _, p in fresh.named_parameters() if p.requires_grad and p.ndim < 2]
            opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.0}, {"params": other, "weight_decay": 0.0}], lr=2e-5)
            opt.load_state_dict(ck["opt"])
            for k, v in tiny_dit.state_dict().items():
                self.assertTrue(torch.allclose(fresh.state_dict()[k], v))

            # Verify finetune() with --scratch does NOT create init.pt and passes resume=None to train()
            run_scratch = base / "run_scratch"
            a_sc = types.SimpleNamespace(
                out=str(out_dir),
                run=str(run_scratch),
                init=None,
                scratch=True,
                arch="b",
                steps=20,
                lr=None,
                batch_tokens=1024,
                workers=0,
            )
            with mock.patch("gaussiandit.dit.trainer.train", return_value="interrupted") as mock_train:
                finetune_mod.finetune(a_sc)
                mock_train.assert_called_once()
                _, called_run, called_resume = mock_train.call_args[0]
                self.assertEqual(Path(called_run), run_scratch.resolve())
                self.assertIsNone(called_resume)
                self.assertFalse((run_scratch / "init.pt").exists())

    def test_vae_decoder_only_freeze_and_make_vae_config(self) -> None:
        class DummyVAE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(nn.Linear(16, 16), nn.BatchNorm1d(16))
                self.encoder = nn.Sequential(nn.Linear(16, 8), nn.LayerNorm(8))
                self.decoder = nn.Sequential(nn.Linear(8, 14), nn.Linear(14, 14))

        vae = DummyVAE()
        stats_dec = finetune_mod.configure_vae_trainable(vae, decoder_only=True)
        self.assertEqual(stats_dec["backbone"]["trainable"], 0)
        self.assertEqual(stats_dec["encoder"]["trainable"], 0)
        self.assertGreater(stats_dec["decoder"]["trainable"], 0)
        self.assertFalse(vae.backbone.training)
        self.assertFalse(vae.encoder.training)

        stats_full = finetune_mod.configure_vae_trainable(vae, decoder_only=False)
        self.assertEqual(stats_full["backbone"]["trainable"], 0)
        self.assertGreater(stats_full["encoder"]["trainable"], 0)
        self.assertGreater(stats_full["decoder"]["trainable"], 0)

        with tempfile.TemporaryDirectory() as td:
            a = types.SimpleNamespace(out=td, steps=400, lr=1e-5)
            base_cfg = {"world_size": 4, "data": {}, "optim": {}, "schedule": {}}
            rows = [{"domain": "rubble", "units": [1, 2, 3]}, {"domain": "sciart", "units": [1]}]
            vcfg = finetune_mod.make_vae_config(a, base_cfg, rows)
            self.assertEqual(vcfg["world_size"], 1)
            self.assertAlmostEqual(vcfg["data"]["domain_probabilities"]["rubble"], 0.75)
            self.assertAlmostEqual(vcfg["data"]["domain_probabilities"]["sciart"], 0.25)
            self.assertGreater(vcfg["schedule"]["backbone_frozen"], 400)


class TestCamerasAndMetrics(unittest.TestCase):
    """Test V4 camera similarity transform projection invariance, det(R)==+1, load_v4_cameras, and metrics."""

    def test_similarity_transform_projection_invariance_and_det_preservation(self) -> None:
        # Non-trivial SO(3) rotation + z-down flip F = diag([1, -1, -1]) + rubble-like scale s=20.883 + meta_translation
        ang = np.deg2rad(37.0)
        cz, sz = np.cos(ang), np.sin(ang)
        R_raw = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        manifest = {
            "meters_per_unit": 20.883,
            "grid": {
                "frame": {
                    "axes": ["right", "forward", "down"],
                    "rotation": R_raw.tolist(),
                    "translation_m": [12.5, -7.25, 3.4],
                }
            },
        }
        s, R, t = cameras_mod.transform_of(manifest)
        self.assertAlmostEqual(s, 20.883)
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-12))
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)

        # Build an arbitrary raw OpenCV camera pose (det(R_c) = +1) looking at raw 3D points
        eye_raw = np.array([1.5, -2.2, -0.8], dtype=np.float64)
        target_raw = np.array([0.2, 0.4, 0.5], dtype=np.float64)
        w2c_raw = cameras_mod.look_at(eye_raw, target_raw, up=(0.0, 0.0, -1.0))
        c2w_raw = np.linalg.inv(w2c_raw)
        self.assertAlmostEqual(float(np.linalg.det(c2w_raw[:3, :3])), 1.0, places=12)

        K = np.array([[525.0, 0.0, 258.5], [0.0, 518.0, 251.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rng = np.random.default_rng(42)
        pts_raw = target_raw[None, :] + rng.uniform(-0.4, 0.4, size=(50, 3))
        uv_raw, z_raw = cameras_mod.project_points(pts_raw, c2w_raw, K, is_c2w=True)
        self.assertTrue(np.all(z_raw > 0.2))

        # Transform both 3DGS means and c2w into the translated store frame (+ meta["translation"])
        meta_translation = np.array([-14.2, 8.9, -2.1], dtype=np.float64)
        pts_store = s * (pts_raw @ R.T) + t + meta_translation
        c2w_store = cameras_mod.transform_c2w_to_store(c2w_raw, s=s, R=R, t=t, meta_translation=meta_translation)

        self.assertTrue(np.allclose(c2w_store[:3, :3].T @ c2w_store[:3, :3], np.eye(3), atol=1e-12))
        self.assertAlmostEqual(float(np.linalg.det(c2w_store[:3, :3])), 1.0, places=12)

        uv_store, z_store = cameras_mod.project_points(pts_store, c2w_store, K, is_c2w=True)
        self.assertTrue(np.allclose(uv_store, uv_raw, atol=1e-9))
        self.assertTrue(np.allclose(z_store, s * z_raw, rtol=1e-9, atol=1e-9))

    def test_load_v4_cameras_with_disambiguated_sid_and_records_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            v4_root = base / "v4"
            out_dir = base / "prepared"
            sid = "sciart_tile_01__model_b"

            manifest = {
                "meters_per_unit": 2.5,
                "grid": {
                    "frame": {
                        "axes": ["right", "forward", "down"],
                        "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        "translation_m": [1.0, 2.0, -3.0],
                    }
                },
            }
            mdir = v4_root / "subsets/3dgs/model_b"
            mdir.mkdir(parents=True)
            (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            eye_raw = np.array([0.0, -3.0, -1.0], dtype=np.float64)
            tgt_raw = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            c2w_raw = np.linalg.inv(cameras_mod.look_at(eye_raw, tgt_raw, up=(0.0, 0.0, -1.0)))
            K = [[400.0, 0.0, 256.0], [0.0, 400.0, 256.0], [0.0, 0.0, 1.0]]

            img_rel = "images/sciart/frame_000.png"
            img_full = v4_root / img_rel
            img_full.parent.mkdir(parents=True)
            from PIL import Image
            Image.fromarray(np.full((512, 512, 3), 180, dtype=np.uint8)).save(img_full)

            mv8_dir = v4_root / "subsets/mv8"
            mv8_dir.mkdir(parents=True)
            mv_row = {
                "dataset": "sciart",
                "gs_key": "sciart/tile_01",
                "tile": "tile_01",
                "views": [{"frame": "f0", "c2w": c2w_raw.tolist(), "K": K, "image": img_rel, "width": 512, "height": 512}],
            }
            (mv8_dir / "test.jsonl").write_text(json.dumps(mv_row) + "\n", encoding="utf-8")

            s, R, t = cameras_mod.transform_of(manifest)
            pts_raw = np.random.default_rng(7).uniform(-0.5, 0.5, size=(32, 3))
            pts_metric = (s * (pts_raw @ R.T) + t).astype(np.float32)
            meta_trans = np.array([-1.0, 2.0, 3.0], dtype=np.float64)

            scene_store = out_dir / "store" / sid
            (scene_store / "gaussians").mkdir(parents=True)
            (scene_store / "meta.json").write_text(json.dumps({"translation": meta_trans.tolist(), "domain": "sciart"}), encoding="utf-8")
            np.save(scene_store / "gaussians/means.npy", pts_metric)

            (out_dir / "splits").mkdir(parents=True)
            rec = {"sid": sid, "gs_key": "sciart/tile_01", "tile": "tile_01", "model": "model_b", "split": "test", "dataset": "sciart"}
            (out_dir / "splits/records.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

            cams = cameras_mod.load_v4_cameras(v4_root, sid, store_dir=scene_store, max_views=2)
            self.assertEqual(len(cams), 1)
            cam = cams[0]
            self.assertEqual(cam["image_path"], img_full)
            uv_raw, _ = cameras_mod.project_points(pts_raw, c2w_raw, K, is_c2w=True)
            uv_st, _ = cameras_mod.project_points(pts_metric + meta_trans, cam["c2w"], cam["K"], is_c2w=True)
            self.assertTrue(np.allclose(uv_st, uv_raw, atol=1e-4))

    def test_compute_image_metrics_psnr_and_yellow_bias(self) -> None:
        ref = np.full((32, 32, 3), 0.5, dtype=np.float32)
        identical = cameras_mod.compute_image_metrics(ref, ref)
        self.assertAlmostEqual(identical["psnr_db"], 100.0, places=4)
        self.assertAlmostEqual(identical["yellow_bias"], 0.0, places=7)

        # Constant 0.1 shift across all channels -> MSE = 0.01 -> PSNR = 20 dB, yellow_bias = 0
        neutral_shift = np.clip(ref + 0.1, 0.0, 1.0)
        m_neutral = cameras_mod.compute_image_metrics(neutral_shift, ref)
        self.assertAlmostEqual(m_neutral["psnr_db"], 20.0, places=4)
        self.assertAlmostEqual(m_neutral["l1"], 0.1, places=5)
        self.assertAlmostEqual(m_neutral["yellow_bias"], 0.0, places=6)

        # Warm yellow shift: R +0.12, G +0.08, B -0.10 -> yellow_bias = (0.12 + 0.08)/2 - (-0.10) = +0.20
        yellow_pred = ref.copy()
        yellow_pred[..., 0] += 0.12
        yellow_pred[..., 1] += 0.08
        yellow_pred[..., 2] -= 0.10
        m_yellow = cameras_mod.compute_image_metrics(yellow_pred, ref)
        self.assertGreater(m_yellow["yellow_bias"], 0.19)
        self.assertAlmostEqual(m_yellow["yellow_bias"], 0.20, places=5)

        # Cool blue shift -> negative yellow_bias
        blue_pred = ref.copy()
        blue_pred[..., 2] += 0.15
        m_blue = cameras_mod.compute_image_metrics(blue_pred, ref)
        self.assertLess(m_blue["yellow_bias"], -0.14)


class TestContractsAdapter(unittest.TestCase):
    """Test uni3d.contracts positive pipeline probes and negative layout/varlen seam probes."""

    def _make_cameras(self, batch: int = 2, views: int = 2, h: int = 24, w: int = 32) -> adapter_mod.Cameras:
        eye = np.array([1.8, -1.8, 1.2], dtype=np.float64)
        tgt = np.array([0.0, 0.0, 0.3], dtype=np.float64)
        c2w_single = torch.tensor(np.linalg.inv(cameras_mod.look_at(eye, tgt)), dtype=torch.float32)
        c2w = c2w_single.view(1, 1, 4, 4).expand(batch, views, 4, 4).contiguous()
        K_single = torch.tensor([[28.0, 0.0, w / 2.0], [0.0, 28.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        K = K_single.view(1, 1, 3, 3).expand(batch, views, 3, 3).contiguous()
        return adapter_mod.Cameras(c2w=c2w, K=K, image_hw=(h, w)).validate()

    def test_positive_probe_latent_bundle_denoiser_decoded_scene(self) -> None:
        B, V, N, F_cell = 2, 2, 8, 8
        token_dim = 8 * F_cell + 8  # 72
        cams = self._make_cameras(batch=B, views=V, h=16, w=20)

        compressor = adapter_mod.GaussianVAECompressor(encoder_dim=32, latent_dim=F_cell, probe_tokens=N)
        denoiser = adapter_mod.GaussianDiTDenoiser(token_dim=token_dim, width=64, depth=2, head_dim=32)
        renderer = adapter_mod.GaussianSplatRenderer(compressor=compressor, use_gsplat=False)

        self.assertIsInstance(compressor, adapter_mod.LatentCompressor)
        self.assertIsInstance(denoiser, adapter_mod.Denoiser)
        self.assertIsInstance(renderer, adapter_mod.Renderer)
        self.assertEqual(denoiser.axes.layout, adapter_mod.Layout.TOKEN_SET)
        self.assertEqual(denoiser.axes.param, adapter_mod.Param.X0)
        self.assertTrue(denoiser.axes.varlen)

        feats = adapter_mod.FeatureBundle(
            tokens=torch.randn(B, V, 16, 32, requires_grad=True),
            grid_hw=(4, 4),
            axes=adapter_mod.make_gdit_axes(),
        )
        z_t = compressor.encode(feats, cams)
        self.assertEqual(z_t.x.shape, (B, N, token_dim))

        known_mask = torch.zeros(B, N, dtype=torch.bool)
        known_mask[:, :2] = True
        ctx = adapter_mod.LatentBundle(x=torch.randn(B, N, token_dim), axes=denoiser.axes, mask=known_mask)
        pos = adapter_mod.default_block_positions(B, N)
        cond = adapter_mod.CondBundle(axes=denoiser.axes, ctx_latent=ctx, pos=pos, cams=cams)
        t = torch.tensor([0.6, 0.3], dtype=torch.float32)

        x0_hat = denoiser(z_t, t, cond)
        self.assertEqual(x0_hat.shape, (B, N, token_dim))
        clean_bundle = adapter_mod.LatentBundle(x=x0_hat, axes=compressor.axes).validate()

        scene = renderer(clean_bundle, cams, pos=pos)
        self.assertIsInstance(scene, adapter_mod.DecodedScene)
        assert scene.rgb is not None and scene.gaussians is not None
        self.assertEqual(scene.rgb.shape, (B, V, 3, 16, 20))
        self.assertTrue(bool((scene.rgb >= 0.0).all() and (scene.rgb <= 1.0).all()))
        self.assertEqual(scene.gaussians["means"].shape, (B, N * 8, 3))

        loss = scene.rgb.mean() + x0_hat.square().mean()
        loss.backward()
        self.assertIsNotNone(feats.tokens.grad)

    def test_negative_probes_layout_grid_and_varlen_mismatch_raise_value_error(self) -> None:
        token_dim = 72
        cams = self._make_cameras(batch=1, views=1, h=16, w=16)
        compressor = adapter_mod.GaussianVAECompressor(encoder_dim=32, latent_dim=8, probe_tokens=4)
        denoiser = adapter_mod.GaussianDiTDenoiser(token_dim=token_dim, width=64, depth=1, head_dim=32)
        renderer = adapter_mod.GaussianSplatRenderer(compressor=compressor, use_gsplat=False)

        grid_axes = adapter_mod.Axes(layout=adapter_mod.Layout.GRID, patch_stride=14, patchify="encoder", varlen=True)
        grid_bundle = adapter_mod.LatentBundle(x=torch.randn(1, 1, token_dim, 2, 2), axes=grid_axes).validate()
        valid_cond = adapter_mod.CondBundle(axes=denoiser.axes)
        t = torch.tensor([0.5], dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            denoiser(grid_bundle, t, valid_cond)

        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            compressor.decode(grid_bundle, cams)

        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            renderer(grid_bundle, cams)

        grid_cond = adapter_mod.CondBundle(axes=grid_axes)
        tok_bundle = adapter_mod.LatentBundle(x=torch.randn(1, 4, token_dim), axes=denoiser.axes)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            denoiser(tok_bundle, t, grid_cond)

        fixed_axes = adapter_mod.Axes(layout=adapter_mod.Layout.TOKEN_SET, patch_stride=14, patchify="neck", varlen=False)
        fixed_bundle = adapter_mod.LatentBundle(x=torch.randn(1, 4, token_dim), axes=fixed_axes)
        with self.assertRaisesRegex(ValueError, "varlen mismatch"):
            denoiser(fixed_bundle, t, valid_cond)


class TestLatentsAndInferHelpers(unittest.TestCase):
    """Test latents.py stats/sharding logic and infer.py validation, camera selection, and partial_noise_sample."""

    def test_latents_sharding_and_scratch_recompute_stats_and_pack(self) -> None:
        rows = [{"source_id": f"scene_{i:02d}"} for i in range(7)]
        shards = [latents_mod.shard_manifest_rows(rows, rank=r, world_size=3) for r in range(3)]
        flat = [r["source_id"] for s in shards for r in s]
        self.assertEqual(sorted(flat), [r["source_id"] for r in rows])
        self.assertEqual(len(set(flat)), 7)
        with self.assertRaises(ValueError):
            latents_mod.shard_manifest_rows(rows, rank=3, world_size=3)
        with self.assertRaises(ValueError):
            latents_mod.shard_manifest_rows(rows, rank=0, world_size=0)

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            lat_dir = data_dir / "latents"
            (data_dir / "manifests").mkdir(parents=True)
            for idx, sp in enumerate(("train", "val", "test")):
                sid = f"{sp}_scene_0"
                (data_dir / f"manifests/{sp}.jsonl").write_text(json.dumps({"source_id": sid}) + "\n", encoding="utf-8")
                _write_synthetic_latent_npz(lat_dir / sp / f"{sid}.npz", sid=sid, split=sp, latent_dim=8, seed=idx + 10)

            ok, summary, errors = latents_mod.check_latents_complete(data_dir)
            self.assertTrue(ok)
            self.assertEqual(errors, [])
            self.assertEqual(summary["train"], (1, 1))

            # 1) Default finetune mode writes released latent_map.npz
            called = []
            def _fake_released(path: Path) -> None:
                called.append(path)
                LatentMap(np.zeros(8, dtype=np.float64), 9.25).save(path)

            mode = latents_mod.prepare_latent_map(lat_dir, scratch_stats=False, recompute_stats=False, save_released_fn=_fake_released)
            self.assertEqual(mode, "released")
            self.assertEqual(len(called), 1)
            self.assertAlmostEqual(LatentMap.load(lat_dir / "latent_map.npz").scale, 9.25)

            # 2) scratch_stats=True + recompute_stats=True deletes stale map and pack() fits fresh train stats
            a_pack = types.SimpleNamespace(out=str(data_dir), scratch_stats=True, recompute_stats=True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                latents_mod.pack(a_pack)
            self.assertIn("LATENTS OK", buf.getvalue())
            fitted = LatentMap.load(lat_dir / "latent_map.npz")
            self.assertNotAlmostEqual(fitted.scale, 9.25)
            self.assertTrue((lat_dir / "packed/train/index.json").is_file())

    def test_infer_validation_scene_resolution_cameras_and_partial_noise_sample(self) -> None:
        # 1. Argument validation positive & negative
        infer_mod.validate_infer_args(types.SimpleNamespace(mode="unconditional", strength=0.8, box=None, sample_steps=10, max_tokens=256))
        infer_mod.validate_infer_args(types.SimpleNamespace(mode="complete", out="/tmp/d", strength=0.8, box=(-1, -1, 0, 1, 1, 2), sample_steps=10, max_tokens=256))

        for bad in (
            types.SimpleNamespace(mode="bad"),
            types.SimpleNamespace(mode="unconditional", strength=0.0),
            types.SimpleNamespace(mode="unconditional", strength=1.2),
            types.SimpleNamespace(mode="unconditional", strength=0.8, box=(1, 0, 0, 0, 1, 1)),
            types.SimpleNamespace(mode="complete", out=None, strength=0.8),
            types.SimpleNamespace(mode="edit", out=None, ply=None, strength=0.8),
            types.SimpleNamespace(mode="recon", out=None, ply=None, strength=0.8),
        ):
            with self.assertRaises(ValueError):
                infer_mod.validate_infer_args(bad)

        # 2. resolve_scene_index with both str list and PackedScenes dict list
        dict_sources = [{"source_id": "rubble_00"}, {"source_id": "rubble_01"}]
        self.assertEqual(infer_mod.resolve_scene_index(dict_sources, "1"), 1)
        self.assertEqual(infer_mod.resolve_scene_index(dict_sources, "rubble_01"), 1)
        with self.assertRaises(ValueError):
            infer_mod.resolve_scene_index(dict_sources, "missing_id")
        with self.assertRaises(ValueError):
            infer_mod.resolve_scene_index(dict_sources, 5)

        # 3. Camera selection fallback to synthetic orbit cameras + resolve_checkpoint_path
        pts = np.array([[-1.0, -1.0, 0.0], [1.0, 1.0, 2.0]], dtype=np.float32)
        a_cam = types.SimpleNamespace(camera="auto", v4_root="/nonexistent_v4_path", domain="rubble", dist=None)
        cams, src = infer_mod.select_cameras(a_cam, sid="nonexistent_scene", scene_means=pts, max_views=3)
        self.assertEqual(src, "synthetic")
        self.assertEqual(len(cams), 3)
        self.assertEqual(cams[0]["viewmat"].shape, (4, 4))

        with tempfile.TemporaryDirectory() as td_ck:
            run_ck = Path(td_ck) / "dit_run"
            (run_ck / "checkpoints").mkdir(parents=True)
            pt_file = run_ck / "checkpoints/step_0000200.pt"
            pt_file.write_bytes(b"stub")
            (run_ck / "latest.json").write_text(json.dumps({"checkpoint": "checkpoints/step_0000200.pt"}), encoding="utf-8")
            self.assertEqual(Path(infer_mod.resolve_checkpoint_path(run_ck)), pt_file)

            vae_run = Path(td_ck) / "vae_run"
            (vae_run / "vae").mkdir(parents=True)
            (vae_run / "vae/config.json").write_text("{}", encoding="utf-8")
            (vae_run / "vae/model.safetensors").write_bytes(b"stub")
            self.assertEqual(Path(infer_mod.resolve_checkpoint_path(vae_run, prefer_subdir="vae")), vae_run / "vae")

        # 4. box_token_mask & partial_noise_sample on CPU with real tiny DiT
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            lat_root = Path(td)
            _write_synthetic_latent_npz(lat_root / "test/s0.npz", sid="s0", split="test", latent_dim=8, seed=99)
            lmap = LatentMap(np.zeros(8, dtype=np.float64), 1.0)
            pack_split(lat_root / "test", lat_root / "packed/test", lmap)
            packed = PackedScenes(lat_root / "packed/test")
            sample = sample_scene(packed, 0, np.random.default_rng(0), SampleConfig(max_tokens=64, random_phase=False))
            del packed
            gc.collect()
            batch = collate([sample])

            pos = batch["pos"].numpy()
            mid_x = float(np.median(pos[:, 0]))
            box = (mid_x - 10.0, -100.0, -100.0, mid_x, 100.0, 100.0)
            mask = infer_mod.box_token_mask(pos, box)
            self.assertTrue(mask.any() and (~mask).any())

            tiny_dit = build_model({"token_dim": 72, "width": 64, "depth": 2, "head_dim": 32, "t_shift": 6.0})
            with torch.no_grad():
                tiny_dit.out.weight.normal_(std=0.02)
            edited = infer_mod.partial_noise_sample(
                tiny_dit,
                batch,
                edit_mask=mask,
                strength=0.8,
                steps=4,
                seed=7,
                device="cpu",
            )
            x0_np = batch["x0"].float().numpy()
            self.assertEqual(edited.shape, x0_np.shape)
            self.assertTrue(np.allclose(edited[~mask], x0_np[~mask], atol=1e-6))
            self.assertFalse(np.allclose(edited[mask], x0_np[mask], atol=1e-4))


class TestEvaluateSplicingAndCameraWindow(unittest.TestCase):
    """Test evaluate.py full-tile background latent splicing, camera scoring, and frustum-aligned window."""

    def _build_large_tile_packed_store(self, root: Path, latent_dim: int = 8) -> tuple[PackedScenes, LatentMap]:
        rng = np.random.default_rng(2026)
        # Create occupied cells across a wide XY grid [0..22] x [0..22] x [0..2] with sparse gaps so some subcells are empty
        coords_list = []
        for x in range(0, 23, 2):
            for y in range(0, 23, 2):
                for z in (0, 1):
                    coords_list.append([x, y, z])
                    if (x + y) % 4 == 0:
                        coords_list.append([x + 1, y, z])
        coords32 = np.asarray(coords_list, dtype=np.int32)
        z = rng.normal(loc=0.35, scale=1.25, size=(len(coords32), latent_dim)).astype(np.float16)
        occ8 = np.full((len(coords32), 8), 255, dtype=np.uint8)
        meta = dict(
            source_id="rubble_tile_wide",
            domain="rubble",
            split="test",
            cell=0.32,
            dense_margin=1,
            origin=[-5.12, -5.12, -1.28],
            root_size=2.56,
        )
        npz_path = root / "test/rubble_tile_wide.npz"
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, coords32=coords32, z=z, occ8=occ8, meta=json.dumps(meta))

        lmap = LatentMap(mean=np.linspace(-0.4, 0.4, latent_dim, dtype=np.float64), scale=1.4)
        pack_split(root / "test", root / "packed/test", lmap)
        return PackedScenes(root / "packed/test"), lmap

    def test_splice_window_x0_roundtrip_masked_context_and_modified_tokens(self) -> None:
        from gaussiandit.dit.tokens import SUBS, robust_box

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            packed, lmap = self._build_large_tile_packed_store(Path(td), latent_dim=8)
            try:
                src_info = packed.sources[0]
                a0, cnt = int(src_info["start"]), int(src_info["count"])
                all_coords = np.asarray(packed.cells[a0:a0 + cnt], dtype=np.int64)
                all_feats = np.asarray(packed.feats[a0:a0 + cnt])
                all_occ = np.asarray(packed.occupied[a0:a0 + cnt], dtype=bool)
                r_lo, r_hi, _ = robust_box(all_coords, all_occ, 0.005, int(src_info.get("dense_margin", 1)))
                inside = np.all((all_coords >= r_lo) & (all_coords <= r_hi), axis=1)
                expected_tile_coords = all_coords[inside]
                expected_tile_z = lmap.decode(all_feats[inside].astype(np.float32)).astype(np.float16)
                expected_map = {tuple(c.tolist()): expected_tile_z[idx] for idx, c in enumerate(expected_tile_coords)}

                # Crop a small 16-token sub-window (strict subset of the 288+ block tile), with non-zero phase
                rng = np.random.default_rng([777, 0])
                s = sample_scene(packed, 0, rng, SampleConfig(max_tokens=16, random_phase=True))
                batch = collate([s])
                x0 = batch["x0"].numpy().astype(np.float32)
                meta = batch["meta"][0]

                win_cells = (
                    2 * np.asarray(meta["blocks"], dtype=np.int64)[:, None, :]
                    + SUBS[None]
                    - np.asarray(meta["phase"], dtype=np.int64)[None, None]
                    + np.asarray(meta["lo"], dtype=np.int64)[None, None]
                ).reshape(-1, 3)
                win_set = {tuple(c.tolist()) for c in win_cells}
                outside_expected = set(expected_map) - win_set
                inside_expected = set(expected_map) & win_set
                self.assertGreater(len(outside_expected), 50)
                self.assertGreater(len(inside_expected), 4)

                # 1. Exact x0 round-trip: zero duplicates, zero missing outside or window cells, exact decoded z
                cells_x0, z_x0 = evaluate_mod.splice_window_into_tile_latents(packed, 0, x0, meta, lmap, cam=None)
                tuples_x0 = [tuple(c.tolist()) for c in cells_x0]
                self.assertEqual(len(tuples_x0), len(set(tuples_x0)), "Duplicate cells in x0 splice")
                self.assertEqual(set(tuples_x0), set(expected_map), "x0 splice cell set differs from full tile")
                for c_tup, z_vec in zip(tuples_x0, z_x0):
                    self.assertTrue(np.allclose(z_vec, expected_map[c_tup], atol=1e-3))

                # 2. Masked context (`tok_masked[unknown, -8:] = -1.0`): carves out unknown cells, keeps outside & known
                present_tok_indices = np.flatnonzero((x0[:, -8:] > 0).any(axis=1))
                self.assertGreaterEqual(len(present_tok_indices), 2)
                unknown_mask = np.zeros(len(x0), dtype=bool)
                unknown_mask[present_tok_indices[: max(1, len(present_tok_indices) // 2)]] = True

                unknown_win_cells = (
                    2 * np.asarray(meta["blocks"][unknown_mask], dtype=np.int64)[:, None, :]
                    + SUBS[None]
                    - np.asarray(meta["phase"], dtype=np.int64)[None, None]
                    + np.asarray(meta["lo"], dtype=np.int64)[None, None]
                ).reshape(-1, 3)
                carved_set = set(expected_map) & {tuple(c.tolist()) for c in unknown_win_cells}
                self.assertGreater(len(carved_set), 0)

                tok_masked = x0.copy()
                tok_masked[unknown_mask, -8:] = -1.0
                cells_masked, _ = evaluate_mod.splice_window_into_tile_latents(packed, 0, tok_masked, meta, lmap, cam=None)
                tuples_masked = [tuple(c.tolist()) for c in cells_masked]
                self.assertEqual(len(tuples_masked), len(set(tuples_masked)))
                self.assertEqual(set(tuples_masked), set(expected_map) - carved_set)
                self.assertTrue(outside_expected.issubset(set(tuples_masked)))

                # 3. Modified tokens: deletes flag<0 cells and inserts newly activated subcells with new features
                tok_mod = tok_masked.copy()
                u0 = int(np.flatnonzero(unknown_mask)[0])
                tok_mod[u0, :8] = 3.25
                tok_mod[u0, -8] = 1.0  # activate subcell 0 only in block u0
                new_cell = tuple(
                    (2 * np.asarray(meta["blocks"][u0], dtype=np.int64) + SUBS[0] - np.asarray(meta["phase"]) + np.asarray(meta["lo"])).tolist()
                )
                cells_mod, z_mod = evaluate_mod.splice_window_into_tile_latents(packed, 0, tok_mod, meta, lmap, cam=None)
                map_mod = {tuple(c.tolist()): z_mod[idx] for idx, c in enumerate(cells_mod)}
                self.assertEqual(len(map_mod), len(cells_mod))
                self.assertIn(new_cell, map_mod)
                expected_new_z = lmap.decode(np.full((1, 8), 3.25, dtype=np.float32)).astype(np.float16)[0]
                self.assertTrue(np.allclose(map_mod[new_cell], expected_new_z, atol=1e-3))
                self.assertTrue(outside_expected.issubset(set(map_mod)))

                # 4. Frustum + halo pruning vs <64-cell unpruned fallback
                away_cam = cameras_mod.build_synthetic_camera(
                    np.zeros((1, 3)),
                    target=np.array([-500.0, -500.0, 0.0]),
                    dist=10.0,
                )
                away_cam["c2w"][:3, 3] = np.array([-490.0, -490.0, 5.0], dtype=np.float32)
                away_cam["viewmat"] = np.linalg.inv(away_cam["c2w"].astype(np.float64)).astype(np.float32)
                cells_fallback, _ = evaluate_mod.splice_window_into_tile_latents(
                    packed, 0, x0, meta, lmap, cam=away_cam, halo_m=2.0
                )
                self.assertEqual(len(cells_fallback), len(cells_x0))
            finally:
                del packed
                gc.collect()

    def test_camera_scoring_aligned_window_and_evaluate_benchmark_invariance(self) -> None:
        from PIL import Image
        from gaussiandit.dit.sampling import CELL, ORIGIN
        from gaussiandit.dit.tokens import block_grid, robust_box

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            base = Path(td)
            packed, lmap = self._build_large_tile_packed_store(base / "latents", latent_dim=8)
            try:
                src_info = packed.sources[0]
                a0, cnt = int(src_info["start"]), int(src_info["count"])
                all_coords = np.asarray(packed.cells[a0:a0 + cnt], dtype=np.int64)
                all_occ = np.asarray(packed.occupied[a0:a0 + cnt], dtype=bool)
                occ_xyz = np.asarray(ORIGIN, dtype=np.float64) + (all_coords[all_occ].astype(np.float64) + 0.5) * float(CELL)

                # Build two candidate cameras: cam_away looking into empty space, cam_corner looking at upper-right corner
                corner_target = np.array([1.9, 1.9, -1.0], dtype=np.float64)
                cam_corner = cameras_mod.build_synthetic_camera(occ_xyz, target=corner_target, dist=3.5, width=512, height=512)
                cam_away = cameras_mod.build_synthetic_camera(occ_xyz, target=np.array([-80.0, -80.0, 0.0]), dist=5.0, width=512, height=512)
                cam_away["c2w"][:3, 3] = np.array([-75.0, -75.0, 3.0], dtype=np.float32)
                cam_away["viewmat"] = np.linalg.inv(cam_away["c2w"].astype(np.float64)).astype(np.float32)

                # Suppose primary random gap is far away at (-4.8, -4.8, -1.1) so gap_hit < 0.20 for both cameras
                far_gap = np.array([[-4.8, -4.8, -1.1], [-4.5, -4.5, -1.0]], dtype=np.float64)
                best_cam, gap_hit, tile_hit = evaluate_mod._score_eval_cameras([cam_away, cam_corner], far_gap, occ_xyz)
                self.assertIs(best_cam, cam_corner)
                self.assertLess(gap_hit, 0.20)
                self.assertGreater(tile_hit, 10)

                # Build camera-aligned sample window (max_tokens=24) and verify valid block bounds & visible hits
                vis_s, target_pos = evaluate_mod._build_camera_aligned_sample(packed, 0, cam_corner, max_tokens=24)
                self.assertLessEqual(len(vis_s["x0"]), 24)
                self.assertGreater(int((vis_s["x0"][:, -8:] > 0).sum()), 0)
                r_lo, r_hi, _ = robust_box(all_coords, all_occ, 0.005, int(src_info.get("dense_margin", 1)))
                grid = block_grid(r_hi - r_lo + 1, np.zeros(3, dtype=np.int64))
                self.assertTrue(np.all(vis_s["blocks"] >= 0))
                self.assertTrue(np.all(vis_s["blocks"] < grid[None, :]))
                self.assertEqual(target_pos.shape, (3,))
            finally:
                del packed
                gc.collect()

            # End-to-end evaluate() check: benchmark latent_mse / flag_acc bit-identical across synthetic vs v4 aligned window
            sid = "rubble_tile_wide"
            store_dir = base / "store" / sid
            (store_dir / "gaussians").mkdir(parents=True)
            (store_dir / "meta.json").write_text(json.dumps({"translation": [0.0, 0.0, 0.0], "domain": "rubble"}), encoding="utf-8")
            n_g = 32
            np.save(store_dir / "gaussians/means.npy", np.zeros((n_g, 3), dtype=np.float32))
            np.save(store_dir / "gaussians/log_scales.npy", np.full((n_g, 3), -2.5, dtype=np.float32))
            q = np.zeros((n_g, 4), dtype=np.float32)
            q[:, 0] = 1.0
            np.save(store_dir / "gaussians/quats.npy", q)
            np.save(store_dir / "gaussians/colors.npy", np.full((n_g, 3), 0.5, dtype=np.float32))
            np.save(store_dir / "gaussians/opacities.npy", np.full((n_g,), 0.8, dtype=np.float32))

            tiny_cfg = {"token_dim": 72, "width": 64, "depth": 2, "head_dim": 32, "t_shift": 6.0}
            tiny_dit = build_model(tiny_cfg)
            with torch.no_grad():
                tiny_dit.out.weight.normal_(std=0.02)
            run_syn = base / "run_syn"
            run_v4 = base / "run_v4"
            for rdir in (run_syn, run_v4):
                (rdir / "checkpoints").mkdir(parents=True)
                ckpt_file = rdir / "checkpoints/step_0000010.pt"
                torch.save(
                    {
                        "config": {"model": tiny_cfg},
                        "ema": tiny_dit.state_dict(),
                        "step": 10,
                        "latent_map": lmap.as_dict(),
                    },
                    ckpt_file,
                )
                (rdir / "latest.json").write_text(json.dumps({"checkpoint": "checkpoints/step_0000010.pt"}), encoding="utf-8")

            gt_img_path = base / "gt_v4.png"
            Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(gt_img_path)
            fake_v4_cam = dict(cam_away, width=64, height=64, image_path=gt_img_path, source_split="test", frame_id="f0")

            def _fake_decode_latents(_vae, coords32, _z, _origin, _root_size, device):
                m = max(1, len(coords32))
                return {
                    "means": torch.zeros((m, 3), device=device),
                    "scales": torch.full((m, 3), 0.05, device=device),
                    "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(m, 4),
                    "colors": torch.full((m, 3), 0.55, device=device),
                    "opacities": torch.full((m,), 0.9, device=device),
                }

            def _fake_render_scene(g, cam, _device, **_kwargs):
                val = int(np.clip(round(float(g["colors"][0, 0].item()) * 255.0), 0, 255))
                return Image.fromarray(np.full((int(cam["height"]), int(cam["width"]), 3), val, dtype=np.uint8))

            with (
                mock.patch("gaussiandit.vae.codec.load_vae", return_value=(object(), None, {})),
                mock.patch("gaussiandit.vae.codec.decode_latents", side_effect=_fake_decode_latents),
                mock.patch.object(evaluate_mod, "render_scene", side_effect=_fake_render_scene),
                mock.patch.object(evaluate_mod, "load_v4_cameras", return_value=[fake_v4_cam]),
            ):
                a_syn = types.SimpleNamespace(
                    out=str(base), run=str(run_syn), init=None, vae="dummy", no_released=True,
                    camera="synthetic", v4_root=str(base), domain="rubble", scenes=1, render=0, sample_steps=2,
                )
                a_v4 = types.SimpleNamespace(
                    out=str(base), run=str(run_v4), init=None, vae="dummy", no_released=True,
                    camera="v4", v4_root=str(base), domain="rubble", scenes=1, render=1, sample_steps=2,
                )
                res_syn = evaluate_mod.evaluate(a_syn)
                res_v4 = evaluate_mod.evaluate(a_v4)

            self.assertAlmostEqual(
                res_syn["summary"]["finetuned_latent_mse"],
                res_v4["summary"]["finetuned_latent_mse"],
                places=7,
            )
            self.assertAlmostEqual(
                res_syn["summary"]["finetuned_flag_acc"],
                res_v4["summary"]["finetuned_flag_acc"],
                places=7,
            )
            rec_v4 = res_v4["per_scene"][0]
            self.assertEqual(rec_v4["camera_source"], "v4")
            self.assertTrue(rec_v4["render_camera_aligned_window"])
            self.assertGreater(rec_v4["render_unknown_tokens"], 0)
            self.assertIn("source_vs_gt_psnr", rec_v4)
            self.assertIn("vae_vs_source_psnr", rec_v4)
            strip_path = run_v4 / "eval" / f"{sid}.jpg"
            self.assertTrue(strip_path.is_file())
            with Image.open(strip_path) as strip_im:
                # 5 panels when --no-released: GT RGB | source 3DGS | VAE | masked context | finetuned (5 * 64 + 4 * 10 = 360)
                self.assertEqual(strip_im.size, (5 * 64 + 4 * 10, 64))


if __name__ == "__main__":
    unittest.main()

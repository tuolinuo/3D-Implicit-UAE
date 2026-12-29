"""Round-2 tests for evaluate.py: unseen-region metrics and --released-only.

Covers:
  * occupancy_metrics: perfect / partial / all-empty boundary conventions.
  * masked_image_metrics: agreement with compute_image_metrics on an all-True mask,
    hand-computable masked PSNR / yellow_bias, and the empty-mask contract.
  * evaluate() with released_only=True and NO run/latest.json: released baseline only,
    step 0, checkpoint == init string, released_latent_mse present, no finetuned_* keys.
  * evaluate() e2e with a fake GT camera: *_occ_* and *_unobs_* metrics in per_scene
    records and aggregated into summary.

All GPU / network / VAE / real-weight dependencies are mocked; only a tiny CPU DiT is
built from the official model builder (same pattern as test_gaussian.py).
"""
from __future__ import annotations

import gc
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from gaussiandit.dit.model import build_model
from gaussiandit.dit.tokens import LatentMap, PackedScenes, pack_split

import uni3d.gaussian.cameras as cameras_mod
import uni3d.gaussian.evaluate as evaluate_mod

TINY_CFG = {"token_dim": 72, "width": 64, "depth": 2, "head_dim": 32, "t_shift": 6.0}
SID = "rubble_tile_wide"


def _build_large_tile_packed_store(root: Path, latent_dim: int = 8) -> tuple[PackedScenes, LatentMap]:
    """Wide rubble tile with a few sparse subcells (copied from test_gaussian.py)."""
    rng = np.random.default_rng(2026)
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
        source_id=SID,
        domain="rubble",
        split="test",
        cell=0.32,
        dense_margin=1,
        origin=[-5.12, -5.12, -1.28],
        root_size=2.56,
    )
    npz_path = root / "test" / f"{SID}.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, coords32=coords32, z=z, occ8=occ8, meta=json.dumps(meta))

    lmap = LatentMap(mean=np.linspace(-0.4, 0.4, latent_dim, dtype=np.float64), scale=1.4)
    pack_split(root / "test", root / "packed/test", lmap)
    return PackedScenes(root / "packed/test"), lmap


def _save_tiny_ckpt(path: Path, model, lmap: LatentMap, step: int = 10) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {"model": TINY_CFG},
            "ema": model.state_dict(),
            "step": step,
            "latent_map": lmap.as_dict(),
        },
        path,
    )
    return path


def _write_store_gaussians(base: Path, n: int = 32) -> None:
    store_dir = base / "store" / SID
    (store_dir / "gaussians").mkdir(parents=True, exist_ok=True)
    (store_dir / "meta.json").write_text(
        json.dumps({"translation": [0.0, 0.0, 0.0], "domain": "rubble"}), encoding="utf-8"
    )
    np.save(store_dir / "gaussians/means.npy", np.zeros((n, 3), dtype=np.float32))
    np.save(store_dir / "gaussians/log_scales.npy", np.full((n, 3), -2.5, dtype=np.float32))
    q = np.zeros((n, 4), dtype=np.float32)
    q[:, 0] = 1.0
    np.save(store_dir / "gaussians/quats.npy", np.array(q))
    np.save(store_dir / "gaussians/colors.npy", np.full((n, 3), 0.5, dtype=np.float32))
    np.save(store_dir / "gaussians/opacities.npy", np.full((n,), 0.8, dtype=np.float32))


class TestOccupancyMetrics(unittest.TestCase):
    """Pure-function boundary tests for occupancy_metrics()."""

    def test_perfect_prediction(self) -> None:
        gt = np.array([True, True, False, False, True])
        m = evaluate_mod.occupancy_metrics(gt.copy(), gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (3, 0, 0, 2))
        for key in ("occ_acc", "occ_precision", "occ_recall", "occ_f1", "occ_iou"):
            self.assertAlmostEqual(m[key], 1.0)
        self.assertAlmostEqual(m["pred_occ_rate"], 0.6)
        self.assertAlmostEqual(m["gt_occ_rate"], 0.6)

    def test_partial_prediction_hand_computed(self) -> None:
        gt = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
        pred = np.array([1, 1, 0, 1, 0, 0], dtype=bool)
        m = evaluate_mod.occupancy_metrics(pred, gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (2, 1, 1, 2))
        self.assertAlmostEqual(m["occ_acc"], 4 / 6)
        self.assertAlmostEqual(m["occ_precision"], 2 / 3)
        self.assertAlmostEqual(m["occ_recall"], 2 / 3)
        self.assertAlmostEqual(m["occ_f1"], 2 / 3)
        self.assertAlmostEqual(m["occ_iou"], 0.5)
        self.assertAlmostEqual(m["pred_occ_rate"], 0.5)
        self.assertAlmostEqual(m["gt_occ_rate"], 0.5)
        # unprefixed aliases mirror the occ_* keys
        self.assertEqual(m["acc"], m["occ_acc"])
        self.assertEqual(m["precision"], m["occ_precision"])
        self.assertEqual(m["recall"], m["occ_recall"])
        self.assertEqual(m["f1"], m["occ_f1"])
        self.assertEqual(m["iou"], m["occ_iou"])
        self.assertEqual(m["unknown_gt_occ_rate"], m["gt_occ_rate"])

    def test_all_empty_prediction_and_gt(self) -> None:
        z = np.zeros(7, dtype=bool)
        m = evaluate_mod.occupancy_metrics(z, z)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (0, 0, 0, 7))
        self.assertAlmostEqual(m["occ_acc"], 1.0)
        self.assertAlmostEqual(m["occ_precision"], 1.0)  # 0/0 -> 1.0
        self.assertAlmostEqual(m["occ_recall"], 1.0)  # 0/0 -> 1.0
        self.assertAlmostEqual(m["occ_iou"], 1.0)  # 0/0 -> 1.0
        self.assertAlmostEqual(m["occ_f1"], 1.0)  # p+r == 2 -> harmonic mean 1.0
        self.assertAlmostEqual(m["pred_occ_rate"], 0.0)
        self.assertAlmostEqual(m["gt_occ_rate"], 0.0)

    def test_empty_prediction_with_nonempty_gt(self) -> None:
        gt = np.array([1, 0, 1, 0], dtype=bool)
        m = evaluate_mod.occupancy_metrics(np.zeros(4, dtype=bool), gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (0, 0, 2, 2))
        self.assertAlmostEqual(m["occ_precision"], 1.0)  # no positive prediction
        self.assertAlmostEqual(m["occ_recall"], 0.0)
        self.assertAlmostEqual(m["occ_f1"], 0.0)
        self.assertAlmostEqual(m["occ_iou"], 0.0)
        self.assertAlmostEqual(m["pred_occ_rate"], 0.0)
        self.assertAlmostEqual(m["gt_occ_rate"], 0.5)

    def test_nonempty_prediction_with_empty_gt(self) -> None:
        pred = np.array([1, 1, 0, 0], dtype=bool)
        m = evaluate_mod.occupancy_metrics(pred, np.zeros(4, dtype=bool))
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (0, 2, 0, 2))
        self.assertAlmostEqual(m["occ_precision"], 0.0)
        self.assertAlmostEqual(m["occ_recall"], 1.0)  # no gt positives
        self.assertAlmostEqual(m["occ_f1"], 0.0)
        self.assertAlmostEqual(m["occ_iou"], 0.0)
        self.assertAlmostEqual(m["pred_occ_rate"], 0.5)
        self.assertAlmostEqual(m["gt_occ_rate"], 0.0)

    def test_zero_precision_and_recall_gives_f1_zero(self) -> None:
        gt = np.array([1, 1, 0, 0], dtype=bool)
        pred = np.array([0, 0, 1, 1], dtype=bool)
        m = evaluate_mod.occupancy_metrics(pred, gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (0, 2, 2, 0))
        self.assertEqual(m["occ_precision"], 0.0)
        self.assertEqual(m["occ_recall"], 0.0)
        self.assertEqual(m["occ_f1"], 0.0)
        self.assertEqual(m["occ_iou"], 0.0)

    def test_subcell_flags_collapse_with_any(self) -> None:
        gt = np.zeros((3, 8), dtype=np.float32)
        gt[0, 2] = 1.0
        gt[2, 7] = 1.0
        pred = np.zeros((3, 8), dtype=np.float32)
        pred[0, 0] = 1.0
        pred[1, 3] = 1.0
        m = evaluate_mod.occupancy_metrics(pred, gt)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 0))

    def test_empty_mask(self) -> None:
        m = evaluate_mod.occupancy_metrics(np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (0, 0, 0, 0))
        self.assertEqual(m["occ_acc"], 1.0)
        self.assertEqual(m["occ_precision"], 1.0)
        self.assertEqual(m["occ_recall"], 1.0)
        self.assertEqual(m["occ_iou"], 1.0)
        self.assertEqual(m["occ_f1"], 1.0)
        self.assertEqual(m["pred_occ_rate"], 0.0)
        self.assertEqual(m["gt_occ_rate"], 0.0)

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_mod.occupancy_metrics(np.zeros(3, dtype=bool), np.zeros(4, dtype=bool))


class TestMaskedImageMetrics(unittest.TestCase):
    """Pure-function tests for masked_image_metrics()."""

    @staticmethod
    def _rgb(seed: int = 0, h: int = 6, w: int = 5) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    def test_all_true_mask_matches_compute_image_metrics(self) -> None:
        pred = self._rgb(1)
        ref = self._rgb(2)
        mask = np.ones(pred.shape[:2], dtype=bool)
        got = evaluate_mod.masked_image_metrics(pred, ref, mask)
        want = cameras_mod.compute_image_metrics(pred, ref)
        self.assertEqual(got["n_pixels"], pred.shape[0] * pred.shape[1])
        self.assertAlmostEqual(got["psnr_db"], want["psnr_db"], places=12)
        self.assertAlmostEqual(got["l1"], want["l1"], places=12)
        self.assertAlmostEqual(got["yellow_bias"], want["yellow_bias"], places=12)
        self.assertTrue(np.allclose(got["rgb_mean_shift"], want["rgb_mean_shift"], atol=1e-12))

    def test_all_true_mask_matches_compute_image_metrics_for_pil(self) -> None:
        pred = Image.fromarray(self._rgb(3))
        ref = Image.fromarray(self._rgb(4))
        mask = np.ones((pred.height, pred.width), dtype=bool)
        got = evaluate_mod.masked_image_metrics(pred, ref, mask)
        want = cameras_mod.compute_image_metrics(pred, ref)
        self.assertAlmostEqual(got["psnr_db"], want["psnr_db"], places=12)
        self.assertAlmostEqual(got["yellow_bias"], want["yellow_bias"], places=12)

    def test_partial_mask_hand_computed_and_ignores_outside(self) -> None:
        h, w = 4, 4
        ref = np.zeros((h, w, 3), dtype=np.uint8)
        pred = np.zeros((h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=bool)
        mask[0, :2] = True
        # inside mask: floats (0.2, 0.2, 0.0) and (0.4, 0.4, 0.0) against zeros
        pred[0, 0] = [51, 51, 0]
        pred[0, 1] = [102, 102, 0]
        # outside mask: huge errors that must not contribute
        pred[1, :] = 255
        got = evaluate_mod.masked_image_metrics(pred, ref, mask)
        self.assertEqual(got["n_pixels"], 2)
        self.assertAlmostEqual(got["rgb_mean_shift"][0], 0.3)
        self.assertAlmostEqual(got["rgb_mean_shift"][1], 0.3)
        self.assertAlmostEqual(got["rgb_mean_shift"][2], 0.0)
        self.assertAlmostEqual(got["yellow_bias"], 0.3)
        exp_l1 = (0.2 + 0.2 + 0.0 + 0.4 + 0.4 + 0.0) / 6.0
        exp_mse = (0.04 + 0.04 + 0.0 + 0.16 + 0.16 + 0.0) / 6.0
        self.assertAlmostEqual(got["l1"], exp_l1, places=12)
        self.assertAlmostEqual(got["psnr_db"], -10.0 * np.log10(exp_mse), places=12)

    def test_empty_mask_returns_n_pixels_zero(self) -> None:
        pred = self._rgb(5)
        ref = self._rgb(6)
        got = evaluate_mod.masked_image_metrics(pred, ref, np.zeros(pred.shape[:2], dtype=bool))
        self.assertEqual(got, {"n_pixels": 0})
        self.assertNotIn("psnr_db", got)

    def test_zero_mse_is_clamped_to_finite_psnr(self) -> None:
        img = self._rgb(7)
        got = evaluate_mod.masked_image_metrics(img, img, np.ones(img.shape[:2], dtype=bool))
        self.assertEqual(got["l1"], 0.0)
        self.assertEqual(got["yellow_bias"], 0.0)
        self.assertTrue(np.isfinite(got["psnr_db"]))
        self.assertAlmostEqual(got["psnr_db"], 100.0)

    def test_mask_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_mod.masked_image_metrics(self._rgb(1), self._rgb(2), np.ones((2, 2), dtype=bool))


class TestEvaluateReleasedOnlyAndUnknownMetrics(unittest.TestCase):
    """Mocked end-to-end evaluate() runs (tiny CPU DiT; no real VAE weights / GPU / network)."""

    @staticmethod
    def _tiny_dit():
        model = build_model(TINY_CFG)
        with torch.no_grad():
            model.out.weight.normal_(std=0.02)
        return model

    def test_released_only_runs_without_latest_json(self) -> None:
        from gaussiandit.dit.sampling import load_dit as real_load_dit

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            base = Path(td)
            packed, lmap = _build_large_tile_packed_store(base / "latents", latent_dim=8)
            del packed
            gc.collect()
            tiny = self._tiny_dit()
            init_ckpt = _save_tiny_ckpt(base / "released" / "released_tiny.pt", tiny, lmap, step=99)
            run_dir = base / "run_released_only"  # no latest.json, no checkpoints
            a = types.SimpleNamespace(
                out=str(base),
                run=str(run_dir),
                init=str(init_ckpt),
                vae="dummy",
                no_released=False,
                released_only=True,
                camera="synthetic",
                v4_root=str(base),
                domain="rubble",
                scenes=1,
                render=0,
                sample_steps=2,
            )
            calls: list[str] = []

            def _spy_load_dit(checkpoint, device, *args, **kwargs):
                calls.append(str(checkpoint))
                return real_load_dit(checkpoint, device, *args, **kwargs)

            self.assertFalse((run_dir / "latest.json").exists())
            with mock.patch("gaussiandit.dit.sampling.load_dit", side_effect=_spy_load_dit):
                res = evaluate_mod.evaluate(a)

            # exactly one load_dit call: the released init checkpoint, never a finetuned ckpt
            self.assertEqual(calls, [str(init_ckpt)])
            summary = res["summary"]
            rec = res["per_scene"][0]
            self.assertEqual(summary["checkpoint"], str(init_ckpt))
            self.assertEqual(summary["step"], 0)
            self.assertIs(summary["released_only"], True)
            self.assertIn("released_latent_mse", summary)
            self.assertIn("released_flag_acc", summary)
            self.assertIn("released_occ_acc", summary)
            self.assertIn("unknown_gt_occ_rate", summary)
            self.assertFalse(any("finetuned" in k for k in summary))
            self.assertFalse(any("finetuned" in k for k in rec))
            self.assertEqual(rec["scene"], SID)
            self.assertIn("released_latent_mse", rec)
            self.assertIn("released_occ_precision", rec)
            self.assertIn("released_occ_recall", rec)
            self.assertIn("released_occ_f1", rec)
            self.assertIn("released_occ_iou", rec)
            self.assertIn("released_pred_occ_rate", rec)
            self.assertTrue((run_dir / "eval" / "metrics.json").is_file())
            on_disk = json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["summary"], summary)

    def test_released_only_and_no_released_conflict_raises_system_exit(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            base = Path(td)
            a = types.SimpleNamespace(
                out=str(base),
                run=str(base / "run_conflict"),
                no_released=True,
                released_only=True,
            )
            with self.assertRaises(SystemExit) as cm:
                evaluate_mod.evaluate(a)
            self.assertIn("released-only", str(cm.exception))

    def test_e2e_unknown_region_metrics_with_fake_gt(self) -> None:
        from gaussiandit.dit.sampling import CELL, ORIGIN
        from gaussiandit.dit.sampling import generate as real_generate

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            base = Path(td)
            packed, lmap = _build_large_tile_packed_store(base / "latents", latent_dim=8)
            src_info = packed.sources[0]
            a0, cnt = int(src_info["start"]), int(src_info["count"])
            all_coords = np.asarray(packed.cells[a0:a0 + cnt], dtype=np.int64)
            all_occ = np.asarray(packed.occupied[a0:a0 + cnt], dtype=bool)
            occ_xyz = np.asarray(ORIGIN, dtype=np.float64) + (all_coords[all_occ].astype(np.float64) + 0.5) * float(CELL)
            del packed
            gc.collect()

            _write_store_gaussians(base, n=32)

            cam_away = cameras_mod.build_synthetic_camera(
                occ_xyz, target=np.array([-80.0, -80.0, 0.0]), dist=5.0, width=512, height=512
            )
            cam_away["c2w"][:3, 3] = np.array([-75.0, -75.0, 3.0], dtype=np.float32)
            cam_away["viewmat"] = np.linalg.inv(cam_away["c2w"].astype(np.float64)).astype(np.float32)

            tiny = self._tiny_dit()
            run_dir = base / "run_e2e"
            _save_tiny_ckpt(run_dir / "checkpoints" / "step_0000010.pt", tiny, lmap, step=10)
            (run_dir / "latest.json").write_text(
                json.dumps({"checkpoint": "checkpoints/step_0000010.pt"}), encoding="utf-8"
            )
            init_ckpt = _save_tiny_ckpt(base / "released" / "released_tiny.pt", tiny, lmap, step=99)

            gt_img_path = base / "gt_v4.png"
            Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(gt_img_path)
            fake_v4_cam = dict(cam_away, width=64, height=64, image_path=gt_img_path, source_split="test", frame_id="f0")

            # Deterministic colour by decode-call order: 0 -> vae_im (0.20), 1 -> masked_im (0.55),
            # 2 -> released gen_im (0.80), 3 -> finetuned gen_im (0.35).
            call_colors = [0.20, 0.55, 0.80, 0.35, 0.65, 0.45]
            seen = {"i": 0}

            def _fake_decode_latents(_vae, coords32, _z, _origin, _root_size, device):
                m = max(1, len(coords32))
                c = call_colors[seen["i"] % len(call_colors)]
                seen["i"] += 1
                return {
                    "means": torch.zeros((m, 3), device=device),
                    "scales": torch.full((m, 3), 0.05, device=device),
                    "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(m, 4),
                    "colors": torch.full((m, 3), c, device=device),
                    "opacities": torch.full((m,), 0.9, device=device),
                }

            def _fake_render_scene(g, cam, _device, **_kwargs):
                val = int(np.clip(round(float(g["colors"][0, 0].item()) * 255.0), 0, 255))
                return Image.fromarray(np.full((int(cam["height"]), int(cam["width"]), 3), val, dtype=np.uint8))

            gen_calls: list[tuple[dict, np.ndarray]] = []

            def _spy_generate(model, batch, steps=50, seed=0, device="cuda"):
                out = real_generate(model, batch, steps=steps, seed=seed, device=device)
                gen_calls.append((batch, out))
                return out

            a = types.SimpleNamespace(
                out=str(base),
                run=str(run_dir),
                init=str(init_ckpt),
                vae="dummy",
                no_released=False,
                released_only=False,
                camera="v4",
                v4_root=str(base),
                domain="rubble",
                scenes=1,
                render=1,
                sample_steps=2,
            )

            with (
                mock.patch("gaussiandit.vae.codec.load_vae", return_value=(object(), None, {})),
                mock.patch("gaussiandit.vae.codec.decode_latents", side_effect=_fake_decode_latents),
                mock.patch.object(evaluate_mod, "render_scene", side_effect=_fake_render_scene),
                mock.patch.object(evaluate_mod, "load_v4_cameras", return_value=[fake_v4_cam]),
                mock.patch("gaussiandit.dit.sampling.generate", side_effect=_spy_generate),
            ):
                res = evaluate_mod.evaluate(a)

            rec = res["per_scene"][0]
            summary = res["summary"]
            self.assertEqual(rec["camera_source"], "v4")
            self.assertTrue(rec["render_camera_aligned_window"])

            # hole_mask = |vae_im(51) - masked_im(140)|/255 = 0.349 > 0.02 everywhere, GT = 128
            n_pix = 64 * 64
            self.assertIsInstance(rec["unobs_mask_pixels"], int)
            self.assertEqual(rec["unobs_mask_pixels"], n_pix)
            self.assertAlmostEqual(rec["unobs_mask_ratio"], 1.0)
            self.assertAlmostEqual(rec["masked_unobs_l1"], abs(140 - 128) / 255.0, places=9)
            self.assertAlmostEqual(
                rec["masked_unobs_psnr"], -10.0 * np.log10((abs(140 - 128) / 255.0) ** 2), places=9
            )
            for name, val in (("released", 204), ("finetuned", 89)):
                self.assertAlmostEqual(rec[f"{name}_unobs_l1"], abs(val - 128) / 255.0, places=9)
                self.assertAlmostEqual(
                    rec[f"{name}_unobs_psnr"], -10.0 * np.log10((abs(val - 128) / 255.0) ** 2), places=9
                )
                self.assertAlmostEqual(rec[f"{name}_unobs_yellow_bias"], 0.0, places=9)
                self.assertAlmostEqual(rec[f"{name}_unobs_changed_frac"], 1.0)
                for suffix in ("acc", "precision", "recall", "f1", "iou"):
                    self.assertIn(f"{name}_occ_{suffix}", rec)
                    self.assertIn(f"{name}_occ_{suffix}", summary)
                self.assertIn(f"{name}_pred_occ_rate", rec)
                self.assertIn(f"{name}_pred_occ_rate", summary)

            self.assertIn("unknown_gt_occ_rate", rec)
            self.assertIn("unknown_gt_occ_rate", summary)
            for key in (
                "masked_unobs_psnr",
                "masked_unobs_l1",
                "unobs_mask_pixels",
                "unobs_mask_ratio",
                "released_unobs_psnr",
                "released_unobs_l1",
                "released_unobs_yellow_bias",
                "released_unobs_changed_frac",
                "finetuned_unobs_psnr",
                "finetuned_unobs_l1",
                "finetuned_unobs_yellow_bias",
                "finetuned_unobs_changed_frac",
            ):
                self.assertIn(key, rec)
                self.assertIn(key, summary)
            self.assertAlmostEqual(summary["masked_unobs_psnr"], rec["masked_unobs_psnr"])
            self.assertAlmostEqual(summary["masked_unobs_l1"], rec["masked_unobs_l1"])
            self.assertAlmostEqual(summary["released_unobs_changed_frac"], 1.0)
            self.assertEqual(summary["unobs_mask_pixels"], n_pix)
            self.assertAlmostEqual(summary["unobs_mask_ratio"], 1.0)
            self.assertAlmostEqual(summary["unknown_gt_occ_rate"], rec["unknown_gt_occ_rate"])

            # Recompute occupancy metrics from the captured main-loop generate calls:
            # gen_calls[0] -> released, gen_calls[1] -> finetuned (vis-window calls follow).
            self.assertEqual(len(gen_calls), 4)
            for idx, name in enumerate(("released", "finetuned")):
                batch_i, out_i = gen_calls[idx]
                unknown_i = ~batch_i["known"].numpy()
                x0_i = batch_i["x0"].numpy().astype(np.float32)
                gt_occ = (x0_i[unknown_i, -8:] > 0).any(-1)
                pred_occ = (out_i[unknown_i, -8:] > 0).any(-1)
                exp = evaluate_mod.occupancy_metrics(pred_occ, gt_occ)
                for suffix in ("acc", "precision", "recall", "f1", "iou"):
                    self.assertAlmostEqual(rec[f"{name}_occ_{suffix}"], exp[f"occ_{suffix}"], places=12)
                self.assertAlmostEqual(rec[f"{name}_pred_occ_rate"], exp["pred_occ_rate"], places=12)
                self.assertAlmostEqual(rec["unknown_gt_occ_rate"], float(gt_occ.mean()), places=12)


if __name__ == "__main__":
    unittest.main()

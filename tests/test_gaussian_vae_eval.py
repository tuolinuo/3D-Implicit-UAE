"""CPU tests for ``uni3d.gaussian.vae_eval`` (``eval-vae``): summary, camera fallback, end-to-end."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

import uni3d.gaussian.cameras as cameras_mod
import uni3d.gaussian.evaluate as evaluate_mod
import uni3d.gaussian.vae_eval as vae_eval_mod
from uni3d.gaussian.cameras import DOMAIN_RENDER_PRESETS

SRC_COLOR = (0.4, 0.4, 0.4)
REC_COLOR = (0.6, 0.5, 0.3)
GT_COLOR = (200, 210, 220)


def _rgb_u8(rgb) -> tuple[int, int, int]:
    """Mirror the uint8 conversion used by the fake renderer (float32 colours -> 0..255)."""
    return tuple(int(round(float(c) * 255.0)) for c in rgb)


def _solid_image(colors, width: int = 64, height: int = 48) -> Image.Image:
    return Image.new("RGB", (width, height), tuple(int(c) for c in colors))


def _fake_render(g, cam, device, **kwargs):
    """Render as a solid image whose RGB is the first Gaussian colour (enough to test metrics)."""
    color = _rgb_u8(np.asarray(g["colors"][0], dtype=np.float32))
    return Image.new("RGB", (int(cam["width"]), int(cam["height"])), color)


def _fake_means(n: int = 8) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)


def _make_cam(means: np.ndarray, image_path=None, width: int = 64, height: int = 48) -> dict:
    cam = cameras_mod.build_synthetic_camera(
        np.asarray(means, dtype=np.float32), target=np.zeros(3), dist=10.0, width=width, height=height
    )
    cam["image_path"] = image_path
    return cam


def _write_scene_store(
    data: Path,
    sid: str,
    n: int = 4,
    translation=(0.1, -0.2, 0.3),
    color=SRC_COLOR,
) -> None:
    scene = data / "store" / sid
    gdir = scene / "gaussians"
    gdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    np.save(gdir / "means.npy", rng.uniform(-0.5, 0.5, size=(n, 3)).astype(np.float32))
    np.save(gdir / "log_scales.npy", np.full((n, 3), -2.5, dtype=np.float32))
    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0
    np.save(gdir / "quats.npy", quats)
    np.save(gdir / "colors.npy", np.tile(np.asarray(color, dtype=np.float32), (n, 1)))
    np.save(gdir / "opacities.npy", np.full((n,), 0.8, dtype=np.float32))
    (scene / "meta.json").write_text(
        json.dumps({"translation": list(translation), "domain": "whu_omvs"}), encoding="utf-8"
    )


def _write_manifest(data: Path, split: str, sids, domain="whu_omvs") -> Path:
    path = data / "manifests" / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(domain, str):
        domains = [domain] * len(sids)
    else:
        domains = list(domain)
    lines = []
    for sid, dom in zip(sids, domains):
        lines.append(
            json.dumps(
                {
                    "source_id": sid,
                    "domain": dom,
                    "split": split,
                    "store": str(data / "store" / sid),
                    "rows": 4,
                    "tiles": 1,
                    "units": [{"tiles": [0], "rows": 4, "roots": [], "grid_points": 4}],
                    "stray_tiles": [],
                    "stray_rows": 0,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_args(**overrides) -> types.SimpleNamespace:
    defaults = dict(
        out=None,
        run=None,
        vae=None,
        split="test",
        scenes=12,
        render=4,
        camera="auto",
        v4_root="v4",
        domain=None,
        max_scale=None,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


def _rec_gaussians(color=REC_COLOR, n: int = 4) -> dict:
    return {
        "means": torch.zeros((n, 3), dtype=torch.float32),
        "scales": torch.full((n, 3), 0.05, dtype=torch.float32),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        "colors": torch.tensor(list(color), dtype=torch.float32).repeat(n, 1),
        "opacities": torch.full((n,), 0.8, dtype=torch.float32),
    }


class TestSummarizeRecords(unittest.TestCase):
    def test_scalar_means_and_rgb_shift_lists(self) -> None:
        records = [
            {
                "scene": "a",
                "camera_source": "v4",
                "has_gt": True,
                "vae_vs_source_psnr": 30.0,
                "vae_vs_source_l1": 0.2,
                "vae_yellow_bias": 0.05,
                "vae_rgb_shift": [0.03, 0.02, 0.0],
                "vae_vs_gt_psnr": 25.0,
                "vae_vs_gt_rgb_shift": [0.01, 0.02, 0.03],
                "source_gaussians": 100,
                "image": "a.jpg",
            },
            {
                "scene": "b",
                "camera_source": "synthetic",
                "has_gt": False,
                "vae_vs_source_psnr": 20.0,
                "vae_vs_source_l1": 0.4,
                "vae_yellow_bias": -0.01,
                "vae_rgb_shift": [0.01, 0.0, -0.01],
                "source_gaussians": 300,
            },
        ]
        summary = vae_eval_mod.summarize_records(records, {"scenes": 2})
        self.assertAlmostEqual(summary["vae_vs_source_psnr"], 25.0)
        self.assertAlmostEqual(summary["vae_vs_source_l1"], 0.3)
        self.assertAlmostEqual(summary["vae_yellow_bias"], 0.02)
        self.assertEqual(len(summary["vae_rgb_shift"]), 3)
        for got, want in zip(summary["vae_rgb_shift"], [0.02, 0.01, -0.005]):
            self.assertAlmostEqual(got, want)
        self.assertIsInstance(summary["vae_rgb_shift"], list)
        self.assertAlmostEqual(summary["vae_vs_gt_psnr"], 25.0)
        for got, want in zip(summary["vae_vs_gt_rgb_shift"], [0.01, 0.02, 0.03]):
            self.assertAlmostEqual(got, want)
        self.assertAlmostEqual(summary["source_gaussians"], 200.0)
        self.assertEqual(summary["scenes"], 2)
        for skipped in ("scene", "camera_source", "has_gt", "image"):
            self.assertNotIn(skipped, summary)

    def test_empty_records_only_extra(self) -> None:
        self.assertEqual(vae_eval_mod.summarize_records([], {"scenes": 0}), {"scenes": 0})


class TestValidationAndHelpers(unittest.TestCase):
    def test_validate_accepts_good_args_and_rejects_bad(self) -> None:
        good = _make_args(out="o", run="r", scenes=1, render=0)
        vae_eval_mod.validate_eval_vae_args(good)
        bad_cases = [
            _make_args(out=None, run="r"),
            _make_args(out="o", run=None),
            _make_args(out="o", run="r", camera="bogus"),
            _make_args(out="o", run="r", scenes=0),
            _make_args(out="o", run="r", render=-1),
            _make_args(out="o", run="r", max_scale=0.0),
            _make_args(out="o", run="r", max_scale=-2.0),
            _make_args(out="o", run="r", max_scale=float("nan")),
        ]
        for args in bad_cases:
            with self.assertRaises(ValueError):
                vae_eval_mod.validate_eval_vae_args(args)

    def test_round2_cli_parser_eval_vae_namespace_is_accepted(self) -> None:
        from uni3d.gaussian.__main__ import build_parser

        a = build_parser().parse_args(
            [
                "eval-vae", "--out", "o", "--run", "r", "--vae", "v", "--split", "test",
                "--scenes", "3", "--render", "1", "--camera", "v4", "--v4-root", "vr",
                "--domain", "rubble", "--max-scale", "12.5",
            ]
        )
        vae_eval_mod.validate_eval_vae_args(a)
        for name in (
            "out", "run", "vae", "split", "scenes", "render", "camera", "v4_root", "domain", "max_scale",
        ):
            self.assertTrue(hasattr(a, name), name)
        self.assertEqual(a.cmd, "eval-vae")
        self.assertEqual(a.max_scale, 12.5)

    def test_missing_or_empty_manifest_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            a = _make_args(out=str(base / "missing"), run=str(base / "run"))
            with self.assertRaises(FileNotFoundError):
                vae_eval_mod.evaluate_vae(a)
            empty = base / "empty"
            _write_manifest(empty, "test", [])
            a = _make_args(out=str(empty), run=str(base / "run2"))
            with self.assertRaises(SystemExit):
                vae_eval_mod.evaluate_vae(a)

    def test_max_scale_resolution_domain_and_explicit_override(self) -> None:
        self.assertEqual(
            vae_eval_mod._resolve_max_scale(_make_args(domain=None), "whu_omvs"),
            DOMAIN_RENDER_PRESETS["whu_omvs"][1],
        )
        self.assertEqual(
            vae_eval_mod._resolve_max_scale(_make_args(domain="sciart"), "whu_omvs"),
            DOMAIN_RENDER_PRESETS["sciart"][1],
        )
        self.assertEqual(vae_eval_mod._resolve_max_scale(_make_args(max_scale=12.5), "rubble"), 12.5)
        self.assertEqual(
            vae_eval_mod._resolve_max_scale(_make_args(domain=None, max_scale=None), "unknown_domain"),
            1000.0,
        )

    def test_subsample_points_torch_numpy_and_limit(self) -> None:
        pts = np.random.default_rng(0).normal(size=(5000, 3)).astype(np.float32)
        sub = vae_eval_mod._subsample_points(pts)
        self.assertEqual(sub.shape, (2048, 3))
        self.assertEqual(sub.dtype, np.float64)
        self.assertEqual(vae_eval_mod._subsample_points(torch.as_tensor(pts)).shape, (2048, 3))
        self.assertEqual(vae_eval_mod._subsample_points(pts[:7]).shape, (7, 3))
        self.assertEqual(vae_eval_mod._subsample_points(np.zeros((0, 3))).shape, (0, 3))

    def test_load_gt_image_missing_and_resized(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(vae_eval_mod._load_gt_image({"image_path": None}))
            self.assertIsNone(
                vae_eval_mod._load_gt_image({"image_path": str(Path(td) / "missing.png"), "width": 64, "height": 48})
            )
            p = Path(td) / "gt.png"
            Image.new("RGB", (32, 24), (10, 20, 30)).save(p)
            img = vae_eval_mod._load_gt_image({"image_path": str(p), "width": 64, "height": 48})
            self.assertIsNotNone(img)
            self.assertEqual(img.size, (64, 48))


class TestSelectEvalCamera(unittest.TestCase):
    def test_v4_scored_with_empty_gap_and_subsampled_occupancy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            means = np.random.default_rng(1).normal(size=(5000, 3)).astype(np.float32)
            cam_a = _make_cam(means[:16])
            cam_b = _make_cam(means[:16])
            args = _make_args(camera="auto", v4_root=str(base / "v4"), domain=None)
            with (
                mock.patch.object(cameras_mod, "load_v4_cameras", return_value=[cam_a, cam_b]) as load_v4,
                mock.patch.object(
                    evaluate_mod, "_score_eval_cameras", return_value=(cam_b, 0.0, 42)
                ) as score,
            ):
                cam, source = vae_eval_mod.select_eval_camera(args, "sid1", base / "data", means, "rubble")
            self.assertIs(cam, cam_b)
            self.assertEqual(source, "v4")
            call_args, call_kwargs = load_v4.call_args
            self.assertEqual(Path(call_args[0]), base / "v4")
            self.assertEqual(call_args[1], "sid1")
            self.assertEqual(call_kwargs["store_dir"], base / "data" / "store" / "sid1")
            self.assertEqual(call_kwargs["max_views"], 32)
            s_args = score.call_args.args
            self.assertEqual(s_args[0], [cam_a, cam_b])
            self.assertEqual(np.asarray(s_args[1]).shape, (0, 3))
            self.assertEqual(len(s_args[2]), 2048)
            self.assertEqual(np.asarray(s_args[2]).shape[1], 3)

    def test_auto_v4_empty_falls_back_to_official(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            means = _fake_means()
            cam = _make_cam(means)
            args = _make_args(camera="auto", v4_root=str(base / "v4"), domain=None)
            with (
                mock.patch.object(cameras_mod, "load_v4_cameras", return_value=[]),
                mock.patch.object(cameras_mod, "load_official_cameras", return_value=[cam]) as load_off,
                mock.patch.object(evaluate_mod, "_score_eval_cameras", return_value=(cam, 0.0, 3)),
            ):
                got, source = vae_eval_mod.select_eval_camera(args, "sid1", base / "data", means, "rubble")
            self.assertIs(got, cam)
            self.assertEqual(source, "official")
            load_off.assert_called_once_with("sid1", max_views=16)

    def test_auto_falls_back_to_domain_preset_synthetic_camera(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            means = _fake_means()
            args = _make_args(camera="auto", v4_root=str(base / "v4"), domain="indoor")
            with (
                mock.patch.object(cameras_mod, "load_v4_cameras", return_value=[]),
                mock.patch.object(cameras_mod, "load_official_cameras", return_value=[]),
                mock.patch.object(
                    cameras_mod, "build_synthetic_camera", wraps=cameras_mod.build_synthetic_camera
                ) as build,
            ):
                cam, source = vae_eval_mod.select_eval_camera(args, "sid1", base / "data", means, "rubble")
            self.assertEqual(source, "synthetic")
            self.assertEqual(cam["width"], 640)
            self.assertEqual(cam["height"], 480)
            kw = build.call_args.kwargs
            self.assertEqual(kw["dist"], DOMAIN_RENDER_PRESETS["indoor"][0])
            self.assertEqual(kw["domain"], "indoor")
            self.assertEqual(kw["fov_deg"], 55.0)

    def test_explicit_synthetic_skips_loaders_and_uses_row_domain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            means = _fake_means()
            args = _make_args(camera="synthetic", v4_root=str(base / "v4"), domain=None)
            with (
                mock.patch.object(cameras_mod, "load_v4_cameras") as load_v4,
                mock.patch.object(cameras_mod, "load_official_cameras") as load_off,
                mock.patch.object(
                    cameras_mod, "build_synthetic_camera", wraps=cameras_mod.build_synthetic_camera
                ) as build,
            ):
                cam, source = vae_eval_mod.select_eval_camera(args, "sid1", base / "data", means, "sciart")
            self.assertEqual(source, "synthetic")
            load_v4.assert_not_called()
            load_off.assert_not_called()
            self.assertEqual(build.call_args.kwargs["dist"], DOMAIN_RENDER_PRESETS["sciart"][0])
            self.assertEqual(build.call_args.kwargs["domain"], "sciart")

    def test_explicit_v4_empty_warns_and_falls_back_to_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            means = _fake_means()
            args = _make_args(camera="v4", v4_root=str(base / "v4"), domain="rubble")
            with (
                mock.patch.object(cameras_mod, "load_v4_cameras", return_value=[]),
                mock.patch.object(cameras_mod, "load_official_cameras") as load_off,
                mock.patch.object(
                    cameras_mod, "build_synthetic_camera", wraps=cameras_mod.build_synthetic_camera
                ) as build,
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    got, source = vae_eval_mod.select_eval_camera(args, "sid1", base / "data", means, "rubble")
            self.assertEqual(source, "synthetic")
            self.assertEqual(got["width"], 640)
            self.assertEqual(got["height"], 480)
            load_off.assert_not_called()
            self.assertEqual(build.call_args.kwargs["dist"], DOMAIN_RENDER_PRESETS["rubble"][0])
            self.assertIn("WARN", buf.getvalue())


class TestEvaluateVAEEndToEnd(unittest.TestCase):
    def test_v4_with_gt_writes_metrics_and_three_column_panel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            data = base / "data"
            sid = "whu_scene_0"
            _write_scene_store(data, sid, n=4)
            _write_manifest(data, "test", [sid], domain="whu_omvs")
            gt_path = base / "gt.png"
            Image.new("RGB", (64, 48), GT_COLOR).save(gt_path)
            cam = _make_cam(_fake_means(), image_path=str(gt_path), width=64, height=48)
            load_calls: list = []
            recon_calls: list = []

            def _load_vae(path, device):
                load_calls.append((path, device))
                return object(), object(), {"checkpoint": "mock-vae", "update": 7}

            def _reconstruct(model, cfg, row, device):
                recon_calls.append(row["source_id"])
                return _rec_gaussians(REC_COLOR, n=4)

            args = _make_args(
                out=str(data),
                run=str(base / "run"),
                vae="dummy-vae",
                split="test",
                scenes=1,
                render=1,
                camera="auto",
                v4_root=str(base / "v4"),
                domain=None,
                max_scale=None,
            )
            with (
                mock.patch("gaussiandit.vae.codec.load_vae", side_effect=_load_vae),
                mock.patch("gaussiandit.vae.codec.reconstruct_source", side_effect=_reconstruct),
                mock.patch.object(evaluate_mod, "render_scene", side_effect=_fake_render) as render,
                mock.patch.object(cameras_mod, "load_v4_cameras", return_value=[cam]) as load_v4,
                mock.patch.object(vae_eval_mod, "shrink_chunks") as shrink,
                mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    payload = vae_eval_mod.evaluate_vae(args)

            self.assertIn("EVAL-VAE OK", buf.getvalue())
            self.assertEqual(len(load_calls), 1)
            self.assertEqual(load_calls[0][0], "dummy-vae")
            self.assertEqual(load_calls[0][1], torch.device("cpu"))
            self.assertEqual(recon_calls, [sid])
            shrink.assert_called_once_with()
            self.assertEqual(render.call_count, 2)
            for call in render.call_args_list:
                self.assertEqual(call.kwargs["max_scale"], DOMAIN_RENDER_PRESETS["whu_omvs"][1])
                self.assertEqual(call.kwargs["bg"], 1.0)
            v4_call = load_v4.call_args
            self.assertEqual(Path(v4_call.args[0]), base / "v4")
            self.assertEqual(v4_call.args[1], sid)
            self.assertEqual(v4_call.kwargs["store_dir"], data / "store" / sid)
            self.assertEqual(v4_call.kwargs["max_views"], 32)

            src_u8 = _rgb_u8(np.asarray(SRC_COLOR, dtype=np.float32))
            rec_u8 = _rgb_u8(np.asarray(REC_COLOR, dtype=np.float32))
            exp_src = Image.new("RGB", (64, 48), src_u8)
            exp_rec = Image.new("RGB", (64, 48), rec_u8)
            exp_gt = Image.new("RGB", (64, 48), GT_COLOR)
            exp_vs_src = cameras_mod.compute_image_metrics(exp_rec, exp_src)
            exp_src_gt = cameras_mod.compute_image_metrics(exp_src, exp_gt)
            exp_vae_gt = cameras_mod.compute_image_metrics(exp_rec, exp_gt)

            rec = payload["per_scene"][0]
            self.assertEqual(len(payload["per_scene"]), 1)
            self.assertEqual(rec["scene"], sid)
            self.assertEqual(rec["domain"], "whu_omvs")
            self.assertEqual(rec["camera_source"], "v4")
            self.assertEqual(rec["source_gaussians"], 4)
            self.assertEqual(rec["recon_gaussians"], 4)
            self.assertTrue(rec["has_gt"])
            self.assertEqual(rec["max_scale"], DOMAIN_RENDER_PRESETS["whu_omvs"][1])
            self.assertAlmostEqual(rec["vae_vs_source_psnr"], exp_vs_src["psnr_db"], places=9)
            self.assertAlmostEqual(rec["vae_vs_source_l1"], exp_vs_src["l1"], places=9)
            self.assertAlmostEqual(rec["vae_yellow_bias"], exp_vs_src["yellow_bias"], places=9)
            for got, want in zip(rec["vae_rgb_shift"], exp_vs_src["rgb_mean_shift"]):
                self.assertAlmostEqual(got, want, places=9)
            self.assertAlmostEqual(rec["source_vs_gt_psnr"], exp_src_gt["psnr_db"], places=9)
            self.assertAlmostEqual(rec["vae_vs_gt_psnr"], exp_vae_gt["psnr_db"], places=9)
            self.assertAlmostEqual(rec["vae_vs_gt_l1"], exp_vae_gt["l1"], places=9)
            self.assertAlmostEqual(rec["vae_vs_gt_yellow_bias"], exp_vae_gt["yellow_bias"], places=9)
            for got, want in zip(rec["vae_vs_gt_rgb_shift"], exp_vae_gt["rgb_mean_shift"]):
                self.assertAlmostEqual(got, want, places=9)
            self.assertAlmostEqual(rec["source_vs_gt_l1"], exp_src_gt["l1"], places=9)
            self.assertAlmostEqual(rec["source_vs_gt_yellow_bias"], exp_src_gt["yellow_bias"], places=9)
            for got, want in zip(rec["source_vs_gt_rgb_shift"], exp_src_gt["rgb_mean_shift"]):
                self.assertAlmostEqual(got, want, places=9)

            summary = payload["summary"]
            self.assertEqual(summary["scenes"], 1)
            self.assertEqual(summary["split"], "test")
            self.assertEqual(summary["camera_mode"], "auto")
            self.assertIsNone(summary["domain"])
            self.assertEqual(summary["gt_scenes"], 1)
            self.assertEqual(summary["render"], 1)
            self.assertEqual(summary["vae"], {"checkpoint": "mock-vae", "update": 7})
            self.assertEqual(summary["vae_checkpoint"], "dummy-vae")
            self.assertAlmostEqual(summary["vae_vs_source_psnr"], exp_vs_src["psnr_db"], places=9)
            self.assertAlmostEqual(summary["vae_yellow_bias"], exp_vs_src["yellow_bias"], places=9)
            for got, want in zip(summary["vae_rgb_shift"], exp_vs_src["rgb_mean_shift"]):
                self.assertAlmostEqual(got, want, places=9)
            self.assertAlmostEqual(summary["source_vs_gt_psnr"], exp_src_gt["psnr_db"], places=9)
            self.assertAlmostEqual(summary["vae_vs_gt_psnr"], exp_vae_gt["psnr_db"], places=9)
            self.assertEqual(summary["source_gaussians"], 4.0)
            self.assertEqual(summary["recon_gaussians"], 4.0)
            self.assertEqual(summary["max_scale"], float(DOMAIN_RENDER_PRESETS["whu_omvs"][1]))
            for skipped in ("has_gt", "scene", "camera_source", "image"):
                self.assertNotIn(skipped, summary)

            metrics_path = base / "run" / "vae_eval" / "metrics.json"
            self.assertTrue(metrics_path.is_file())
            loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, payload)
            self.assertEqual(list(loaded), ["summary", "per_scene"])

            strip = base / "run" / "vae_eval" / f"{sid}.jpg"
            self.assertTrue(strip.is_file())
            with Image.open(strip) as im:
                self.assertEqual(im.size, (3 * 64 + 2 * 10, 48))

    def test_synthetic_no_gt_default_vae_scene_and_render_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            data = base / "data"
            sids = ["scene_a", "scene_b", "scene_c"]
            for sid in sids:
                _write_scene_store(data, sid, n=4, translation=(0.0, 0.0, 0.0))
            _write_manifest(data, "test", sids, domain="rubble")
            rec_colors = {
                "scene_a": (0.6, 0.5, 0.3),
                "scene_b": (0.5, 0.5, 0.5),
                "scene_c": (0.9, 0.9, 0.9),
            }

            def _reconstruct(model, cfg, row, device):
                return _rec_gaussians(rec_colors[row["source_id"]], n=4)

            args = _make_args(
                out=str(data),
                run=str(base / "run"),
                vae=None,
                split="test",
                scenes=2,
                render=1,
                camera="synthetic",
                v4_root=str(base / "v4"),
                domain="indoor",
                max_scale=None,
            )
            with (
                mock.patch(
                    "gaussiandit.vae.codec.load_vae",
                    return_value=(object(), object(), {"checkpoint": "mock-vae", "update": 1}),
                ) as load_vae,
                mock.patch("gaussiandit.vae.codec.reconstruct_source", side_effect=_reconstruct),
                mock.patch.object(evaluate_mod, "render_scene", side_effect=_fake_render) as render,
                mock.patch.object(
                    cameras_mod, "build_synthetic_camera", wraps=cameras_mod.build_synthetic_camera
                ) as build_cam,
                mock.patch.object(cameras_mod, "load_v4_cameras") as load_v4,
                mock.patch.object(cameras_mod, "load_official_cameras") as load_off,
                mock.patch.object(
                    vae_eval_mod, "resolve_checkpoint_path", return_value="resolved-default-vae"
                ) as resolve_ckpt,
                mock.patch.object(vae_eval_mod, "shrink_chunks"),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    payload = vae_eval_mod.evaluate_vae(args)

            self.assertIn("EVAL-VAE OK", buf.getvalue())
            resolve_ckpt.assert_called_once_with(
                vae_eval_mod.WEIGHTS / "GaussianVAE", prefer_subdir="vae"
            )
            load_vae.assert_called_once()
            self.assertEqual(load_vae.call_args.args[0], "resolved-default-vae")
            load_v4.assert_not_called()
            load_off.assert_not_called()
            self.assertEqual(build_cam.call_count, 2)
            cam_kw = build_cam.call_args.kwargs
            self.assertEqual(cam_kw["dist"], DOMAIN_RENDER_PRESETS["indoor"][0])
            self.assertEqual(cam_kw["domain"], "indoor")
            self.assertEqual(cam_kw["width"], 640)
            self.assertEqual(cam_kw["height"], 480)
            self.assertEqual(render.call_count, 4)
            for call in render.call_args_list:
                self.assertEqual(call.kwargs["max_scale"], DOMAIN_RENDER_PRESETS["indoor"][1])

            recs = payload["per_scene"]
            self.assertEqual([r["scene"] for r in recs], ["scene_a", "scene_b"])
            for rec in recs:
                self.assertEqual(rec["camera_source"], "synthetic")
                self.assertEqual(rec["domain"], "indoor")
                self.assertFalse(rec["has_gt"])
                for key in (
                    "source_vs_gt_psnr",
                    "vae_vs_gt_psnr",
                    "vae_vs_gt_l1",
                    "vae_vs_gt_yellow_bias",
                    "vae_vs_gt_rgb_shift",
                ):
                    self.assertNotIn(key, rec)
            self.assertIn("image", recs[0])
            self.assertNotIn("image", recs[1])
            self.assertTrue((base / "run" / "vae_eval" / "scene_a.jpg").is_file())
            self.assertFalse((base / "run" / "vae_eval" / "scene_b.jpg").is_file())
            self.assertEqual(
                sorted(p.name for p in (base / "run" / "vae_eval").glob("*.jpg")), ["scene_a.jpg"]
            )
            with Image.open(base / "run" / "vae_eval" / "scene_a.jpg") as im:
                self.assertEqual(im.size, (2 * 640 + 10, 480))

            summary = payload["summary"]
            self.assertEqual(summary["scenes"], 2)
            self.assertEqual(summary["gt_scenes"], 0)
            self.assertEqual(summary["camera_mode"], "synthetic")
            self.assertEqual(summary["domain"], "indoor")
            self.assertEqual(summary["vae_checkpoint"], "resolved-default-vae")
            self.assertEqual(summary["vae"], {"checkpoint": "mock-vae", "update": 1})
            self.assertEqual(summary["max_scale"], float(DOMAIN_RENDER_PRESETS["indoor"][1]))
            self.assertNotIn("vae_vs_gt_psnr", summary)
            self.assertAlmostEqual(
                summary["vae_vs_source_psnr"],
                float(np.mean([r["vae_vs_source_psnr"] for r in recs])),
                places=12,
            )
            want_shift = np.mean([r["vae_rgb_shift"] for r in recs], axis=0)
            for got, want in zip(summary["vae_rgb_shift"], want_shift):
                self.assertAlmostEqual(got, float(want), places=12)
            self.assertIsInstance(summary["vae_rgb_shift"], list)


if __name__ == "__main__":
    unittest.main()
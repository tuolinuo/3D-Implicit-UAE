"""CPU unit tests for `uni3d.gaussian.orbit` (orbit cameras, PLY loading, contact sheets, CLI entry)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from gaussiandit.utils import export_ply

import uni3d.gaussian.cameras as cameras_mod
import uni3d.gaussian.orbit as orbit_mod
from uni3d.gaussian.cameras import project_points


def _make_gaussians(n: int = 32, seed: int = 0, offset=(0.0, 0.0, 0.0)) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    means = rng.uniform(-1.5, 1.5, (n, 3)).astype(np.float32) + np.asarray(offset, dtype=np.float32).reshape(1, 3)
    scales = rng.uniform(0.02, 0.2, (n, 3)).astype(np.float32)
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    colors = rng.uniform(0.05, 0.95, (n, 3)).astype(np.float32)
    opacities = rng.uniform(0.05, 0.95, (n,)).astype(np.float32)
    return dict(means=means, scales=scales, quats=quats, colors=colors, opacities=opacities)


def _write_ply(path: Path, n: int = 32, seed: int = 0, offset=(0.0, 0.0, 0.0)) -> dict[str, np.ndarray]:
    g = _make_gaussians(n=n, seed=seed, offset=offset)
    export_ply(path, g)
    return g


def _make_store(root: Path, sid: str, g: dict, translation=(10.0, -2.0, 3.0), domain: str = "rubble") -> Path:
    d = Path(root) / "store" / sid
    (d / "gaussians").mkdir(parents=True, exist_ok=True)
    np.save(d / "gaussians" / "means.npy", g["means"].astype(np.float32))
    np.save(d / "gaussians" / "log_scales.npy", np.log(g["scales"].astype(np.float32)))
    np.save(d / "gaussians" / "quats.npy", g["quats"].astype(np.float32))
    np.save(d / "gaussians" / "colors.npy", g["colors"].astype(np.float32))
    np.save(d / "gaussians" / "opacities.npy", g["opacities"].astype(np.float32))
    meta = {"source_id": sid, "domain": domain, "translation": [float(x) for x in translation]}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def _args(save, **overrides) -> SimpleNamespace:
    base = dict(
        save=str(save),
        out=None,
        scene=None,
        ply=[],
        views=4,
        elevations=[20.0, 35.0],
        width=64,
        height=48,
        fov=55.0,
        dist=None,
        max_scale=None,
        gif=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _fake_render(calls: list):
    """Solid-color PIL renderer that records every call (no gsplat / GPU needed)."""

    def _render(g, cam, device, max_scale=None, bg=1.0):
        calls.append(dict(g=g, cam=cam, device=device, max_scale=max_scale, bg=bg))
        return Image.new("RGB", (int(cam["width"]), int(cam["height"])), (40, 80, 120))

    return _render


def _robust_center(means) -> np.ndarray:
    arr = np.asarray(means, dtype=np.float64)
    return 0.5 * (np.quantile(arr, 0.05, axis=0) + np.quantile(arr, 0.95, axis=0))


class TestOrbitCameras(unittest.TestCase):
    def test_count_frame_ids_and_ordering(self) -> None:
        means = _make_gaussians(64, seed=2)["means"] + np.array([3.0, -4.0, 2.0], dtype=np.float32)
        cams = orbit_mod.orbit_cameras(means, n_views=8, elevations=(20.0, 35.0), width=320, height=240, fov_deg=50.0)
        self.assertEqual(len(cams), 16)
        self.assertEqual(len({c["frame_id"] for c in cams}), 16)
        self.assertEqual([c["elevation_deg"] for c in cams], [20.0] * 8 + [35.0] * 8)
        for i, cam in enumerate(cams):
            self.assertEqual(cam["width"], 320)
            self.assertEqual(cam["height"], 240)
            self.assertEqual(cam["orbit_index"], i)
            self.assertEqual(np.asarray(cam["viewmat"]).shape, (4, 4))
            self.assertEqual(np.asarray(cam["K"]).shape, (3, 3))
            self.assertIn("elevation", cam["frame_id"])
            self.assertIn("azimuth", cam["frame_id"])
            self.assertIn(f"{cam['elevation_deg']:g}", cam["frame_id"])
            self.assertIn(f"{cam['azimuth_deg']:g}", cam["frame_id"])
        for i in range(8):
            self.assertAlmostEqual(cams[i]["azimuth_deg"], i * 45.0, places=6)
            self.assertAlmostEqual(cams[8 + i]["azimuth_deg"], i * 45.0, places=6)
        self.assertEqual(cams[0]["frame_id"], "orbit_elevation20.0_azimuth0.0")

    def test_default_target_is_robust_center_and_projects_to_image_center(self) -> None:
        means = _make_gaussians(200, seed=4)["means"] * 3.0 + np.array([5.0, -2.0, 7.0], dtype=np.float32)
        target = _robust_center(means)
        dist = 12.5
        cams = orbit_mod.orbit_cameras(means, n_views=6, elevations=(25.0,), width=400, height=300, fov_deg=55.0, dist=dist)
        self.assertEqual(len(cams), 6)
        for cam in cams:
            uv, z = project_points(target[None, :], cam["viewmat"], cam["K"])
            np.testing.assert_allclose(uv[0], [200.0, 150.0], atol=1e-2)
            self.assertGreater(float(z[0]), 0.0)
            eye = np.asarray(cam["c2w"], dtype=np.float64)[:3, 3]
            self.assertAlmostEqual(float(np.linalg.norm(eye - target)), dist, places=4)

    def test_explicit_target_and_dist(self) -> None:
        means = _make_gaussians(40, seed=5)["means"]
        target = np.array([1.0, 2.0, -3.0])
        cams = orbit_mod.orbit_cameras(means, n_views=3, elevations=(0.0,), width=200, height=100, dist=5.0, target=target)
        self.assertEqual(len(cams), 3)
        for cam in cams:
            uv, z = project_points(target[None, :], cam["viewmat"], cam["K"])
            np.testing.assert_allclose(uv[0], [100.0, 50.0], atol=1e-2)
            self.assertGreater(float(z[0]), 0.0)
            eye = np.asarray(cam["c2w"], dtype=np.float64)[:3, 3]
            self.assertAlmostEqual(float(np.linalg.norm(eye - target)), 5.0, places=4)

    def test_azimuths_are_uniform_and_elevations_are_respected(self) -> None:
        means = _make_gaussians(40, seed=6)["means"]
        target = np.array([1.0, -2.0, 0.5])
        cams = orbit_mod.orbit_cameras(means, n_views=8, elevations=(10.0, 40.0), dist=20.0, target=target)
        self.assertEqual(len(cams), 16)
        for el in (10.0, 40.0):
            group = [c for c in cams if c["elevation_deg"] == el]
            self.assertEqual(len(group), 8)
            eyes = np.asarray([np.asarray(c["c2w"], dtype=np.float64)[:3, 3] for c in group])
            vec = eyes - target[None, :]
            az = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0
            np.testing.assert_allclose(np.sort(az), np.arange(8) * 45.0, atol=1e-3)
            el_meas = np.degrees(np.arcsin(vec[:, 2] / np.linalg.norm(vec, axis=1)))
            np.testing.assert_allclose(el_meas, el, atol=1e-3)

    def test_outlier_robust_target_not_mean(self) -> None:
        rng = np.random.default_rng(0)
        core = rng.uniform(0.0, 1.0, (400, 3)).astype(np.float32)
        outliers = np.full((20, 3), 1000.0, dtype=np.float32)
        means = np.vstack([core, outliers])
        robust = _robust_center(means)
        self.assertLess(float(np.linalg.norm(robust - 0.5)), 1.0)
        self.assertGreater(float(np.linalg.norm(robust - means.mean(0))), 10.0)
        cams = orbit_mod.orbit_cameras(means, n_views=4, width=200, height=100)
        for cam in cams:
            uv, z = project_points(robust[None, :], cam["viewmat"], cam["K"])
            np.testing.assert_allclose(uv[0], [100.0, 50.0], atol=1e-2)
            self.assertGreater(float(z[0]), 0.0)

    def test_invalid_n_views_raises(self) -> None:
        means = _make_gaussians(8, seed=7)["means"]
        with self.assertRaises(ValueError):
            orbit_mod.orbit_cameras(means, n_views=0)
        with self.assertRaises(ValueError):
            orbit_mod.orbit_cameras(means, n_views=-2)


class TestLoadPlyGaussians(unittest.TestCase):
    def test_export_ply_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sample.ply"
            ref = _write_ply(path, n=24, seed=7)
            loaded = orbit_mod.load_ply_gaussians(path)
            self.assertEqual(set(loaded), {"means", "scales", "quats", "colors", "opacities"})
            self.assertEqual(loaded["means"].shape, (24, 3))
            self.assertEqual(loaded["scales"].shape, (24, 3))
            self.assertEqual(loaded["quats"].shape, (24, 4))
            self.assertEqual(loaded["colors"].shape, (24, 3))
            self.assertEqual(loaded["opacities"].shape, (24,))
            for key, arr in loaded.items():
                self.assertEqual(arr.dtype, np.float32, key)
                self.assertTrue(np.isfinite(arr).all(), key)
            np.testing.assert_allclose(loaded["means"], ref["means"], atol=1e-5)
            np.testing.assert_allclose(loaded["scales"], ref["scales"], rtol=1e-4, atol=1e-6)
            # quaternions are normalized/sign-canonicalized by read_3dgs_ply and stored as fp16
            q_ref = ref["quats"].astype(np.float32)
            q_loaded = loaded["quats"]
            sign = np.where((q_ref * q_loaded).sum(1) < 0, -1.0, 1.0).astype(np.float32)
            np.testing.assert_allclose(q_loaded, q_ref * sign[:, None], atol=2e-2)
            np.testing.assert_allclose(loaded["colors"], ref["colors"], atol=3e-3)
            np.testing.assert_allclose(loaded["opacities"], ref["opacities"], atol=3e-3)
            # scales are linear (not log) and small for these synthetic gaussians
            self.assertTrue(np.all(loaded["scales"] > 0))
            self.assertLess(float(loaded["scales"].max()), 1.0)
            import torch

            for key, arr in loaded.items():
                t = torch.as_tensor(arr)
                self.assertEqual(t.dtype, torch.float32, key)
                self.assertEqual(tuple(t.shape), arr.shape, key)


class TestRenderOrbitSheet(unittest.TestCase):
    def setUp(self) -> None:
        self.means = _make_gaussians(32, seed=1)["means"]
        self.objs = [("src", {"means": self.means}), ("recon", {"means": self.means})]
        self.cams = orbit_mod.orbit_cameras(self.means, n_views=3, elevations=(20.0,), width=80, height=60)
        self.solid = (40, 80, 120)

    def test_sheet_shape_titles_and_calls(self) -> None:
        calls: list = []
        with mock.patch.object(orbit_mod, "render_scene", side_effect=_fake_render(calls)):
            sheet = orbit_mod.render_orbit_sheet(self.objs, self.cams, "cpu", max_scale=5.0, bg=1.0)
        self.assertIsInstance(sheet, Image.Image)
        self.assertEqual(sheet.size, (3 * 80, 2 * 60))
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(c["max_scale"] == 5.0 and c["bg"] == 1.0 for c in calls))
        self.assertEqual([c["cam"]["frame_id"] for c in calls[:3]], [c["frame_id"] for c in self.cams])
        self.assertEqual(calls[0]["device"], "cpu")
        solid = np.asarray(self.solid, dtype=np.uint8)
        for r in range(2):
            for c in range(3):
                cell = np.asarray(sheet.crop((c * 80, r * 60, (c + 1) * 80, (r + 1) * 60)))
                top_changed = (cell[:22] != solid).any(-1).sum()
                self.assertGreater(int(top_changed), 0, (r, c))
                self.assertEqual(tuple(int(v) for v in cell[-1, -1]), self.solid, (r, c))

    def test_render_orbit_images_raw_and_empty_inputs(self) -> None:
        calls: list = []
        with mock.patch.object(orbit_mod, "render_scene", side_effect=_fake_render(calls)):
            rows = orbit_mod.render_orbit_images(self.objs, self.cams, "cpu")
        self.assertEqual([len(row) for row in rows], [3, 3])
        self.assertEqual(rows[0][0].size, (80, 60))
        self.assertEqual(rows[0][0].getpixel((0, 0)), self.solid)
        with self.assertRaises(ValueError):
            orbit_mod.render_orbit_images([], self.cams, "cpu")
        with self.assertRaises(ValueError):
            orbit_mod.render_orbit_sheet(self.objs, [], "cpu")

    def test_patching_cameras_render_scene_is_honoured(self) -> None:
        img = Image.new("RGB", (80, 60), (1, 2, 3))
        with mock.patch.object(cameras_mod, "render_scene", return_value=img) as patched:
            sheet = orbit_mod.render_orbit_sheet(self.objs, self.cams, "cpu")
        self.assertEqual(patched.call_count, 6)
        self.assertEqual(sheet.size, (3 * 80, 2 * 60))


class TestOrbitEntry(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)
        self.data = self.root / "data"
        self.g = _make_gaussians(24, seed=11, offset=(0.2, -0.1, 0.3))
        self.translation = np.array([10.0, -2.0, 3.0], dtype=np.float32)
        self.store_dir = _make_store(self.data, "scene_a", self.g, translation=self.translation)
        self.save = self.root / "save"
        self.calls: list = []
        patcher = mock.patch.object(orbit_mod, "render_scene", side_effect=_fake_render(self.calls))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_source_only_sheet_and_summary(self) -> None:
        a = _args(self.save, out=str(self.data), scene="scene_a")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary = orbit_mod.orbit(a)
        self.assertIn("ORBIT OK " + str(self.save.resolve()), buf.getvalue())
        jpg = self.save / "source_orbit.jpg"
        self.assertTrue(jpg.is_file())
        with Image.open(jpg) as im:
            self.assertEqual(im.size, (8 * 64, 48))
        on_disk = json.loads((self.save / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk, summary)
        self.assertEqual(summary["views"], 4)
        self.assertEqual(summary["elevations"], [20.0, 35.0])
        self.assertEqual(summary["object_labels"], ["source"])
        self.assertEqual(len(summary["objects"]), 1)
        entry = summary["objects"][0]
        self.assertEqual(entry["label"], "source")
        self.assertEqual(entry["kind"], "source")
        self.assertEqual(entry["sid"], "scene_a")
        self.assertEqual(entry["n_gaussians"], 24)
        self.assertEqual(entry["orbit_jpg"], str(jpg))
        self.assertIsNone(entry["orbit_gif"])
        self.assertEqual(summary["n_gaussians"], 24)
        self.assertEqual(summary["total_gaussians"], 24)
        self.assertEqual(summary["n_gaussians_by_label"], {"source": 24})
        self.assertEqual(len(summary["frame_ids"]), 8)
        self.assertEqual(len(summary["files"]), 1)
        self.assertTrue(all(Path(f).is_file() for f in summary["files"]))
        self.assertEqual(summary["skipped"], [])
        self.assertFalse(summary["gif"])
        self.assertEqual(len(self.calls), 8)
        # source means were translated into the store frame and all 24 gaussians were rendered
        rendered = self.calls[0]["g"]
        np.testing.assert_allclose(rendered["means"], self.g["means"] + self.translation, atol=1e-5)
        np.testing.assert_allclose(rendered["scales"], self.g["scales"], rtol=1e-5, atol=1e-7)
        # target = robust center of translated source means; it projects to image center
        expected_target = _robust_center(self.g["means"].astype(np.float32) + self.translation)
        np.testing.assert_allclose(summary["target"], expected_target, atol=1e-5)
        cam = self.calls[0]["cam"]
        uv, z = project_points(np.asarray(summary["target"])[None, :], cam["viewmat"], cam["K"])
        np.testing.assert_allclose(uv[0], [32.0, 24.0], atol=1e-2)
        self.assertGreater(float(z[0]), 0.0)
        self.assertAlmostEqual(float(summary["camera_distance"]), float(np.linalg.norm(np.asarray(cam["c2w"])[:3, 3] - expected_target)), places=4)

    def test_scene_index_ply_labels_combined_sheet_and_gif(self) -> None:
        g_b = _make_gaussians(10, seed=12, offset=(5.0, 5.0, 5.0))
        _make_store(self.data, "scene_b", g_b, translation=(0.0, 0.0, 0.0))
        p_vae = self.root / "vae.ply"
        p_model = self.root / "my model.ply"
        p_base = self.root / "baseline.ply"
        g_vae = _write_ply(p_vae, n=16, seed=21)
        g_model = _write_ply(p_model, n=8, seed=22)
        g_base = _write_ply(p_base, n=12, seed=23)
        a = _args(
            self.save,
            out=str(self.data),
            scene="1",
            ply=[f"vae={p_vae}", f"my model={p_model}", str(p_base)],
            views=2,
            elevations=[20.0],
            gif=True,
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary = orbit_mod.orbit(a)
        self.assertIn("ORBIT OK " + str(self.save.resolve()), buf.getvalue())
        self.assertEqual(summary["scene"], "scene_b")
        self.assertEqual(summary["object_labels"], ["source", "vae", "my model", "baseline"])
        self.assertEqual(summary["views"], 2)
        self.assertEqual(summary["elevations"], [20.0])
        self.assertEqual(summary["n_gaussians_by_label"], {"source": 10, "vae": 16, "my model": 8, "baseline": 12})
        self.assertEqual(summary["n_gaussians"], 46)
        self.assertTrue(summary["gif"])
        for name in ("source", "vae", "my_model", "baseline"):
            jpg = self.save / f"{name}_orbit.jpg"
            self.assertTrue(jpg.is_file(), jpg)
            with Image.open(jpg) as im:
                self.assertEqual(im.size, (2 * 64, 48), name)
            gif = self.save / f"{name}_orbit.gif"
            self.assertTrue(gif.is_file(), gif)
            with Image.open(gif) as im:
                self.assertEqual(im.n_frames, 2, name)
        all_jpg = self.save / "orbit_all.jpg"
        self.assertTrue(all_jpg.is_file())
        with Image.open(all_jpg) as im:
            self.assertEqual(im.size, (2 * 64, 4 * 48))
        self.assertEqual(len(summary["files"]), 4 + 1 + 4)
        self.assertTrue(all(Path(f).is_file() for f in summary["files"]))
        self.assertEqual(summary["skipped"], [])
        self.assertEqual(len(self.calls), 4 * 2)
        # index 1 resolved to scene_b, so the orbit target comes from its translated means
        expected_target = _robust_center(g_b["means"].astype(np.float32))
        np.testing.assert_allclose(summary["target"], expected_target, atol=1e-5)
        self.assertEqual(summary["objects"][0]["sid"], "scene_b")
        self.assertEqual(summary["objects"][1]["orbit_gif"], str(self.save / "vae_orbit.gif"))
        for entry in summary["objects"]:
            self.assertTrue(Path(entry["orbit_jpg"]).is_file())
            self.assertTrue(Path(entry["orbit_gif"]).is_file())

    def test_ply_only_uses_first_object_means_for_cameras(self) -> None:
        p1 = self.root / "a.ply"
        p2 = self.root / "b.ply"
        g1 = _write_ply(p1, n=16, seed=31, offset=(20.0, 0.0, 0.0))
        _write_ply(p2, n=16, seed=32, offset=(-20.0, 0.0, 0.0))
        a = _args(self.save, out=None, scene=None, ply=[str(p1), str(p2)], views=2, elevations=[20.0])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary = orbit_mod.orbit(a)
        self.assertIn("ORBIT OK " + str(self.save.resolve()), buf.getvalue())
        self.assertEqual(summary["object_labels"], ["a", "b"])
        self.assertIsNone(summary["scene"])
        self.assertIsNone(summary["out"])
        np.testing.assert_allclose(summary["target"], _robust_center(g1["means"]), atol=1e-5)
        self.assertGreater(float(np.linalg.norm(np.asarray(summary["target"]) - np.array([-20.0, 0.0, 0.0]))), 5.0)
        self.assertTrue((self.save / "a_orbit.jpg").is_file())
        self.assertTrue((self.save / "b_orbit.jpg").is_file())
        self.assertTrue((self.save / "orbit_all.jpg").is_file())
        self.assertEqual(len(self.calls), 2 * 2)

    def test_missing_out_with_ply_warns_and_falls_back(self) -> None:
        p1 = self.root / "only.ply"
        _write_ply(p1, n=16, seed=33)
        a = _args(self.save, out=str(self.root / "does_not_exist"), scene="0", ply=[str(p1)], views=1, elevations=[20.0])
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            summary = orbit_mod.orbit(a)
        self.assertEqual(summary["object_labels"], ["only"])
        self.assertIsNone(summary["scene"])
        self.assertTrue(summary["warnings"])
        self.assertIn("warning", err.getvalue().lower())
        self.assertEqual(len(self.calls), 1)

    def test_duplicate_labels_are_disambiguated(self) -> None:
        p1 = self.root / "source.ply"
        _write_ply(p1, n=8, seed=41)
        a = _args(self.save, out=str(self.data), scene="scene_a", ply=[f"source={p1}"], views=1, elevations=[20.0])
        with contextlib.redirect_stdout(io.StringIO()):
            summary = orbit_mod.orbit(a)
        self.assertEqual(summary["object_labels"], ["source", "source_2"])
        self.assertEqual(summary["n_gaussians_by_label"], {"source": 24, "source_2": 8})
        self.assertTrue((self.save / "source_orbit.jpg").is_file())
        self.assertTrue((self.save / "source_2_orbit.jpg").is_file())
        self.assertTrue((self.save / "orbit_all.jpg").is_file())

    def test_missing_objects_exits(self) -> None:
        a = _args(self.save, out=None, scene=None, ply=[])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            orbit_mod.orbit(a)
        self.assertIn("no objects", str(cm.exception))
        with self.assertRaises(SystemExit):
            orbit_mod.orbit(SimpleNamespace(save=None))
        empty = self.root / "empty_data"
        (empty / "store").mkdir(parents=True)
        a = _args(self.save, out=str(empty), scene=None, ply=[])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            orbit_mod.orbit(a)

    def test_gif_failure_is_recorded_not_raised(self) -> None:
        a = _args(self.save, out=str(self.data), scene="scene_a", views=2, elevations=[20.0], gif=True)
        err = io.StringIO()
        with mock.patch.object(orbit_mod, "_save_gif", side_effect=RuntimeError("gif boom")):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                summary = orbit_mod.orbit(a)
        self.assertTrue((self.save / "source_orbit.jpg").is_file())
        self.assertFalse((self.save / "source_orbit.gif").exists())
        self.assertEqual(len(summary["skipped"]), 1)
        skipped = summary["skipped"][0]
        self.assertEqual(skipped["label"], "source")
        self.assertEqual(skipped["kind"], "gif")
        self.assertIn("gif boom", skipped["error"])
        self.assertTrue(summary["gif"])
        self.assertNotIn(str(self.save / "source_orbit.gif"), summary["files"])
        on_disk = json.loads((self.save / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["skipped"], summary["skipped"])
        self.assertIn("GIF skipped", err.getvalue())


if __name__ == "__main__":
    unittest.main()

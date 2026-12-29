"""Round-2 CLI parser tests: bench / sparse-audit / orbit / eval-vae + eval --released-only."""
from __future__ import annotations

import unittest

from uni3d.gaussian.__main__ import build_parser


class TestRound2CLIParser(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = build_parser()

    def test_bench_parser(self) -> None:
        a = self.parser.parse_args(["bench", "--inputs", "rubble=/tmp/eval/metrics.json", "sciart=/tmp/s2", "--out", "/tmp/r2/baseline", "--title", "T"])
        self.assertEqual(a.cmd, "bench")
        self.assertEqual(len(a.inputs), 2)
        self.assertEqual(a.title, "T")

    def test_sparse_audit_parser(self) -> None:
        a = self.parser.parse_args(["sparse-audit", "--root", "/v4", "--dataset", "rubble", "--out", "/tmp/sp", "--thresholds", "0,5000,50000", "--sheet", "--sheet-limit", "16", "--views", "2", "--top", "5"])
        self.assertEqual(a.cmd, "sparse-audit")
        self.assertTrue(a.sheet)
        self.assertEqual(a.sheet_limit, 16)
        self.assertEqual(a.views, 2)
        self.assertEqual(a.top, 5)
        self.assertEqual(a.dataset, "rubble")

    def test_orbit_parser(self) -> None:
        a = self.parser.parse_args(["orbit", "--save", "/tmp/orb", "--out", "/tmp/data", "--scene", "sid", "--ply", "complete=/tmp/c.ply", "/tmp/v.ply", "--views", "8", "--elevations", "20", "45", "--width", "480", "--height", "360", "--fov", "55", "--dist", "10.0", "--max-scale", "1000", "--gif"])
        self.assertEqual(a.cmd, "orbit")
        self.assertEqual(a.views, 8)
        self.assertEqual(a.elevations, [20.0, 45.0])
        self.assertEqual(a.ply, ["complete=/tmp/c.ply", "/tmp/v.ply"])
        self.assertTrue(a.gif)
        self.assertEqual(a.max_scale, 1000.0)

    def test_eval_vae_parser(self) -> None:
        a = self.parser.parse_args(["eval-vae", "--out", "/tmp/d", "--run", "/tmp/r", "--vae", "/tmp/vae", "--split", "test", "--scenes", "4", "--render", "2", "--camera", "v4", "--v4-root", "/v4", "--domain", "rubble", "--max-scale", "1000"])
        self.assertEqual(a.cmd, "eval-vae")
        self.assertEqual(a.scenes, 4)
        self.assertEqual(a.render, 2)
        self.assertEqual(a.camera, "v4")
        self.assertEqual(a.max_scale, 1000.0)

    def test_eval_released_only_default_and_flag(self) -> None:
        base = ["eval", "--out", "/tmp/o", "--run", "/tmp/r"]
        a = self.parser.parse_args(base)
        self.assertFalse(a.released_only)
        a = self.parser.parse_args(base + ["--released-only"])
        self.assertTrue(a.released_only)


if __name__ == "__main__":
    unittest.main()

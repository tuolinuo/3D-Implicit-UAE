"""Round2 regression: prepare --limit must fall back when top candidates are sparse."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path

from tests.test_gaussian import _write_ply
import uni3d.gaussian.data as data_mod


class TestPrepareLimitSparseFallback(unittest.TestCase):
    def _make_root(self, root: Path) -> None:
        manifest = {
            "meters_per_unit": 1.0,
            "grid": {"frame": {"axes": ["right", "forward", "down"], "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "translation_m": [0.0, 0.0, 0.0]}},
        }
        model = "sciart_model_a"
        mdir = root / "subsets/3dgs" / model
        (mdir / "tiles/64m").mkdir(parents=True, exist_ok=True)
        (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        # training/val PLYs are dense (64 >= min_gaussians 32), test top candidates are sparse (4 rows)
        specs = [("tr0", 64, 10), ("tr1", 64, 9), ("tr2", 64, 8), ("val0", 64, 7), ("test_s1", 4, 99), ("test_s2", 4, 98), ("test_good", 64, 97)]
        rows = []
        for name, n, count in specs:
            _write_ply(mdir / "tiles/64m" / f"{name}.ply", n=n, seed=hash(name) % 10000)
            rows.append({"gs_key": f"sciart/{name}", "tile": f"tile_{name}", "model": model, "ply": f"{name}.ply", "count": count, "bounds_xy_m": [[0.0, 0.0], [10.0, 10.0]]})
        idx = root / "subsets/3dgs/index.jsonl"
        idx.parent.mkdir(parents=True, exist_ok=True)
        idx.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        mv8 = root / "subsets/mv8"
        mv8.mkdir(parents=True, exist_ok=True)
        for split, names in (("train", ["tr0", "tr1", "tr2"]), ("val", ["val0"]), ("test", ["test_s1", "test_s2", "test_good"])):
            (mv8 / f"{split}.jsonl").write_text("\n".join(json.dumps({"dataset": "sciart", "gs_key": f"sciart/{n}", "tile": f"tile_{n}"}) for n in names) + "\n", encoding="utf-8")

    def test_limit_falls_back_past_sparse_test_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "v4"
            self._make_root(root)
            out = base / "out"
            a = types.SimpleNamespace(
                root=str(root), out=str(out), dataset="sciart", limit=5,
                min_gaussians=32, workers=1, strict_manifest=False, dedup_policy="disambiguate",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                data_mod.prepare(a)
            log = buf.getvalue()
            self.assertIn("limit-fallback", log)
            self.assertIn("PREPARE OK train=3 val=1 test=1", log)
            test_lines = [json.loads(l) for l in (out / "manifests/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(test_lines), 1)
            self.assertIn("test_good", json.dumps(test_lines[0]))
            recs = [json.loads(l) for l in (out / "splits/records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(recs), 5)
            self.assertEqual(sum(1 for r in recs if r["split"] == "test"), 1)


    def test_val_as_test_promotes_manifest_val_when_test_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "v4"
            self._make_root(root)
            # Simulate matrixcity: manifest has train+val but no test.
            (root / "subsets/mv8/test.jsonl").write_text("", encoding="utf-8")
            out = base / "out_valtest"
            a = types.SimpleNamespace(
                root=str(root), out=str(out), dataset="sciart", limit=None,
                min_gaussians=32, workers=1, strict_manifest=False, dedup_policy="disambiguate",
                val_as_test=True,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                data_mod.prepare(a)
            log = buf.getvalue()
            self.assertIn("val→test", log)
            self.assertIn("VAL-AS-TEST", log)
            self.assertIn("PREPARE OK train=3 val=1 test=1", log)
            test_lines = [json.loads(l) for l in (out / "manifests/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(test_lines), 1)
            self.assertIn("val0", json.dumps(test_lines[0]))
            self.assertEqual((out / "manifests/val.jsonl").read_text(encoding="utf-8"), (out / "manifests/test.jsonl").read_text(encoding="utf-8"))

if __name__ == "__main__":
    unittest.main()
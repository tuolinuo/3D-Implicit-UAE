"""Unit tests for uni3d.gaussian.bench: eval metrics aggregator + reports."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from uni3d.gaussian import bench as bench_mod
from uni3d.gaussian.bench import (
    CSV_COLUMNS,
    bench as run_bench,
    build_report,
    csv_rows,
    derive_label,
    load_eval_metrics,
    metric_direction,
    metric_stage,
    parse_input_spec,
    render_markdown,
    resolve_metrics_path,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def _write_payload(root: Path, payload: dict, subdir: str | None = "eval") -> Path:
    """Write metrics.json under <root>/<subdir> (subdir=None -> <root>)."""
    directory = root / subdir if subdir else root
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metrics.json"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path


def _full_payload() -> dict:
    """3-scene payload with mean == summary and hand-checkable ddof=1 std."""
    per_scene = [
        {
            "scene": "s0",
            "unknown_tokens": 10,
            "released_latent_mse": 0.30,
            "finetuned_latent_mse": 0.20,
            "released_flag_acc": 0.60,
            "finetuned_flag_acc": 0.80,
            "vae_vs_source_psnr": 20.0,
            "vae_yellow_bias": 0.10,
            "unknown_occ_f1": 0.50,
        },
        {
            "scene": "s1",
            "unknown_tokens": 12,
            "released_latent_mse": 0.40,
            "finetuned_latent_mse": 0.30,
            "released_flag_acc": 0.70,
            "finetuned_flag_acc": 0.80,
            "vae_vs_source_psnr": 22.0,
            "vae_yellow_bias": 0.20,
            "unknown_occ_f1": 0.60,
        },
        {
            "scene": "s2",
            "unknown_tokens": 14,
            "released_latent_mse": 0.50,
            "finetuned_latent_mse": 0.40,
            "released_flag_acc": 0.80,
            "finetuned_flag_acc": 0.80,
            "vae_vs_source_psnr": 24.0,
            "vae_yellow_bias": 0.30,
            "unknown_occ_f1": 0.70,
        },
    ]
    summary = {
        "checkpoint": "ckpt.pt",
        "step": 2000,
        "scenes": 3,
        "camera_mode": "v4",
        "no_released": False,
        "released_latent_mse": 0.40,
        "finetuned_latent_mse": 0.30,
        "released_flag_acc": 0.70,
        "finetuned_flag_acc": 0.80,
        "vae_vs_source_psnr": 22.0,
        "vae_yellow_bias": 0.20,
        "unknown_occ_f1": 0.60,
    }
    return {"summary": summary, "per_scene": per_scene}


def _summary_only_payload() -> dict:
    """No per_scene at all: only summary scalars (plus non-scalar metadata)."""
    return {
        "summary": {
            "checkpoint": "sci.pt",
            "step": 100,
            "scenes": 4,
            "released_latent_mse": 0.8,
            "finetuned_latent_mse": 0.6,
            "vae_vs_source_psnr": 19.5,
            "unknown_occ_iou": 0.25,
        }
    }


class BenchTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="gaussian_bench_")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _make_run(self, name: str, payload: dict) -> tuple[Path, Path]:
        run = self.tmp / "runs" / name
        metrics = _write_payload(run, payload)
        return run, metrics

    def _two_label_report(self) -> dict:
        run1, _ = self._make_run("rubble_ft", _full_payload())
        run2, _ = self._make_run("sciart_released", _summary_only_payload())
        return build_report([f"rubble={run1}", f"sciart={run2}"])


# ---------------------------------------------------------------------------
# path discovery / label parsing
# ---------------------------------------------------------------------------
class TestPathDiscovery(BenchTestCase):
    def test_load_from_metrics_file_eval_dir_and_run_dir(self) -> None:
        run, metrics_path = self._make_run("rubble_ft", _full_payload())
        payload = load_eval_metrics(metrics_path)
        self.assertEqual(payload["summary"]["released_latent_mse"], 0.4)
        self.assertEqual(len(payload["per_scene"]), 3)

        # direct file, eval directory, run directory all load the same payload
        self.assertEqual(load_eval_metrics(metrics_path), payload)
        self.assertEqual(load_eval_metrics(metrics_path.parent), payload)
        self.assertEqual(load_eval_metrics(run), payload)
        self.assertEqual(resolve_metrics_path(run), metrics_path.resolve())
        self.assertEqual(resolve_metrics_path(run / "eval"), metrics_path.resolve())

    def test_run_dir_prefers_eval_metrics_then_falls_back_to_root(self) -> None:
        run, eval_metrics = self._make_run("both", {"summary": {"released_latent_mse": 0.1}})
        # a stale/other metrics.json directly inside the run dir must NOT win
        with (run / "metrics.json").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"summary": {"released_latent_mse": 0.9}}))
        self.assertEqual(resolve_metrics_path(run), eval_metrics.resolve())
        self.assertEqual(load_eval_metrics(run)["summary"]["released_latent_mse"], 0.1)

        # no eval/metrics.json -> fall back to <run>/metrics.json
        flat = self.tmp / "runs" / "flat"
        flat_metrics = _write_payload(flat, {"summary": {"released_latent_mse": 0.7}}, subdir=None)
        self.assertEqual(resolve_metrics_path(flat), flat_metrics.resolve())
        self.assertEqual(load_eval_metrics(flat)["summary"]["released_latent_mse"], 0.7)

    def test_vae_eval_dir_is_discovered_from_the_run_dir(self) -> None:
        run = self.tmp / "runs" / "rubble_vae_before"
        metrics = _write_payload(run, _vae_before_payload(), subdir="vae_eval")
        self.assertEqual(resolve_metrics_path(run), metrics.resolve())
        self.assertEqual(resolve_metrics_path(run / "vae_eval"), metrics.resolve())
        self.assertEqual(derive_label(metrics.resolve()), "rubble_vae_before")
        report = build_report([str(run)])
        self.assertEqual(report["inputs"][0]["label"], "rubble_vae_before")
        self.assertIn("vae_vs_source_psnr", report["inputs"][0]["metrics"])

    def test_derive_label_is_the_same_for_all_three_spellings(self) -> None:
        run, metrics_path = self._make_run("rubble_ft", _full_payload())
        for spelling in (run, run / "eval", metrics_path):
            resolved = resolve_metrics_path(spelling)
            self.assertEqual(derive_label(resolved), "rubble_ft")
            report = build_report([str(spelling)])
            self.assertEqual(report["inputs"][0]["label"], "rubble_ft")
            self.assertEqual(report["inputs"][0]["metrics_path"], str(metrics_path.resolve()))

    def test_parse_input_spec_label_path(self) -> None:
        label, path = parse_input_spec("rubble=/data/x/metrics.json")
        self.assertEqual(label, "rubble")
        self.assertEqual(path, "/data/x/metrics.json")

        label, path = parse_input_spec("/data/x/metrics.json")
        self.assertIsNone(label)
        self.assertEqual(path, "/data/x/metrics.json")

        # only the first '=' separates label from path
        label, path = parse_input_spec("odd=a=b/c.json")
        self.assertEqual(label, "odd")
        self.assertEqual(path, "a=b/c.json")

        for bad in ("=path", "label=", "   "):
            with self.assertRaises(ValueError):
                parse_input_spec(bad)

    def test_explicit_label_survives_a_path_containing_equals(self) -> None:
        odd = self.tmp / "weird=dir"
        metrics = _write_payload(odd, _full_payload())
        report = build_report([f"custom_label={metrics}"])
        ds = report["inputs"][0]
        self.assertEqual(ds["label"], "custom_label")
        self.assertEqual(ds["metrics_path"], str(metrics.resolve()))
        self.assertAlmostEqual(ds["metrics"]["released_latent_mse"]["mean"], 0.4)

    def test_missing_path_errors(self) -> None:
        missing = self.tmp / "does_not_exist" / "metrics.json"
        with self.assertRaises(FileNotFoundError):
            build_report([f"ghost={missing}"])
        with self.assertRaises(FileNotFoundError):
            load_eval_metrics(missing)

        empty = self.tmp / "empty_dir"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            load_eval_metrics(empty)

        bad = self.tmp / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_eval_metrics(bad)

        arr = self.tmp / "array.json"
        arr.write_text("[1, 2]", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_eval_metrics(arr)

    def test_duplicate_label_errors(self) -> None:
        run, metrics_path = self._make_run("rubble_ft", _full_payload())
        other = _write_payload(self.tmp / "runs" / "other", _summary_only_payload())
        with self.assertRaises(ValueError) as ctx:
            build_report([f"rubble={metrics_path}", f"rubble={other}"])
        self.assertIn("rubble", str(ctx.exception))

        # duplicate derived label (same run dir twice, without labels)
        with self.assertRaises(ValueError):
            build_report([str(run), str(run)])

        # derived label (rubble_ft) collides with an explicit one
        with self.assertRaises(ValueError):
            build_report([str(run), f"rubble_ft={metrics_path}"])

        # same for the CLI entry point
        args = SimpleNamespace(inputs=[f"x={metrics_path}", f"x={other}"], out=str(self.tmp / "o"), title="t")
        with self.assertRaises(ValueError):
            run_bench(args)

    def test_build_report_requires_inputs(self) -> None:
        with self.assertRaises(ValueError):
            build_report([])
        with self.assertRaises(ValueError):
            build_report("")


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
class TestAggregation(BenchTestCase):
    def test_per_scene_mean_and_sample_std_ddof1(self) -> None:
        report = self._two_label_report()
        rubble = report["inputs"][0]
        self.assertEqual(rubble["label"], "rubble")
        self.assertEqual(rubble["scenes"], 3)
        self.assertEqual(rubble["n_per_scene"], 3)

        m = rubble["metrics"]
        mse = m["released_latent_mse"]
        self.assertAlmostEqual(mse["mean"], 0.4)
        self.assertAlmostEqual(mse["std"], 0.1)  # ddof=1, not 0.0816...
        self.assertEqual(mse["n_scenes"], 3)
        self.assertEqual(mse["source"], "per_scene")
        self.assertEqual(mse["direction"], "lower")
        self.assertAlmostEqual(mse["summary_value"], 0.4)

        self.assertAlmostEqual(m["finetuned_latent_mse"]["mean"], 0.3)
        self.assertAlmostEqual(m["finetuned_latent_mse"]["std"], 0.1)
        self.assertAlmostEqual(m["released_flag_acc"]["std"], 0.1)
        self.assertAlmostEqual(m["finetuned_flag_acc"]["std"], 0.0)  # constant column
        self.assertAlmostEqual(m["vae_vs_source_psnr"]["mean"], 22.0)
        self.assertAlmostEqual(m["vae_vs_source_psnr"]["std"], 2.0)
        self.assertAlmostEqual(m["vae_yellow_bias"]["std"], 0.1)
        self.assertAlmostEqual(m["unknown_occ_f1"]["mean"], 0.6)
        self.assertEqual(m["unknown_occ_f1"]["direction"], "higher")

        # protocol scalars live in "protocol", not in "metrics"
        self.assertNotIn("step", m)
        self.assertNotIn("scenes", m)
        self.assertNotIn("unknown_tokens", m)
        self.assertNotIn("step", report["metrics"])
        proto = rubble["protocol"]
        self.assertAlmostEqual(proto["step"]["mean"], 2000.0)
        self.assertEqual(proto["step"]["source"], "summary")
        self.assertEqual(proto["step"]["n_scenes"], 0)
        self.assertIsNone(proto["step"]["std"])
        self.assertEqual(proto["scenes"]["mean"], 3.0)
        self.assertAlmostEqual(proto["unknown_tokens"]["mean"], 12.0)
        self.assertAlmostEqual(proto["unknown_tokens"]["std"], 2.0)
        self.assertEqual(proto["unknown_tokens"]["n_scenes"], 3)

        # non-numeric summary fields live in meta, not metrics
        self.assertNotIn("checkpoint", m)
        self.assertNotIn("no_released", m)
        self.assertEqual(rubble["meta"]["checkpoint"], "ckpt.pt")
        self.assertEqual(rubble["meta"]["camera_mode"], "v4")

        # overall metric ordering: released/finetuned pairs first
        self.assertEqual(
            report["metrics"][:4],
            [
                "released_latent_mse",
                "finetuned_latent_mse",
                "released_flag_acc",
                "finetuned_flag_acc",
            ],
        )
        self.assertIn("unknown_occ_f1", report["metrics"])

    def test_single_observation_has_zero_std_and_partial_rows_count_n(self) -> None:
        payload = {
            "per_scene": [
                {"released_latent_mse": 0.2, "finetuned_latent_mse": 0.1},
                {"released_latent_mse": 0.4},
            ],
            "summary": {"released_latent_mse": 0.3, "finetuned_latent_mse": 0.1},
        }
        metrics_path = _write_payload(self.tmp / "partial", payload)
        report = build_report([f"partial={metrics_path}"])
        ds = report["inputs"][0]
        m = ds["metrics"]

        self.assertEqual(ds["scenes"], 2)  # summary.scenes missing -> len(per_scene)
        rel = m["released_latent_mse"]
        self.assertEqual(rel["n_scenes"], 2)
        self.assertAlmostEqual(rel["mean"], 0.3)
        self.assertAlmostEqual(rel["std"], 0.2 / (2 ** 0.5))  # ddof=1 over [0.2, 0.4]
        self.assertEqual(rel["source"], "per_scene")

        fin = m["finetuned_latent_mse"]
        self.assertEqual(fin["n_scenes"], 1)  # only the first scene has this metric
        self.assertAlmostEqual(fin["mean"], 0.1)
        self.assertEqual(fin["std"], 0.0)
        self.assertEqual(fin["source"], "per_scene")

        # missing metric: not in this dataset -> detail renders an em dash
        self.assertNotIn("released_flag_acc", m)
        md = render_markdown(report)
        self.assertIn("—", md)
        self.assertIn("(n=1)", md)

        # comparison still computed from the partly missing data
        by = {c["metric"]: c for c in ds["comparisons"]}
        self.assertAlmostEqual(by["latent_mse"]["released"], 0.3)
        self.assertAlmostEqual(by["latent_mse"]["finetuned"], 0.1)
        self.assertAlmostEqual(by["latent_mse"]["delta"], -0.2)
        self.assertEqual(by["latent_mse"]["verdict"], "improved")

    def test_summary_fallback_without_per_scene(self) -> None:
        run, _ = self._make_run("sciart_released", _summary_only_payload())
        report = build_report([f"sciart={run}"])
        ds = report["inputs"][0]
        self.assertEqual(ds["label"], "sciart")
        self.assertEqual(ds["n_per_scene"], 0)
        self.assertEqual(ds["scenes"], 4)  # from summary.scenes

        rel = ds["metrics"]["released_latent_mse"]
        self.assertAlmostEqual(rel["mean"], 0.8)
        self.assertIsNone(rel["std"])
        self.assertEqual(rel["n_scenes"], 0)
        self.assertEqual(rel["source"], "summary")
        self.assertEqual(ds["metrics"]["unknown_occ_iou"]["mean"], 0.25)
        self.assertEqual(ds["metrics"]["unknown_occ_iou"]["direction"], "higher")
        # step / scenes are protocol fields, not metrics
        self.assertNotIn("step", ds["metrics"])
        self.assertNotIn("scenes", ds["metrics"])
        self.assertAlmostEqual(ds["protocol"]["step"]["mean"], 100.0)
        self.assertEqual(ds["protocol"]["scenes"]["mean"], 4.0)

        # deltas are still derived from the summary scalars
        by = {c["metric"]: c for c in ds["comparisons"]}
        self.assertEqual(list(by), ["latent_mse"])
        self.assertAlmostEqual(by["latent_mse"]["delta"], -0.2)
        self.assertAlmostEqual(by["latent_mse"]["rel_delta"], -0.25)
        self.assertEqual(by["latent_mse"]["verdict"], "improved")

        self.assertTrue(any("per_scene" in w for w in report["warnings"]))
        self.assertIn("sciart: ", " ".join(report["warnings"]))
        md = render_markdown(report)
        self.assertIn("†", md)

    def test_missing_summary_and_odd_per_scene_entries_are_tolerated(self) -> None:
        payload = {
            "per_scene": [
                "not-a-dict",
                {"released_latent_mse": 0.2, "released_flag_acc": None, "note": "sky"},
                {"released_latent_mse": 0.4, "released_flag_acc": True},
            ]
        }
        metrics_path = _write_payload(self.tmp / "naked", payload)
        report = build_report([f"naked={metrics_path}"])
        ds = report["inputs"][0]
        self.assertEqual(ds["scenes"], 2)
        self.assertEqual(ds["n_per_scene"], 2)
        self.assertTrue(any("non-object per_scene" in w for w in report["warnings"]))
        self.assertTrue(any("'summary' is missing" in w for w in report["warnings"]))

        m = ds["metrics"]
        self.assertAlmostEqual(m["released_latent_mse"]["mean"], 0.3)
        self.assertIsNone(m["released_latent_mse"]["summary_value"])
        # bools / None / strings are not numeric scalars
        self.assertNotIn("released_flag_acc", m)
        self.assertNotIn("note", m)
        self.assertNotIn("scene", m)
        self.assertEqual(m["released_latent_mse"]["n_scenes"], 2)
        self.assertEqual(ds["comparisons"], [])

        md = render_markdown(report)
        self.assertIn("—", md)
        self.assertIn("released_latent_mse", md)

    def test_summary_per_scene_mismatch_warns_but_uses_per_scene_mean(self) -> None:
        payload = {
            "per_scene": [{"x_mse": 0.2}, {"x_mse": 0.4}],
            "summary": {"x_mse": 0.9, "scenes": 7},
        }
        metrics_path = _write_payload(self.tmp / "mismatch", payload)
        report = build_report([f"mismatch={metrics_path}"])
        ds = report["inputs"][0]
        self.assertAlmostEqual(ds["metrics"]["x_mse"]["mean"], 0.3)
        self.assertAlmostEqual(ds["metrics"]["x_mse"]["summary_value"], 0.9)
        self.assertEqual(ds["scenes"], 2)
        joined = " ".join(report["warnings"])
        self.assertIn("differs from per_scene mean", joined)
        self.assertIn("summary.scenes=7", joined)

    def test_no_per_scene_but_empty_summary_does_not_crash(self) -> None:
        metrics_path = _write_payload(self.tmp / "void", {"summary": {}})
        report = build_report([f"void={metrics_path}"])
        ds = report["inputs"][0]
        self.assertEqual(ds["metrics"], {})
        self.assertIsNone(ds["scenes"])
        self.assertEqual(report["metrics"], [])
        md = render_markdown(report)
        self.assertIn("核心对比总表", md)
        self.assertIn("—", md)


# ---------------------------------------------------------------------------
# delta / direction semantics
# ---------------------------------------------------------------------------
class TestDeltas(BenchTestCase):
    def test_released_finetuned_delta_numbers_and_directions(self) -> None:
        report = self._two_label_report()
        rubble = report["inputs"][0]
        self.assertEqual([c["metric"] for c in rubble["comparisons"]], ["latent_mse", "flag_acc"])
        by = {c["metric"]: c for c in rubble["comparisons"]}

        lat = by["latent_mse"]
        self.assertAlmostEqual(lat["released"], 0.4)
        self.assertAlmostEqual(lat["finetuned"], 0.3)
        self.assertAlmostEqual(lat["delta"], -0.1)
        self.assertAlmostEqual(lat["rel_delta"], -0.25)
        self.assertAlmostEqual(lat["rel_delta_pct"], -25.0)
        self.assertEqual(lat["direction"], "lower")
        self.assertEqual(lat["verdict"], "improved")
        self.assertIs(lat["improved"], True)
        self.assertEqual(lat["released_metric"], "released_latent_mse")
        self.assertEqual(lat["finetuned_metric"], "finetuned_latent_mse")

        acc = by["flag_acc"]
        self.assertAlmostEqual(acc["delta"], 0.1)
        self.assertAlmostEqual(acc["rel_delta"], 0.1 / 0.7)
        self.assertAlmostEqual(acc["rel_delta_pct"], 0.1 / 0.7 * 100.0)
        self.assertEqual(acc["direction"], "higher")
        self.assertEqual(acc["verdict"], "improved")
        self.assertIs(acc["improved"], True)

        sciart = report["inputs"][1]
        self.assertEqual([c["metric"] for c in sciart["comparisons"]], ["latent_mse"])
        self.assertAlmostEqual(sciart["comparisons"][0]["delta"], -0.2)

    def test_direction_matrix_including_zero_target_and_unknown(self) -> None:
        payload = {
            "summary": {
                "released_latent_mse": 0.5,
                "finetuned_latent_mse": 0.25,  # lower better -> improved
                "released_flag_acc": 0.5,
                "finetuned_flag_acc": 0.75,  # higher better -> improved
                "released_vae_yellow_bias": 0.3,
                "finetuned_vae_yellow_bias": 0.1,  # |0.1| < |0.3| -> improved
                "released_bad_iou": 0.5,
                "finetuned_bad_iou": 0.4,  # higher better -> worsened
                "released_bad_l1": 0.2,
                "finetuned_bad_l1": 0.3,  # lower better -> worsened
                "released_weird_score": 1.0,
                "finetuned_weird_score": 2.0,  # unknown direction
                "released_zero_mse": 0.0,
                "finetuned_zero_mse": 0.5,  # zero denominator -> rel_delta None
                "released_same_psnr": 20.0,
                "finetuned_same_psnr": 20.0,  # unchanged
                "released_unknown_occ_f1": 0.4,
                "finetuned_unknown_occ_f1": 0.6,
                "released_unobs_l1": 0.5,
                "finetuned_unobs_l1": 0.4,
                "released_unobs_yellow_bias": 0.1,
                "finetuned_unobs_yellow_bias": 0.05,
                "unobs_changed_frac": 0.2,
                "unknown_occ_iou": 0.3,
            }
        }
        metrics_path = _write_payload(self.tmp / "matrix", payload)
        report = build_report([f"matrix={metrics_path}"])
        ds = report["inputs"][0]
        by = {c["metric"]: c for c in ds["comparisons"]}

        self.assertEqual(by["latent_mse"]["verdict"], "improved")
        self.assertEqual(by["flag_acc"]["verdict"], "improved")
        self.assertEqual(by["vae_yellow_bias"]["verdict"], "improved")
        self.assertEqual(by["vae_yellow_bias"]["direction"], "zero")
        self.assertEqual(by["bad_iou"]["verdict"], "worsened")
        self.assertIs(by["bad_iou"]["improved"], False)
        self.assertEqual(by["bad_l1"]["verdict"], "worsened")
        self.assertEqual(by["weird_score"]["direction"], "unknown")
        self.assertEqual(by["weird_score"]["verdict"], "unknown")
        self.assertIsNone(by["weird_score"]["improved"])
        self.assertAlmostEqual(by["weird_score"]["delta"], 1.0)

        self.assertEqual(by["zero_mse"]["verdict"], "worsened")
        self.assertIsNone(by["zero_mse"]["rel_delta"])
        self.assertIsNone(by["zero_mse"]["rel_delta_pct"])
        self.assertAlmostEqual(by["zero_mse"]["delta"], 0.5)

        self.assertEqual(by["same_psnr"]["verdict"], "unchanged")
        self.assertIsNone(by["same_psnr"]["improved"])
        self.assertEqual(by["same_psnr"]["delta"], 0.0)

        self.assertEqual(by["unknown_occ_f1"]["verdict"], "improved")
        self.assertEqual(by["unobs_l1"]["verdict"], "improved")
        self.assertEqual(by["unobs_yellow_bias"]["verdict"], "improved")
        self.assertEqual(by["unobs_yellow_bias"]["direction"], "zero")

        # common (non-paired) metrics still get a direction and appear in details
        self.assertEqual(ds["metrics"]["unobs_changed_frac"]["direction"], "lower")
        self.assertEqual(ds["metrics"]["unknown_occ_iou"]["direction"], "higher")

        # json must stay strict (no NaN / Infinity)
        json.dumps(report, allow_nan=False)

    def test_direction_classifier_table(self) -> None:
        expected = {
            "released_latent_mse": "lower",
            "finetuned_latent_mse": "lower",
            "released_flag_acc": "higher",
            "finetuned_flag_acc": "higher",
            "vae_vs_source_psnr": "higher",
            "source_vs_gt_psnr": "higher",
            "vae_vs_gt_psnr": "higher",
            "vae_yellow_bias": "zero",
            "unobs_yellow_bias": "zero",
            "unknown_occ_precision": "higher",
            "unknown_occ_recall": "higher",
            "unknown_occ_f1": "higher",
            "unknown_occ_iou": "higher",
            "unobs_psnr": "higher",
            "unobs_l1": "lower",
            "unobs_changed_frac": "lower",
            "some_custom_score": "unknown",
        }
        for name, want in expected.items():
            self.assertEqual(metric_direction(name), want, name)

    def test_metric_stage(self) -> None:
        self.assertEqual(metric_stage("released_latent_mse"), "released")
        self.assertEqual(metric_stage("finetuned_unknown_occ_f1"), "finetuned")
        self.assertEqual(metric_stage("vae_vs_source_psnr"), "common")
        self.assertEqual(metric_stage("unknown_occ_iou"), "common")


# ---------------------------------------------------------------------------
# before -> after label pairs (lead follow-up)
# ---------------------------------------------------------------------------
def _vae_before_payload() -> dict:
    per_scene = [
        {
            "vae_vs_source_psnr": 20.0,
            "vae_yellow_bias": 0.20,
            "unobs_yellow_bias": -0.10,
            "vae_vs_gt_psnr": 19.0,
            "custom_score": 1.0,
            "only_before_mse": 5.0,
            "max_scale": 1000.0,
            "source_gaussians": 100,
        },
        {
            "vae_vs_source_psnr": 22.0,
            "vae_yellow_bias": 0.20,
            "unobs_yellow_bias": -0.10,
            "vae_vs_gt_psnr": 21.0,
            "custom_score": 1.0,
            "only_before_mse": 5.0,
            "max_scale": 1000.0,
            "source_gaussians": 100,
        },
        {
            "vae_vs_source_psnr": 24.0,
            "vae_yellow_bias": 0.20,
            "unobs_yellow_bias": -0.10,
            "vae_vs_gt_psnr": 23.0,
            "custom_score": 1.0,
            "only_before_mse": 5.0,
            "max_scale": 1000.0,
            "source_gaussians": 100,
        },
    ]
    summary = {
        "vae_vs_source_psnr": 22.0,
        "vae_yellow_bias": 0.20,
        "unobs_yellow_bias": -0.10,
        "vae_vs_gt_psnr": 21.0,
        "custom_score": 1.0,
        "only_before_mse": 5.0,
    }
    return {"summary": summary, "per_scene": per_scene}


def _vae_after_payload() -> dict:
    per_scene = [
        {
            "vae_vs_source_psnr": 23.0,
            "vae_yellow_bias": 0.10,
            "unobs_yellow_bias": 0.05,
            "vae_vs_gt_psnr": 20.5,
            "custom_score": 2.0,
            "only_after_mse": 1.0,
            "max_scale": 1000.0,
            "source_gaussians": 100,
        },
        {
            "vae_vs_source_psnr": 23.0,
            "vae_yellow_bias": 0.10,
            "unobs_yellow_bias": 0.05,
            "vae_vs_gt_psnr": 20.5,
            "custom_score": 2.0,
            "only_after_mse": 1.0,
            "max_scale": 1000.0,
            "source_gaussians": 100,
        },
        {
            "vae_vs_source_psnr": 23.0,
            "vae_yellow_bias": 0.10,
            "unobs_yellow_bias": 0.05,
            "vae_vs_gt_psnr": 20.5,
            "custom_score": 2.0,
            "only_after_mse": 1.0,
            "max_scale": 1000.0,
            "source_gaussians": 100,
        },
    ]
    summary = {
        "vae_vs_source_psnr": 23.0,
        "vae_yellow_bias": 0.10,
        "unobs_yellow_bias": 0.05,
        "vae_vs_gt_psnr": 20.5,
        "custom_score": 2.0,
        "only_after_mse": 1.0,
    }
    return {"summary": summary, "per_scene": per_scene}


class TestBeforeAfter(BenchTestCase):
    def test_before_after_pairs_and_deltas(self) -> None:
        before_run, _ = self._make_run("rubble_vae_before", _vae_before_payload())
        after_run, _ = self._make_run("rubble_vae_after", _vae_after_payload())
        # order must not matter: after listed before before
        report = build_report(
            [f"rubble_vae_after={after_run}", f"rubble_vae_before={before_run}"]
        )

        self.assertEqual(len(report["before_after"]), 1)
        pair = report["before_after"][0]
        self.assertEqual(pair["pair"], "rubble_vae")
        self.assertEqual(pair["before_label"], "rubble_vae_before")
        self.assertEqual(pair["after_label"], "rubble_vae_after")

        rows = {r["metric"]: r for r in pair["metrics"]}
        self.assertEqual(
            set(rows),
            {
                "vae_vs_source_psnr",
                "vae_yellow_bias",
                "unobs_yellow_bias",
                "vae_vs_gt_psnr",
                "custom_score",
            },
        )
        # only metrics present on BOTH labels are compared
        self.assertNotIn("only_before_mse", rows)
        self.assertNotIn("only_after_mse", rows)
        # protocol scalars (common to both labels) are NOT compared in this table
        self.assertNotIn("max_scale", rows)
        self.assertNotIn("source_gaussians", rows)
        self.assertIn("max_scale", report["inputs"][0]["protocol"])

        psnr = rows["vae_vs_source_psnr"]
        self.assertAlmostEqual(psnr["before"], 22.0)
        self.assertAlmostEqual(psnr["after"], 23.0)
        self.assertAlmostEqual(psnr["delta"], 1.0)
        self.assertAlmostEqual(psnr["rel_delta"], 1.0 / 22.0)
        self.assertAlmostEqual(psnr["rel_delta_pct"], 1.0 / 22.0 * 100.0)
        self.assertEqual(psnr["direction"], "higher")
        self.assertEqual(psnr["verdict"], "improved")
        self.assertIs(psnr["improved"], True)

        yb = rows["vae_yellow_bias"]
        self.assertAlmostEqual(yb["delta"], -0.1)
        self.assertAlmostEqual(yb["rel_delta"], -0.5)
        self.assertEqual(yb["direction"], "zero")
        self.assertEqual(yb["verdict"], "improved")

        # zero-target metric: delta is POSITIVE but |after| < |before| -> improved
        uyb = rows["unobs_yellow_bias"]
        self.assertAlmostEqual(uyb["before"], -0.1)
        self.assertAlmostEqual(uyb["after"], 0.05)
        self.assertAlmostEqual(uyb["delta"], 0.15)
        self.assertAlmostEqual(uyb["rel_delta_pct"], 150.0)
        self.assertEqual(uyb["direction"], "zero")
        self.assertEqual(uyb["verdict"], "improved")
        self.assertIs(uyb["improved"], True)

        gt = rows["vae_vs_gt_psnr"]
        self.assertAlmostEqual(gt["delta"], -0.5)
        self.assertEqual(gt["verdict"], "worsened")
        self.assertIs(gt["improved"], False)

        weird = rows["custom_score"]
        self.assertEqual(weird["direction"], "unknown")
        self.assertEqual(weird["verdict"], "unknown")
        self.assertIsNone(weird["improved"])
        self.assertAlmostEqual(weird["delta"], 1.0)

        md = render_markdown(report)
        self.assertIn("before → after", md)
        self.assertIn("rubble_vae_before → rubble_vae_after", md)
        self.assertIn("改善", md)
        self.assertIn("变差", md)
        self.assertIn("越接近 0 越好", md)

    def test_no_before_after_pairs_skips_section(self) -> None:
        report = self._two_label_report()
        self.assertEqual(report["before_after"], [])
        md = render_markdown(report)
        self.assertNotIn("before → after", md)
        self.assertNotIn("before → after 对比", md)

    def test_unpaired_or_disjoint_before_after(self) -> None:
        lonely = _write_payload(self.tmp / "lonely_before", _summary_only_payload())
        report = build_report([f"lonely_before={lonely}"])
        self.assertEqual(report["before_after"], [])  # no matching _after label

        a = _write_payload(
            self.tmp / "pair_before",
            {"summary": {"vae_vs_source_psnr": 20.0, "only_before_mse": 1.0}},
        )
        b = _write_payload(
            self.tmp / "pair_after",
            {"summary": {"vae_vs_source_psnr": 21.0, "only_after_mse": 2.0}},
        )
        report = build_report([f"pair_before={a}", f"pair_after={b}"])
        self.assertEqual(len(report["before_after"]), 1)
        pair = report["before_after"][0]
        self.assertEqual(pair["pair"], "pair")
        self.assertEqual([r["metric"] for r in pair["metrics"]], ["vae_vs_source_psnr"])
        self.assertEqual(pair["metrics"][0]["verdict"], "improved")

        # a pair without any common scalar metric is listed but has zero rows
        c = _write_payload(self.tmp / "empty_before", {"summary": {"a_mse": 1.0}})
        d = _write_payload(self.tmp / "empty_after", {"summary": {"b_mse": 2.0}})
        report = build_report([f"empty_before={c}", f"empty_after={d}"])
        self.assertEqual(report["before_after"][0]["metrics"], [])
        md = render_markdown(report)
        self.assertIn("无共同标量指标", md)


# ---------------------------------------------------------------------------
# markdown / csv / json artifacts via bench(a)
# ---------------------------------------------------------------------------
class TestBenchOutputs(BenchTestCase):
    def _run_bench(self) -> tuple[dict, Path, list[Path], str]:
        run1, _ = self._make_run("rubble_ft", _full_payload())
        run2, _ = self._make_run("sciart_released", _summary_only_payload())
        out = self.tmp / "reports" / "round2" / "baseline"
        a = SimpleNamespace(
            inputs=[f"rubble={run1}", f"sciart={run2}"],
            out=str(out),
            title="Round2 测试 report",
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            payload = run_bench(a)
        paths = [Path(str(out) + suffix) for suffix in (".md", ".csv", ".json")]
        return payload, out, paths, buf.getvalue()

    def test_bench_writes_three_files_and_prints_ok(self) -> None:
        payload, out, paths, stdout = self._run_bench()
        for path in paths:
            self.assertTrue(path.is_file(), path)
        self.assertEqual(stdout.strip().splitlines()[-1], "BENCH OK " + str(out))

        md_path, csv_path, json_path = paths
        stored = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(stored, payload)  # return value IS the written json payload
        self.assertEqual(payload["title"], "Round2 测试 report")
        self.assertEqual(payload["out_prefix"], str(out))
        self.assertEqual(payload["files"]["markdown"], str(md_path.resolve()))
        self.assertEqual(payload["files"]["csv"], str(csv_path.resolve()))
        self.assertEqual(payload["files"]["json"], str(json_path.resolve()))
        json.dumps(payload, allow_nan=False)

        # UTF-8 no BOM, LF only
        for path in paths:
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), path.name)
            self.assertNotIn(b"\r\n", raw, path.name)

    def test_markdown_contains_required_tables_and_columns(self) -> None:
        payload, out, paths, _ = self._run_bench()
        md = paths[0].read_text(encoding="utf-8")

        self.assertIn("# Round2 测试 report", md)
        for heading in ("核心对比总表", "released → finetuned 逐项 delta 表", "全部指标明细表", "输入路径清单"):
            self.assertIn(heading, md)
        for column in (
            "scenes",
            "released_latent_mse",
            "finetuned_latent_mse",
            "ΔMSE",
            "released_flag_acc",
            "finetuned_flag_acc",
            "Δacc",
            "vae_vs_source_psnr",
            "vae_yellow_bias",
        ):
            self.assertIn(column, md)
        # both labels and the resolved metrics.json paths are listed
        self.assertIn("rubble", md)
        self.assertIn("sciart", md)
        self.assertIn("metrics.json", md)
        self.assertIn("ckpt.pt", md)
        self.assertIn("sciart_released", md)
        # scalar means from per_scene appear
        self.assertIn("0.4", md)
        self.assertIn("0.3", md)
        # missing sciart pair -> em dash somewhere in the core table
        self.assertIn("—", md)
        # delta verdict wording in the delta table
        self.assertIn("改善", md)
        self.assertIn("越低越好 ↓", md)
        self.assertIn("越高越好 ↑", md)
        # before/after section absent when no *_before / *_after labels
        self.assertNotIn("before → after", md)

    def test_csv_long_table_schema_and_values(self) -> None:
        payload, out, paths, _ = self._run_bench()
        csv_path = paths[1]
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            self.assertEqual(reader.fieldnames, list(CSV_COLUMNS))
            self.assertEqual(
                reader.fieldnames,
                ["label", "metric", "stage", "mean", "std", "n_scenes"],
            )
            rows = list(reader)

        by = {(row["label"], row["metric"]): row for row in rows}
        self.assertEqual(len(rows), sum(len(ds["metrics"]) for ds in payload["inputs"]))

        rel = by[("rubble", "released_latent_mse")]
        self.assertEqual(rel["stage"], "released")
        self.assertAlmostEqual(float(rel["mean"]), 0.4)
        self.assertAlmostEqual(float(rel["std"]), 0.1)
        self.assertEqual(rel["n_scenes"], "3")

        fin = by[("rubble", "finetuned_flag_acc")]
        self.assertEqual(fin["stage"], "finetuned")
        self.assertAlmostEqual(float(fin["mean"]), 0.8)
        self.assertAlmostEqual(float(fin["std"]), 0.0)

        vs = by[("rubble", "vae_vs_source_psnr")]
        self.assertEqual(vs["stage"], "common")
        self.assertAlmostEqual(float(vs["std"]), 2.0)

        # summary-only metric: mean from summary, empty std, n_scenes 0
        sci = by[("sciart", "released_latent_mse")]
        self.assertEqual(sci["stage"], "released")
        self.assertAlmostEqual(float(sci["mean"]), 0.8)
        self.assertEqual(sci["std"], "")
        self.assertEqual(sci["n_scenes"], "0")

        io_rows = csv_rows(payload)
        self.assertEqual(len(io_rows), len(rows))
        self.assertEqual({r["stage"] for r in io_rows}, {"released", "finetuned", "common"})
        # protocol scalars (step/scenes/unknown_tokens) are not CSV metric rows
        self.assertNotIn(("rubble", "step"), by)
        self.assertNotIn(("rubble", "scenes"), by)
        self.assertNotIn(("rubble", "unknown_tokens"), by)

    def test_bench_without_title_uses_default_markdown_title(self) -> None:
        run, _ = self._make_run("only", _full_payload())
        out = self.tmp / "no_title"
        args = SimpleNamespace(inputs=[f"only={run}"], out=str(out))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            payload = run_bench(args)
        self.assertIsNone(payload["title"])
        md = Path(str(out) + ".md").read_text(encoding="utf-8")
        self.assertTrue(md.startswith("# "))
        self.assertIn(bench_mod.DEFAULT_TITLE, md)

    def test_markdown_escapes_pipes_and_renders_build_report_directly(self) -> None:
        run, _ = self._make_run("pipe_label", _full_payload())
        report = build_report([f"a|b={run}"], title="T | title")
        md = render_markdown(report)
        self.assertIn("a\\|b", md)
        self.assertIn("T | title", md)
        self.assertNotIn("## 产物", md)  # build_report has no files section
        self.assertIsInstance(report["warnings"], list)


if __name__ == "__main__":
    unittest.main()

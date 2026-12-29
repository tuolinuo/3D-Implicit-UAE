"""Aggregate GaussianDiT eval metrics.json files into a bench comparison report.

gdit.sh eval writes <run>/eval/metrics.json shaped as:

    {"summary": {"<scalar>": ..., ...}, "per_scene": [{"<scalar>": ..., ...}, ...]}

This module loads one or more such payloads, recomputes per-metric mean and
sample std from per_scene (falling back to summary scalars), derives
released_X -> finetuned_X deltas with direction-aware verdicts, pairs
XXX_before / XXX_after labels, and writes <prefix>.md / .csv / .json.

Public API
----------
load_eval_metrics(path) -> dict
    Read a payload from a metrics.json file, an eval dir (<dir>/metrics.json)
    or a run dir (<dir>/eval/metrics.json first, then <dir>/metrics.json,
    then <dir>/vae_eval/metrics.json).
build_report(inputs, title=None) -> dict
    Parse LABEL=PATH entries (LABEL optional), load payloads, aggregate stats
    and comparisons, and return the JSON-serialisable report.
render_markdown(report) -> str
    Render a report (build_report output or a bench payload) as Markdown.
bench(a) -> dict
    argparse handler for gdit.sh bench. Reads a.inputs, a.out (prefix) and
    optional a.title; writes <prefix>.md/.csv/.json; prints
    "BENCH OK <prefix>"; returns the payload written to <prefix>.json.
"""
from __future__ import annotations

import csv
import io
import json
import math
import numbers
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_TITLE = "GaussianDiT eval benchmark"
SCHEMA_VERSION = 1
CSV_COLUMNS = ("label", "metric", "stage", "mean", "std", "n_scenes")
_EM_DASH = "—"

# Direction semantics are inferred from metric-name tokens ("mse" -> lower is
# better, "acc"/"psnr"/... -> higher is better, "bias"/"shift" -> ideal is 0).
_HIGHER_TOKENS = frozenset({
    "acc", "accuracy", "psnr", "iou", "f1", "recall", "precision",
    "auc", "ssim", "dice", "specificity", "coverage", "completeness",
})
_LOWER_TOKENS = frozenset({
    "mse", "mae", "rmse", "loss", "l1", "l2", "lpips", "chamfer",
    "error", "err", "distance", "changed", "changed_frac",
})
_ZERO_TOKENS = frozenset({"bias", "shift"})
_CORE_SUFFIXES = ("latent_mse", "flag_acc")

# Numeric fields describing the evaluation protocol / run metadata rather than a
# quality metric. They stay in the report under "protocol" (and non-numeric
# summary fields under "meta") but are excluded from metric tables, CSV, deltas
# and before/after rows. Unknown custom metric names are NOT filtered.
_PROTOCOL_KEYS = frozenset({
    "step", "global_step", "epoch", "seed",
    "scenes", "n_scenes", "num_scenes", "gt_scenes",
    "render", "render_limit", "max_scale",
    "unknown_tokens", "render_unknown_tokens", "render_camera_aligned_window",
    "source_gaussians", "recon_gaussians",
    "has_gt", "no_released", "released_only",
    "camera", "camera_mode", "camera_source", "domain", "split",
    "checkpoint", "vae", "vae_checkpoint", "image", "scene",
})


# ---------------------------------------------------------------------------
# metric semantics
# ---------------------------------------------------------------------------
def metric_direction(name: str) -> str:
    """Return 'higher', 'lower', 'zero' or 'unknown' for a metric name.

    'zero' means the ideal value is 0 and improvement is judged by |value|.
    """
    tokens = {t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t}
    if tokens & _ZERO_TOKENS:
        return "zero"
    if tokens & _LOWER_TOKENS:
        return "lower"
    if tokens & _HIGHER_TOKENS:
        return "higher"
    return "unknown"


def metric_stage(name: str) -> str:
    """Return 'released', 'finetuned' or 'common' for the CSV stage column."""
    for stage in ("released", "finetuned"):
        if name.startswith(stage + "_"):
            return stage
    return "common"


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        out = float(value)
        if math.isfinite(out):
            return out
    return None


# ---------------------------------------------------------------------------
# path resolution and loading
# ---------------------------------------------------------------------------
def resolve_metrics_path(path: str | Path) -> Path:
    """Resolve a metrics.json file, eval dir or run dir to a concrete JSON file."""
    p = Path(str(path)).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"bench input path not found: {p}")
    if p.is_file():
        return p.resolve()
    if p.is_dir():
        candidates = (
            p / "eval" / "metrics.json",
            p / "metrics.json",
            p / "vae_eval" / "metrics.json",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"no metrics.json under {p} (tried: {tried})")
    raise FileNotFoundError(f"unsupported bench input path: {p}")


def load_eval_metrics(path: str | Path) -> dict:
    """Load a metrics payload from a metrics.json file, eval dir or run dir."""
    resolved = resolve_metrics_path(path)
    try:
        with resolved.open("r", encoding="utf-8-sig") as fh:
            payload = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {resolved}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"metrics payload must be a JSON object: {resolved}")
    return payload


def parse_input_spec(spec: str | Path) -> tuple[str | None, str]:
    """Split 'LABEL=PATH' into (label, path); without '=' the label is None."""
    text = str(spec).strip()
    if not text:
        raise ValueError("empty bench input entry")
    if "=" in text:
        label, _, path_text = text.partition("=")
        label = label.strip()
        path_text = path_text.strip()
        if not label:
            raise ValueError(f"bench input has an empty label: {text!r}")
        if not path_text:
            raise ValueError(f"bench input has an empty path: {text!r}")
        return label, path_text
    return None, text


def derive_label(metrics_path: str | Path) -> str:
    """Infer a label from the run directory that owns metrics.json.

    <run>/eval/metrics.json, <run>/metrics.json and <run> all yield <run>.
    """
    directory = Path(metrics_path).resolve().parent
    if directory.name.lower() in ("eval", "vae_eval") and directory.parent != directory:
        directory = directory.parent
    return directory.name or "input"


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def _stats_from_values(values: Sequence[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"mean": None, "std": None, "n_scenes": 0}
    mean = math.fsum(values) / n
    if n > 1:
        var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(max(var, 0.0))
    else:
        std = 0.0
    return {"mean": float(mean), "std": float(std), "n_scenes": int(n)}


def _verdict(direction: str, before: float, after: float) -> str:
    """Return improved / worsened / unchanged / unknown for before -> after."""
    if direction == "unknown":
        return "unknown"
    if direction == "zero":
        if abs(after) < abs(before):
            return "improved"
        if abs(after) > abs(before):
            return "worsened"
        return "unchanged"
    delta = after - before
    if delta == 0:
        return "unchanged"
    if direction == "higher":
        return "improved" if delta > 0 else "worsened"
    return "improved" if delta < 0 else "worsened"


def _compare(metric: str, before: float, after: float) -> dict:
    before_f = float(before)
    after_f = float(after)
    delta = after_f - before_f
    if before_f != 0.0:
        rel_delta = delta / abs(before_f)
        rel_delta_pct = rel_delta * 100.0
    else:
        rel_delta = None
        rel_delta_pct = None
    direction = metric_direction(metric)
    verdict = _verdict(direction, before_f, after_f)
    improved = True if verdict == "improved" else (False if verdict == "worsened" else None)
    return {
        "delta": float(delta),
        "rel_delta": None if rel_delta is None else float(rel_delta),
        "rel_delta_pct": None if rel_delta_pct is None else float(rel_delta_pct),
        "direction": direction,
        "verdict": verdict,
        "improved": improved,
    }


def _pair_sort_key(suffix: str) -> tuple[int, str]:
    try:
        return (_CORE_SUFFIXES.index(suffix), suffix)
    except ValueError:
        return (len(_CORE_SUFFIXES), suffix)


def _released_finetuned_comparisons(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict]:
    released = {
        name[len("released_"):]: name
        for name in metrics
        if name.startswith("released_") and len(name) > len("released_")
    }
    finetuned = {
        name[len("finetuned_"):]: name
        for name in metrics
        if name.startswith("finetuned_") and len(name) > len("finetuned_")
    }
    rows: list[dict] = []
    for suffix in sorted(set(released) & set(finetuned), key=_pair_sort_key):
        r_entry = metrics[released[suffix]]
        f_entry = metrics[finetuned[suffix]]
        r_val = r_entry.get("mean")
        f_val = f_entry.get("mean")
        if r_val is None or f_val is None:
            continue
        row = {
            "metric": suffix,
            "released_metric": released[suffix],
            "finetuned_metric": finetuned[suffix],
            "released": float(r_val),
            "finetuned": float(f_val),
        }
        row.update(_compare(suffix, float(r_val), float(f_val)))
        rows.append(row)
    return rows


def _summarize_dataset(
    label: str,
    raw_input: str,
    requested_path: str,
    metrics_path: Path,
    payload: Mapping[str, Any],
) -> dict:
    warnings: list[str] = []
    raw_summary = payload.get("summary")
    if raw_summary is None:
        summary: Mapping[str, Any] = {}
        warnings.append("'summary' is missing")
    elif isinstance(raw_summary, Mapping):
        summary = raw_summary
    else:
        summary = {}
        warnings.append("'summary' is not a JSON object; ignored")

    raw_per_scene = payload.get("per_scene")
    per_scene: list[Mapping[str, Any]] = []
    if raw_per_scene is None:
        warnings.append("'per_scene' is missing; stats fall back to summary scalars")
    elif isinstance(raw_per_scene, list):
        per_scene = [rec for rec in raw_per_scene if isinstance(rec, Mapping)]
        skipped = len(raw_per_scene) - len(per_scene)
        if skipped:
            warnings.append(f"skipped {skipped} non-object per_scene entries")
    else:
        warnings.append("'per_scene' is not a JSON array; ignored")

    values: dict[str, list[float]] = {}
    protocol_values: dict[str, list[float]] = {}
    for rec in per_scene:
        for key, value in rec.items():
            num = _as_float(value)
            if num is None:
                continue
            if str(key) in _PROTOCOL_KEYS:
                protocol_values.setdefault(str(key), []).append(num)
            else:
                values.setdefault(str(key), []).append(num)

    summary_scalars: dict[str, float] = {}
    protocol_summary: dict[str, float] = {}
    meta: dict[str, Any] = {}
    for key, value in summary.items():
        num = _as_float(value)
        if num is None:
            meta[str(key)] = value
        elif str(key) in _PROTOCOL_KEYS:
            protocol_summary[str(key)] = num
        else:
            summary_scalars[str(key)] = num

    names = sorted(set(values) | set(summary_scalars))
    metrics: dict[str, dict[str, Any]] = {}
    for name in names:
        entry: dict[str, Any] = {
            "mean": None,
            "std": None,
            "n_scenes": 0,
            "source": None,
            "summary_value": summary_scalars.get(name),
            "direction": metric_direction(name),
        }
        if values.get(name):
            entry.update(_stats_from_values(values[name]))
            entry["source"] = "per_scene"
            sv = entry["summary_value"]
            if sv is not None and not math.isclose(
                sv, entry["mean"], rel_tol=1e-6, abs_tol=1e-9
            ):
                warnings.append(
                    f"summary[{name}]={sv!r} differs from per_scene mean "
                    f"{entry['mean']!r}; using per_scene mean"
                )
        elif name in summary_scalars:
            entry["mean"] = float(summary_scalars[name])
            entry["source"] = "summary"
        metrics[name] = entry

    protocol: dict[str, dict[str, Any]] = {}
    for key in sorted(set(protocol_values) | set(protocol_summary)):
        p_entry: dict[str, Any] = {
            "mean": None,
            "std": None,
            "n_scenes": 0,
            "source": None,
            "summary_value": protocol_summary.get(key),
        }
        if protocol_values.get(key):
            p_entry.update(_stats_from_values(protocol_values[key]))
            p_entry["source"] = "per_scene"
        elif key in protocol_summary:
            p_entry["mean"] = float(protocol_summary[key])
            p_entry["source"] = "summary"
        protocol[key] = p_entry

    summary_scenes = _as_float(summary.get("scenes"))
    if per_scene:
        scenes: int | None = len(per_scene)
        if summary_scenes is not None and int(summary_scenes) != len(per_scene):
            warnings.append(
                f"summary.scenes={int(summary_scenes)} but per_scene has "
                f"{len(per_scene)} entries; using per_scene count"
            )
    elif summary_scenes is not None:
        scenes = int(summary_scenes)
    else:
        scenes = None

    if not metrics:
        warnings.append("no numeric scalar metrics found")

    comparisons = _released_finetuned_comparisons(metrics)

    return {
        "label": label,
        "input": raw_input,
        "requested_path": requested_path,
        "metrics_path": str(metrics_path),
        "scenes": scenes,
        "n_per_scene": len(per_scene),
        "metrics": metrics,
        "protocol": protocol,
        "comparisons": comparisons,
        "meta": meta,
        "warnings": warnings,
    }


def _order_metric_names(names: Iterable[str]) -> list[str]:
    present = set(names)
    suffixes = sorted(
        {
            name[len("released_"):]
            for name in present
            if name.startswith("released_")
            and len(name) > len("released_")
            and ("finetuned_" + name[len("released_"):]) in present
        },
        key=_pair_sort_key,
    )
    ordered: list[str] = []
    for suffix in suffixes:
        ordered.append("released_" + suffix)
        ordered.append("finetuned_" + suffix)
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def _before_after_pairs(labels: Sequence[str]) -> list[tuple[str, str, str]]:
    label_set = set(labels)
    pairs: list[tuple[str, str, str]] = []
    for label in labels:
        if not label.endswith("_before"):
            continue
        stem = label[: -len("_before")]
        after = stem + "_after"
        if after in label_set:
            pairs.append((stem or "before_after", label, after))
    if "before" in label_set and "after" in label_set:
        pairs.append(("before_after", "before", "after"))
    return pairs


def _build_before_after(
    datasets: Sequence[Mapping[str, Any]], metric_order: Sequence[str]
) -> list[dict]:
    by_label = {ds["label"]: ds for ds in datasets}
    out: list[dict] = []
    for pair_name, before_label, after_label in _before_after_pairs(
        [ds["label"] for ds in datasets]
    ):
        before_ds = by_label[before_label]
        after_ds = by_label[after_label]
        rows: list[dict] = []
        for metric in metric_order:
            b_entry = before_ds["metrics"].get(metric)
            a_entry = after_ds["metrics"].get(metric)
            if not b_entry or not a_entry:
                continue
            b_val = b_entry.get("mean")
            a_val = a_entry.get("mean")
            if b_val is None or a_val is None:
                continue
            row = {
                "metric": metric,
                "before": float(b_val),
                "after": float(a_val),
            }
            row.update(_compare(metric, float(b_val), float(a_val)))
            rows.append(row)
        out.append(
            {
                "pair": pair_name,
                "before_label": before_label,
                "after_label": after_label,
                "metrics": rows,
            }
        )
    return out


def build_report(inputs: Sequence[str] | str, title: str | None = None) -> dict:
    """Build the bench report for a list of LABEL=PATH input specs."""
    if isinstance(inputs, (str, Path)):
        raw_inputs: list[Any] = [inputs]
    else:
        raw_inputs = list(inputs or [])
    if not raw_inputs:
        raise ValueError("build_report requires at least one LABEL=PATH input")

    datasets: list[dict] = []
    seen: dict[str, str] = {}
    for raw in raw_inputs:
        label, path_text = parse_input_spec(raw)
        metrics_path = resolve_metrics_path(path_text)
        if label is None:
            label = derive_label(metrics_path)
        if label in seen:
            raise ValueError(
                f"duplicate bench label {label!r}: {seen[label]!r} and {str(raw)!r}"
            )
        seen[label] = str(raw)
        payload = load_eval_metrics(metrics_path)
        datasets.append(
            _summarize_dataset(label, str(raw), path_text, metrics_path, payload)
        )

    metric_names = _order_metric_names(
        {name for ds in datasets for name in ds["metrics"]}
    )
    before_after = _build_before_after(datasets, metric_names)
    warnings = [f"{ds['label']}: {msg}" for ds in datasets for msg in ds["warnings"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "uni3d.gaussian.bench",
        "title": (str(title).strip() if title else None) or None,
        "inputs": datasets,
        "metrics": metric_names,
        "before_after": before_after,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def _fmt_num(value: Any, *, signed: bool = False, sig: int = 6) -> str:
    if value is None:
        return _EM_DASH
    try:
        num = float(value)
    except (TypeError, ValueError):
        return _EM_DASH
    if not math.isfinite(num):
        return _EM_DASH
    if num == 0:
        return "0"
    text = f"{num:.{sig}g}"
    if signed and num > 0:
        text = "+" + text
    return text


def _fmt_pct(value: Any) -> str:
    if value is None:
        return _EM_DASH
    try:
        num = float(value)
    except (TypeError, ValueError):
        return _EM_DASH
    if not math.isfinite(num):
        return _EM_DASH
    if num == 0:
        return "0.00%"
    return f"{num:+.2f}%"


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _direction_text(name: str) -> str:
    direction = metric_direction(name)
    if direction == "higher":
        return "越高越好 ↑"
    if direction == "lower":
        return "越低越好 ↓"
    if direction == "zero":
        return "越接近 0 越好"
    return "未知"


def _verdict_text(verdict: str) -> str:
    if verdict == "improved":
        return "改善"
    if verdict == "worsened":
        return "变差"
    if verdict == "unchanged":
        return "持平"
    return _EM_DASH


def _delta_cell(row: Mapping[str, Any] | None) -> str:
    if not row:
        return _EM_DASH
    text = _fmt_num(row.get("delta"), signed=True)
    verdict = _verdict_text(str(row.get("verdict", "unknown")))
    if verdict == _EM_DASH:
        return text
    return f"{text} ({verdict})"


def _stat_cell(entry: Mapping[str, Any] | None, scenes: int | None) -> str:
    if not entry or entry.get("mean") is None:
        return _EM_DASH
    text = _fmt_num(entry.get("mean"))
    if entry.get("std") is not None:
        text += " ± " + _fmt_num(entry.get("std"))
    if entry.get("source") == "summary":
        text += " †"
    n = entry.get("n_scenes")
    if (
        entry.get("source") == "per_scene"
        and n is not None
        and scenes is not None
        and int(n) != int(scenes)
    ):
        text += f" (n={int(n)})"
    return text


def _mean_cell(ds: Mapping[str, Any], name: str) -> str:
    entry = (ds.get("metrics") or {}).get(name)
    if not entry or entry.get("mean") is None:
        return _EM_DASH
    return _fmt_num(entry["mean"])


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a bench report (build_report output or bench payload) as Markdown."""
    title = (
        str(report.get("title") or DEFAULT_TITLE).replace("\n", " ").strip()
        or DEFAULT_TITLE
    )
    inputs = list(report.get("inputs") or [])
    metrics = list(report.get("metrics") or [])
    before_after = list(report.get("before_after") or [])
    lines: list[str] = [f"# {title}", ""]
    lines.append(
        f"> 由 uni3d.gaussian.bench 汇总 {len(inputs)} 份 eval metrics.json。"
        "mean/std 由 per_scene 数值标量重算（std 为样本标准差 ddof=1，n=1 时记 0）；"
        "per_scene 缺失的指标回退 summary（标 †，std 记 —）；— 表示缺字段。"
        "评测协议/元数据数值字段（step、scenes、unknown_tokens、max_scale、source_gaussians 等）"
        "不计入指标表，保留在 JSON 的 protocol 中。"
    )
    lines.append("")
    lines.append(
        "方向按指标名语义判定：mse/l1 等越低越好 ↓；acc/psnr/iou/f1/recall/precision 等越高越好 ↑；"
        "bias/shift 越接近 0 越好（按 |x| 比较）；其余记 未知。"
        "Δ 一律为 after − before（released 表为 finetuned − released），"
        "相对变化 = Δ / |before|（before=0 时记 —）。"
    )
    lines.append("")

    # 1) core comparison table
    lines.append("## 核心对比总表")
    lines.append("")
    core_header = [
        "label",
        "scenes",
        "released_latent_mse",
        "finetuned_latent_mse",
        "ΔMSE",
        "released_flag_acc",
        "finetuned_flag_acc",
        "Δacc",
        "vae_vs_source_psnr",
        "vae_yellow_bias",
    ]
    lines.append("| " + " | ".join(core_header) + " |")
    lines.append("| " + " | ".join(["---"] * len(core_header)) + " |")
    for ds in inputs:
        cmp_by_metric = {c.get("metric"): c for c in (ds.get("comparisons") or [])}
        scenes = ds.get("scenes")
        row = [str(ds.get("label", "")), _EM_DASH if scenes is None else str(scenes)]
        row.append(_mean_cell(ds, "released_latent_mse"))
        row.append(_mean_cell(ds, "finetuned_latent_mse"))
        row.append(_delta_cell(cmp_by_metric.get("latent_mse")))
        row.append(_mean_cell(ds, "released_flag_acc"))
        row.append(_mean_cell(ds, "finetuned_flag_acc"))
        row.append(_delta_cell(cmp_by_metric.get("flag_acc")))
        row.append(_mean_cell(ds, "vae_vs_source_psnr"))
        row.append(_mean_cell(ds, "vae_yellow_bias"))
        lines.append("| " + " | ".join(_md(cell) for cell in row) + " |")
    lines.append("")
    lines.append(
        "注：ΔMSE = finetuned_latent_mse − released_latent_mse，越低越好（负值=改善）；"
        "Δacc = finetuned_flag_acc − released_flag_acc，越高越好（正值=改善）；逐项判定见下一节。"
    )
    lines.append("")

    # 2) released -> finetuned delta table
    lines.append("## released → finetuned 逐项 delta 表")
    lines.append("")
    delta_rows = [
        (ds.get("label", ""), c)
        for ds in inputs
        for c in (ds.get("comparisons") or [])
    ]
    if delta_rows:
        header = [
            "label", "metric", "released", "finetuned",
            "Δ (finetuned−released)", "相对变化", "方向", "判定",
        ]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for label, c in delta_rows:
            row = [
                label,
                c.get("metric", ""),
                _fmt_num(c.get("released")),
                _fmt_num(c.get("finetuned")),
                _fmt_num(c.get("delta"), signed=True),
                _fmt_pct(c.get("rel_delta_pct")),
                _direction_text(str(c.get("metric", ""))),
                _verdict_text(str(c.get("verdict", "unknown"))),
            ]
            lines.append("| " + " | ".join(_md(cell) for cell in row) + " |")
    else:
        lines.append("（没有同时包含 released_X 与 finetuned_X 的指标对）")
    lines.append("")

    # 3) before -> after label pairs
    if before_after:
        lines.append("## before → after 对比（label 配对）")
        lines.append("")
        for pair in before_after:
            lines.append(
                f"### {_md(pair.get('before_label', ''))} → {_md(pair.get('after_label', ''))}"
            )
            lines.append("")
            rows = list(pair.get("metrics") or [])
            if not rows:
                lines.append("（无共同标量指标）")
                lines.append("")
                continue
            header = [
                "metric", "before", "after", "Δ (after−before)",
                "相对变化", "方向", "判定",
            ]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("| " + " | ".join(["---"] * len(header)) + " |")
            for r in rows:
                row = [
                    r.get("metric", ""),
                    _fmt_num(r.get("before")),
                    _fmt_num(r.get("after")),
                    _fmt_num(r.get("delta"), signed=True),
                    _fmt_pct(r.get("rel_delta_pct")),
                    _direction_text(str(r.get("metric", ""))),
                    _verdict_text(str(r.get("verdict", "unknown"))),
                ]
                lines.append("| " + " | ".join(_md(cell) for cell in row) + " |")
            lines.append("")

    # 4) full metric detail table
    lines.append("## 全部指标明细表")
    lines.append("")
    labels = [str(ds.get("label", "")) for ds in inputs]
    header = ["metric", "方向"] + labels
    lines.append("| " + " | ".join(_md(cell) for cell in header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for name in metrics:
        row = [name, _direction_text(name)]
        for ds in inputs:
            entry = (ds.get("metrics") or {}).get(name)
            row.append(_stat_cell(entry, ds.get("scenes")))
        lines.append("| " + " | ".join(_md(cell) for cell in row) + " |")
    lines.append("")
    lines.append(
        "注：± 为 per_scene 样本标准差（ddof=1）；† 表示仅 summary 标量（无 per_scene 样本，std 为 —）；"
        "(n=…) 表示该指标只覆盖部分 per_scene 场景。"
    )
    lines.append("")

    # 5) input path list
    lines.append("## 输入路径清单")
    lines.append("")
    header = ["label", "输入", "metrics.json", "scenes", "step", "checkpoint"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for ds in inputs:
        meta = ds.get("meta") or {}
        step_entry = (ds.get("protocol") or {}).get("step")
        step = (
            _fmt_num(step_entry.get("mean"))
            if step_entry and step_entry.get("mean") is not None
            else _EM_DASH
        )
        checkpoint = meta.get("checkpoint", _EM_DASH)
        row = [
            str(ds.get("label", "")),
            str(ds.get("input", "")),
            str(ds.get("metrics_path", "")),
            _EM_DASH if ds.get("scenes") is None else str(ds.get("scenes")),
            step,
            str(checkpoint) if checkpoint is not None else _EM_DASH,
        ]
        lines.append("| " + " | ".join(_md(cell) for cell in row) + " |")
    lines.append("")

    # 6) artifacts + warnings (only present on bench payloads)
    files = report.get("files")
    if isinstance(files, Mapping) and files:
        lines.append("## 产物")
        lines.append("")
        for key in ("markdown", "csv", "json"):
            if key in files:
                lines.append(f"- {key}: {_md(files[key])}")
        for key, value in files.items():
            if key not in ("markdown", "csv", "json"):
                lines.append(f"- {_md(key)}: {_md(value)}")
        lines.append("")

    warnings = list(report.get("warnings") or [])
    if warnings:
        lines.append("## 警告")
        lines.append("")
        for msg in warnings:
            lines.append(f"- {_md(msg)}")
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def csv_rows(report: Mapping[str, Any]) -> list[dict]:
    """Flatten a report into long-table rows: label, metric, stage, mean, std, n_scenes."""
    rows: list[dict] = []
    for ds in report.get("inputs") or []:
        dataset_metrics = ds.get("metrics") or {}
        for name in report.get("metrics") or []:
            entry = dataset_metrics.get(name)
            if not entry or entry.get("mean") is None:
                continue
            rows.append(
                {
                    "label": ds.get("label", ""),
                    "metric": name,
                    "stage": metric_stage(name),
                    "mean": float(entry["mean"]),
                    "std": None if entry.get("std") is None else float(entry["std"]),
                    "n_scenes": int(entry.get("n_scenes") or 0),
                }
            )
    return rows


def render_csv(report: Mapping[str, Any]) -> str:
    """Render the long-table CSV (header: label,metric,stage,mean,std,n_scenes)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in csv_rows(report):
        writer.writerow(
            [
                row["label"],
                row["metric"],
                row["stage"],
                f"{row['mean']:.12g}",
                "" if row["std"] is None else f"{row['std']:.12g}",
                row["n_scenes"],
            ]
        )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def bench(a: Any) -> dict:
    """Run gdit.sh bench: write <out>.md/.csv/.json and return the JSON payload."""
    out = getattr(a, "out", None)
    if out is None or str(out).strip() == "":
        raise ValueError("bench: --out PREFIX is required")
    raw_inputs = getattr(a, "inputs", None)
    if isinstance(raw_inputs, (str, Path)):
        raw_inputs = [raw_inputs]
    if not raw_inputs:
        raise ValueError("bench: --inputs LABEL=PATH [...] is required")
    title = getattr(a, "title", None)
    report = build_report(list(raw_inputs), title=title)

    out_text = str(out).strip()
    prefix = Path(out_text)
    md_path = Path(str(prefix) + ".md")
    csv_path = Path(str(prefix) + ".csv")
    json_path = Path(str(prefix) + ".json")

    payload = dict(report)
    payload["out_prefix"] = out_text
    payload["files"] = {
        "markdown": str(md_path.resolve()),
        "csv": str(csv_path.resolve()),
        "json": str(json_path.resolve()),
    }
    md_text = render_markdown(payload)
    csv_text = render_csv(payload)
    json_text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_text(md_path, md_text)
    _write_text(csv_path, csv_text)
    _write_text(json_path, json_text)
    print("BENCH OK " + out_text)
    return payload


__all__ = [
    "CSV_COLUMNS",
    "DEFAULT_TITLE",
    "bench",
    "build_report",
    "csv_rows",
    "derive_label",
    "load_eval_metrics",
    "metric_direction",
    "metric_stage",
    "parse_input_spec",
    "render_csv",
    "render_markdown",
    "resolve_metrics_path",
]

'''Rubble sparse V4 tile audit: count distribution, threshold sweep, manifest splits, GT sheet.

Pure CPU, read-only on the V4 dataset: reads only subsets/3dgs/index.jsonl and the
subsets/mv{8,16}/{train,val,test}.jsonl manifests; never opens PLY files, the GPU or the network.

Public pure helpers (independently testable): count_stats / count_histogram / parse_count,
parse_thresholds / sweep_thresholds, parse_bounds_xy / bounds_area_m2, load_manifest_rows /
match_manifests, resolve_image_path, make_contact_sheet / build_contact_sheet, sparse_audit.

CLI wiring: uni3d.gaussian.__main__ -> sparse-audit -> sparse_audit(a).
'''
from __future__ import annotations

import csv
import io
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from . import data as data_mod
from .common import SPLITS, resolve_min_gaussians

__all__ = [
    'DEFAULT_DATASET',
    'DEFAULT_THRESHOLDS',
    'DEFAULT_HIST_EDGES',
    'QUANTILE_LEVELS',
    'UNLISTED',
    'SHEET_NAME',
    'load_index',
    'filter_dataset',
    'row_dataset',
    'parse_count',
    'count_histogram',
    'count_stats',
    'parse_thresholds',
    'sweep_thresholds',
    'parse_bounds_xy',
    'bounds_area_m2',
    'count_per_m2',
    'resolve_image_path',
    'load_manifest_rows',
    'match_manifests',
    'make_contact_sheet',
    'build_contact_sheet',
    'sparse_audit',
]

UNLISTED = 'unlisted'
SPLIT_LABELS = (*SPLITS, UNLISTED)
DEFAULT_DATASET = 'rubble'
DEFAULT_THRESHOLDS = (0, 1000, 5000, 10000, 20000, 30000, 50000)
DEFAULT_HIST_EDGES = (0, 1000, 5000, 10000, 20000, 30000, 50000, 100000, 200000, 500000, 1000000, 5000000)
QUANTILE_LEVELS = (0, 5, 10, 25, 50, 75, 90, 95, 99, 100)
INDEX_REL = 'subsets/3dgs/index.jsonl'
SHEET_NAME = 'sparse_gt_sheet.jpg'
CSV_COLUMNS = (
    'sid', 'gs_key', 'tile', 'model', 'ply', 'count', 'split', 'prepare_split',
    'area_m2', 'count_per_m2', 'manifest_hits',
)


# ---------------------------------------------------------------------------
# Index + dataset filter
# ---------------------------------------------------------------------------

def _dataset_tokens(dataset):
    '''Parse a dataset selector: 'rubble', 'rubble,sciart', 'all' or empty -> None (all).'''
    token = str(dataset or '').strip()
    if not token or token.lower() == 'all':
        return None
    return {part.strip() for part in token.split(',') if part.strip()}


def row_dataset(row):
    '''Dataset of an index row: explicit row['dataset'] when non-empty, else gs_key prefix.'''
    ds = row.get('dataset')
    if ds is not None and str(ds).strip():
        return str(ds).strip()
    gs_key = str(row.get('gs_key') or '')
    return gs_key.split('/', 1)[0] if '/' in gs_key else ''


def _row_dataset_names(row):
    names = set()
    ds = row.get('dataset')
    if ds is not None and str(ds).strip():
        names.add(str(ds).strip())
    gs_key = str(row.get('gs_key') or '')
    if '/' in gs_key:
        names.add(gs_key.split('/', 1)[0])
    return names


def filter_dataset(rows, dataset=DEFAULT_DATASET):
    '''Keep rows whose gs_key prefix OR explicit dataset matches the selector.

    A selector of 'all' (or empty / None) disables filtering. Comma-separated selectors
    are accepted, mirroring data.prepare's --dataset handling.
    '''
    wanted = _dataset_tokens(dataset)
    if wanted is None:
        return list(rows)
    return [row for row in rows if _row_dataset_names(row) & wanted]


def load_index(root):
    '''Read <root>/subsets/3dgs/index.jsonl as a list of row dicts.'''
    path = Path(root) / INDEX_REL
    if not path.is_file():
        raise SystemExit(f'sparse-audit: index.jsonl not found: {path}')
    rows = []
    with open(path, encoding='utf-8') as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{lineno}: invalid JSON: {exc}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{lineno}: expected a JSON object')
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Count parsing / statistics
# ---------------------------------------------------------------------------

def parse_count(value):
    '''Best-effort non-negative integer count; missing / invalid / negative -> None.

    Accepts ints, finite integral-ish floats, numeric strings (commas / underscores
    allowed) and numpy scalars. A 0 count is valid and distinct from missing (None).
    '''
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        parsed = int(round(value))
        return parsed if parsed >= 0 else None
    if isinstance(value, str):
        text = value.strip().replace(',', '').replace('_', '')
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        parsed = int(round(number))
        return parsed if parsed >= 0 else None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    parsed = int(round(number))
    return parsed if parsed >= 0 else None


def _item_count(item):
    '''Count from either an index row dict or a raw count value.'''
    if isinstance(item, dict):
        return parse_count(item.get('count'))
    return parse_count(item)


def _clean_number(value, digits=2):
    '''Round finite numbers; return int when integral, None for NaN/inf/None.'''
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    rounded = round(number, digits)
    if rounded == int(rounded):
        return int(rounded)
    return rounded


def _quantile(sorted_values, level):
    '''Linear-interpolation percentile (same convention as numpy.percentile).'''
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * (float(level) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def _normalized_edges(edges=None):
    if edges is None:
        return tuple(DEFAULT_HIST_EDGES)
    try:
        values = sorted({int(edge) for edge in edges})
    except (TypeError, ValueError) as exc:
        raise ValueError('histogram edges must be integers') from exc
    if len(values) < 2:
        raise ValueError('histogram edges need at least two values')
    return tuple(values)


def count_histogram(items, edges=None):
    '''Histogram buckets [lo, hi) over present counts; missing counts are ignored.

    Returns one dict per interval plus a final open-ended bucket {'lo': last, 'hi': None}.
    Each dict has 'lo', 'hi', 'count'. Bucket counts sum to the number of present counts.
    '''
    edges = _normalized_edges(edges)
    counts = [_item_count(item) for item in items]
    bins = [{'lo': edges[i], 'hi': edges[i + 1], 'count': 0} for i in range(len(edges) - 1)]
    overflow = {'lo': edges[-1], 'hi': None, 'count': 0}
    for count in counts:
        if count is None:
            continue
        index = bisect_right(edges, count) - 1
        if index < 0:
            index = 0
        if index >= len(edges) - 1:
            overflow['count'] += 1
        else:
            bins[index]['count'] += 1
    return bins + [overflow]


def count_stats(items, hist_edges=None):
    '''Count distribution: total / quantiles / min / max / mean / histogram.

    'items' may be index rows (dicts with a 'count' field) or raw count values;
    None / invalid counts are counted in missing_count and excluded from the
    quantiles, min/max/mean and histogram.
    '''
    values = [_item_count(item) for item in items]
    present = sorted(count for count in values if count is not None)
    total = len(values)
    n = len(present)
    quantiles = {f'p{level}': _clean_number(_quantile(present, level)) for level in QUANTILE_LEVELS}
    edges = _normalized_edges(hist_edges)
    return {
        'total': total,
        'with_count': n,
        'missing_count': total - n,
        'min': present[0] if present else None,
        'max': present[-1] if present else None,
        'mean': _clean_number(sum(present) / n) if n else None,
        'median': quantiles.get('p50'),
        'quantiles': quantiles,
        'histogram_edges': list(edges),
        'histogram': count_histogram(present, edges),
    }


# ---------------------------------------------------------------------------
# Threshold parsing + sweep
# ---------------------------------------------------------------------------

def _coerce_threshold(value):
    if isinstance(value, bool):
        raise ValueError(f'invalid threshold: {value!r}')
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f'invalid threshold: {value!r}')
        return int(value)
    text = str(value).strip().replace('_', '').replace(',', '')
    if not text:
        raise ValueError('empty threshold')
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        raise ValueError(f'invalid threshold: {value!r}')
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f'invalid threshold: {value!r}')
    return int(number)


def parse_thresholds(raw=None):
    '''Normalize a comma/space separated string, scalar or iterable to sorted unique ints.

    None / empty -> DEFAULT_THRESHOLDS. Invalid tokens raise ValueError.
    '''
    if raw is None:
        return sorted(set(DEFAULT_THRESHOLDS))
    if isinstance(raw, bool):
        raise ValueError(f'invalid thresholds: {raw!r}')
    if isinstance(raw, (int, float)):
        tokens = [raw]
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return sorted(set(DEFAULT_THRESHOLDS))
        tokens = [token for token in re.split(r'[,\s]+', text) if token]
    else:
        try:
            tokens = list(raw)
        except TypeError as exc:
            raise ValueError(f'invalid thresholds: {raw!r}') from exc
        if not tokens:
            return sorted(set(DEFAULT_THRESHOLDS))
    return sorted({_coerce_threshold(token) for token in tokens})


def sweep_thresholds(rows, thresholds=None, split_map=None):
    '''For each threshold: kept = count >= t, sparse = count < t (missing counts separate).

    split_map is the data.v4_splits mapping gs_key -> train/val/test; tiles absent from it
    count as 'unlisted'. kept_splits / sparse_splits hold train/val/test/unlisted counts.
    Rows with a missing (None) count are neither kept nor sparse: kept + sparse +
    missing_count == total. Returns one dict per threshold, in ascending threshold order.
    '''
    thresholds = parse_thresholds(thresholds)
    split_map = split_map or {}
    items = []
    for row in rows:
        split = split_map.get(row.get('gs_key'), UNLISTED)
        if split not in SPLITS:
            split = UNLISTED
        items.append((parse_count(row.get('count')), split))
    out = []
    for threshold in thresholds:
        kept = 0
        sparse = 0
        missing = 0
        kept_splits = {label: 0 for label in SPLIT_LABELS}
        sparse_splits = {label: 0 for label in SPLIT_LABELS}
        for count, split in items:
            if count is None:
                missing += 1
            elif count >= threshold:
                kept += 1
                kept_splits[split] += 1
            else:
                sparse += 1
                sparse_splits[split] += 1
        out.append({
            'threshold': threshold,
            'kept': kept,
            'sparse': sparse,
            'missing_count': missing,
            'total': len(items),
            'kept_splits': kept_splits,
            'sparse_splits': sparse_splits,
        })
    return out


# ---------------------------------------------------------------------------
# bounds_xy_m -> area / count per m2 (best effort; unrecognised shapes are skipped)
# ---------------------------------------------------------------------------

def _finite_float(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _xy_pair(value):
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x = _finite_float(value[0])
        y = _finite_float(value[1])
        if x is not None and y is not None:
            return (x, y)
    return None


def parse_bounds_xy(bounds):
    '''Best-effort parse of index bounds_xy_m into (xmin, ymin, xmax, ymax).

    Accepted shapes: [[x0, y0], [x1, y1]] (point lists / polygons are bboxed),
    [xmin, ymin, xmax, ymax], {'min': [x, y], 'max': [x, y]},
    {'xmin': .., 'ymin': .., 'xmax': .., 'ymax': ..}, {'x': [lo, hi], 'y': [lo, hi]},
    or a JSON / comma / whitespace string of any of those. Anything else returns
    None so callers can skip area and density without failing the audit.
    '''
    if bounds is None:
        return None
    if isinstance(bounds, str):
        text = bounds.strip()
        if not text:
            return None
        try:
            bounds = json.loads(text)
        except json.JSONDecodeError:
            numbers = [_finite_float(part) for part in re.split(r'[,\s]+', text) if part]
            if len(numbers) != 4 or any(number is None for number in numbers):
                return None
            xs = [numbers[0], numbers[2]]
            ys = [numbers[1], numbers[3]]
            return (min(xs), min(ys), max(xs), max(ys))
    points = []
    if isinstance(bounds, dict):
        lowered = {str(key).lower(): value for key, value in bounds.items()}
        for key_min, key_max in (
            ('min', 'max'), ('min_xy', 'max_xy'), ('xy_min', 'xy_max'),
            ('lower', 'upper'), ('lo', 'hi'), ('min_xy_m', 'max_xy_m'),
        ):
            if key_min in lowered and key_max in lowered:
                first = _xy_pair(lowered[key_min])
                second = _xy_pair(lowered[key_max])
                if first is not None and second is not None:
                    points = [first, second]
                    break
        if not points:
            for keys in (
                ('xmin', 'ymin', 'xmax', 'ymax'),
                ('min_x', 'min_y', 'max_x', 'max_y'),
                ('x_min', 'y_min', 'x_max', 'y_max'),
                ('x0', 'y0', 'x1', 'y1'),
            ):
                if all(key in lowered for key in keys):
                    numbers = [_finite_float(lowered[key]) for key in keys]
                    if all(number is not None for number in numbers):
                        xs = [numbers[0], numbers[2]]
                        ys = [numbers[1], numbers[3]]
                        return (min(xs), min(ys), max(xs), max(ys))
        if not points:
            xv = lowered.get('x')
            yv = lowered.get('y')
            if isinstance(xv, (list, tuple)) and len(xv) >= 2 and isinstance(yv, (list, tuple)) and len(yv) >= 2:
                xs = [_finite_float(xv[0]), _finite_float(xv[1])]
                ys = [_finite_float(yv[0]), _finite_float(yv[1])]
                if all(value is not None for value in xs + ys):
                    return (min(xs), min(ys), max(xs), max(ys))
        if not points:
            return None
    elif isinstance(bounds, (list, tuple)):
        if len(bounds) == 0:
            return None
        flat = [_finite_float(value) for value in bounds]
        if len(bounds) == 4 and all(value is not None for value in flat):
            xs = [flat[0], flat[2]]
            ys = [flat[1], flat[3]]
            return (min(xs), min(ys), max(xs), max(ys))
        for item in bounds:
            pair = _xy_pair(item)
            if pair is None:
                return None
            points.append(pair)
    else:
        return None
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return (min(xs), min(ys), max(xs), max(ys))


def bounds_area_m2(bounds):
    '''Bounding rectangle area in m2 from bounds_xy_m, or None if unparseable / degenerate.'''
    parsed = parse_bounds_xy(bounds)
    if parsed is None:
        return None
    x0, y0, x1, y1 = parsed
    area = (x1 - x0) * (y1 - y0)
    if not math.isfinite(area) or area <= 0:
        return None
    return area


def count_per_m2(count, area):
    '''count / area, or None when count or a positive finite area is unavailable.'''
    if count is None or area is None:
        return None
    if not math.isfinite(area) or area <= 0:
        return None
    density = count / area
    return density if math.isfinite(density) else None


# ---------------------------------------------------------------------------
# Manifest reading / matching and GT image path resolution
# ---------------------------------------------------------------------------

def resolve_image_path(root, rel_path):
    '''Resolve a manifest view image path against root (same rules as cameras._resolve_image_path).

    Strips a leading 'data/nvs_dataset_v3' prefix, rejects '..' components, accepts
    absolute paths as-is, and returns the Path only when the file exists (else None).
    '''
    if rel_path is None:
        return None
    text = str(rel_path).strip()
    if not text:
        return None
    path = Path(text)
    parts = path.parts
    if len(parts) >= 2 and parts[0].lower() == 'data' and parts[1].lower() == 'nvs_dataset_v3':
        path = Path(*parts[2:]) if len(parts) > 2 else Path()
    if any(part == '..' for part in path.parts):
        return None
    full = path if path.is_absolute() else (Path(root) / path)
    try:
        return full if full.is_file() else None
    except OSError:
        return None


def load_manifest_rows(root):
    '''Load all V4 mv8/mv16 manifest rows as flat records (split, views, images, ...).

    Nested subsets/mv{N}/{split}.jsonl is preferred, with the flat
    subsets/mv{N}_{split}.jsonl fallback accepted. Each record carries split, views
    (8 or 16), path (root-relative), gs_key, tile, dataset and the list of view image
    strings (view['image'], falling back to view['image_path']). Missing files are skipped.
    '''
    root = Path(root)
    records = []
    for view_count in (8, 16):
        for split in SPLITS:
            path = root / 'subsets' / f'mv{view_count}' / f'{split}.jsonl'
            if not path.is_file():
                path = root / 'subsets' / f'mv{view_count}_{split}.jsonl'
            if not path.is_file():
                continue
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                rel = str(path)
            with open(path, encoding='utf-8') as fh:
                for lineno, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        manifest_row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f'{path}:{lineno}: invalid JSON: {exc}') from exc
                    if not isinstance(manifest_row, dict):
                        continue
                    gs_key = manifest_row.get('gs_key')
                    tile = manifest_row.get('tile')
                    dataset = manifest_row.get('dataset')
                    if (dataset is None or str(dataset).strip() == '') and gs_key:
                        dataset = str(gs_key).split('/', 1)[0]
                    images = []
                    raw_views = manifest_row.get('views')
                    if isinstance(raw_views, list):
                        for view in raw_views:
                            if not isinstance(view, dict):
                                continue
                            image = view.get('image')
                            if image is None:
                                image = view.get('image_path')
                            if isinstance(image, str) and image:
                                images.append(image)
                    records.append({
                        'split': split,
                        'views': view_count,
                        'path': rel,
                        'gs_key': gs_key,
                        'tile': tile,
                        'dataset': dataset,
                        'images': images,
                    })
    return records


def match_manifests(manifest_rows, rows):
    '''Match manifest records to index rows the way data.v4_splits does.

    Exact gs_key wins; otherwise fall back to (dataset, basename(tile)) built from the
    index rows' gs_key prefix + tile. Returns gs_key -> list of manifest records in
    load order (mv8 before mv16, train before val before test).
    '''
    by_key = {}
    by_tile = {}
    for row in rows:
        gs_key = row.get('gs_key')
        if not gs_key:
            continue
        by_key[gs_key] = gs_key
        if row.get('tile') is not None:
            dataset = str(gs_key).split('/', 1)[0]
            by_tile[(dataset, str(row.get('tile')).split('/')[-1])] = gs_key
    matched = defaultdict(list)
    for record in manifest_rows:
        gs_key = record.get('gs_key')
        key = by_key.get(gs_key) if gs_key else None
        if key is None:
            dataset = record.get('dataset')
            tile = record.get('tile')
            if dataset is not None and tile is not None:
                key = by_tile.get((str(dataset), str(tile).split('/')[-1]))
        if key is not None:
            matched[key].append(record)
    return dict(matched)


def _candidate_records(tile, records):
    '''Manifest records whose split matches the mapped split first, then the rest.'''
    split = tile.get('split') or UNLISTED
    preferred = [record for record in records if record.get('split') == split]
    rest = [record for record in records if record.get('split') != split]
    return preferred + rest


def _display_path(root, full):
    try:
        return full.relative_to(root).as_posix()
    except ValueError:
        return str(full)


def _draw_placeholder(draw, x, y, size, font):
    text = 'missing GT image'
    try:
        box = draw.textbbox((0, 0), text, font=font)
        text_w = box[2] - box[0]
        text_h = box[3] - box[1]
        draw.text((x + (size - text_w) / 2 - box[0], y + (size - text_h) / 2 - box[1]), text, font=font, fill=(190, 190, 190))
    except Exception:
        draw.text((x + 8, y + size // 2 - 6), text, font=font, fill=(190, 190, 190))


def make_contact_sheet(
    cells,
    out_path,
    *,
    views=1,
    columns=None,
    thumb_size=256,
    gap=10,
    pad=10,
    title_height=24,
):
    '''Render one thumbnail block per cell into a row-major JPEG contact sheet.

    Each cell is {'title': str, 'images': [path, ...]}; at most 'views' images are
    placed and missing slots get a gray placeholder. Titles are forced to ASCII because
    Pillow's default font has no CJK glyphs. Returns layout stats; raises RuntimeError
    when Pillow is unavailable and ValueError for an empty cell list.
    '''
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError('Pillow is required for the sparse GT contact sheet') from exc
    cells = list(cells)
    if not cells:
        raise ValueError('cannot render an empty contact sheet')
    views = max(1, int(views))
    thumb_size = max(32, int(thumb_size))
    gap = max(0, int(gap))
    pad = max(0, int(pad))
    title_height = max(12, int(title_height))
    out_path = Path(out_path)

    def _font(size):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()
        except Exception:
            return None

    title_font = _font(14)
    small_font = _font(12)
    probe = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    titles = [str(cell.get('title', '')).encode('ascii', 'replace').decode('ascii') for cell in cells]

    def _text_width(text, font):
        if font is None:
            return 7.0 * len(text)
        try:
            return float(probe.textlength(text, font=font))
        except Exception:
            try:
                return float(font.getlength(text))
            except Exception:
                return 7.0 * len(text)

    block_w = views * thumb_size + (views - 1) * gap
    widest = max(_text_width(title, title_font) for title in titles)
    block_w = max(block_w, int(math.ceil(widest)) + 2)
    total = len(cells)
    if columns is None:
        columns = max(1, min(4, (1440 - 2 * pad + gap) // max(1, block_w + gap)))
    columns = max(1, min(int(columns), total))
    rows = int(math.ceil(total / float(columns)))
    width = 2 * pad + columns * block_w + (columns - 1) * gap
    height = 2 * pad + rows * (title_height + thumb_size) + (rows - 1) * gap
    sheet = Image.new('RGB', (max(1, width), max(1, height)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    placed = 0
    failed = 0
    for index, cell in enumerate(cells):
        col = index % columns
        row = index // columns
        x0 = pad + col * (block_w + gap)
        y0 = pad + row * (title_height + thumb_size + gap)
        draw.text((x0, y0 + 3), titles[index], font=title_font, fill=(240, 240, 240))
        images = list(cell.get('images') or [])[:views]
        for slot in range(views):
            sx = x0 + slot * (thumb_size + gap)
            sy = y0 + title_height
            draw.rectangle([sx, sy, sx + thumb_size - 1, sy + thumb_size - 1], fill=(48, 48, 48))
            image = images[slot] if slot < len(images) else None
            drawn = False
            if image is not None:
                try:
                    with Image.open(image) as im:
                        thumb = im.convert('RGB')
                        resampling = getattr(Image, 'Resampling', Image)
                        thumb.thumbnail((thumb_size, thumb_size), resampling.LANCZOS)
                        px = sx + (thumb_size - thumb.width) // 2
                        py = sy + (thumb_size - thumb.height) // 2
                        sheet.paste(thumb, (px, py))
                    placed += 1
                    drawn = True
                except Exception:
                    failed += 1
            if not drawn:
                _draw_placeholder(draw, sx, sy, thumb_size, small_font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format='JPEG', quality=88)
    return {
        'path': str(out_path),
        'width': sheet.width,
        'height': sheet.height,
        'columns': columns,
        'rows': rows,
        'tiles': total,
        'views': views,
        'images_placed': placed,
        'images_read_failed': failed,
        'titles': titles,
    }


def build_contact_sheet(
    tiles,
    matched,
    root,
    out_path,
    *,
    views=1,
    sheet_limit=24,
    **render_kwargs,
):
    '''Resolve manifest GT views for the first sheet_limit tiles and render the JPEG.

    'tiles' must already be ordered most-usable-first (count descending) and 'matched' is
    the output of match_manifests. Missing image files / missing manifest rows are counted
    (not fatal) and get gray placeholder slots. Returns the sheet info stored in
    sparse_audit.json under the top-level 'sheet' key.
    '''
    root = Path(root)
    out_path = Path(out_path)
    views = max(1, int(views))
    limit = max(0, int(sheet_limit))
    selected = list(tiles[:limit])
    info = {
        'requested': True,
        'generated': False,
        'path': str(out_path),
        'file': out_path.name,
        'sheet_limit': limit,
        'views': views,
        'tiles_requested': len(selected),
        'tiles_shown': 0,
        'images_shown': 0,
        'images_unreadable': 0,
        'missing_images': 0,
        'missing_slots': 0,
        'tiles_without_images': 0,
        'tiles_without_manifest': 0,
        'missing_image_refs': [],
        'tiles': [],
    }
    if not selected:
        info['reason'] = 'no sparse tiles' if not tiles else 'sheet_limit <= 0'
        return info
    cells = []
    all_missing_refs = []
    for tile in selected:
        gs_key = tile.get('gs_key')
        records = matched.get(gs_key, []) if gs_key is not None else []
        found = []
        found_paths = []
        missing_refs = []
        seen = set()
        for record in _candidate_records(tile, records):
            if len(found) >= views:
                break
            for rel in record.get('images', []):
                if len(found) >= views:
                    break
                full = resolve_image_path(root, rel)
                if full is None:
                    if rel not in missing_refs:
                        missing_refs.append(rel)
                    continue
                try:
                    dedupe_key = str(full.resolve()).lower()
                except OSError:
                    dedupe_key = str(full).lower()
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                found.append({'rel': rel, 'path': _display_path(root, full)})
                found_paths.append(full)
        hits = []
        for record in records:
            hit = f"mv{record.get('views')}:{record.get('split')}"
            if hit not in hits:
                hits.append(hit)
        all_missing_refs.extend(missing_refs)
        info['tiles'].append({
            'sid': tile.get('sid'),
            'gs_key': gs_key,
            'count': tile.get('count'),
            'split': tile.get('split', UNLISTED),
            'images': found,
            'missing_images': missing_refs,
            'missing_slots': max(0, views - len(found)),
            'manifest_hits': hits,
        })
        if not found:
            info['tiles_without_images'] += 1
        if not records:
            info['tiles_without_manifest'] += 1
        title = f"{tile.get('sid')} | count={tile.get('count')} | split={tile.get('split', UNLISTED)}"
        cells.append({'title': title, 'images': [str(path) for path in found_paths]})
    rendered = make_contact_sheet(cells, out_path, views=views, **render_kwargs)
    info.update({
        'generated': True,
        'path': rendered['path'],
        'width': rendered['width'],
        'height': rendered['height'],
        'columns': rendered['columns'],
        'rows': rendered['rows'],
        'tiles_shown': rendered['tiles'],
        'images_shown': rendered['images_placed'],
        'images_unreadable': rendered['images_read_failed'],
    })
    info['missing_images'] = len(all_missing_refs) + rendered['images_read_failed']
    info['missing_image_refs'] = all_missing_refs
    info['missing_slots'] = max(0, len(selected) * views - rendered['images_placed'])
    return info


# ---------------------------------------------------------------------------
# Markdown / CSV writers and the sparse_audit entry point
# ---------------------------------------------------------------------------

def _fmt_md(value):
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        text = f'{value:.4f}'.rstrip('0').rstrip('.')
        return text or '0'
    return str(value).replace('|', '\\|').replace('\n', ' ')


def _hist_label(bucket):
    high = bucket.get('hi')
    if high is None:
        return f"n >= {bucket.get('lo')}"
    return f"{bucket.get('lo')} <= n < {high}"


def _md_table(lines, headers, rows):
    lines.append('| ' + ' | '.join(headers) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(headers)) + ' |')
    for row in rows:
        lines.append('| ' + ' | '.join(_fmt_md(value) for value in row) + ' |')


def _render_markdown(result):
    stats = result['stats']
    quantiles = stats['quantiles']
    sweep = result['sweep']
    sparse = result['sparse_rows']
    by_split = result['sparse_by_split']
    threshold = result['current_threshold']
    lines = []
    lines.append(f"# sparse-audit: {result['dataset']}")
    lines.append('')
    lines.append(f"- root: {result['root']}")
    lines.append(f"- index: {result['index_path']}")
    lines.append(f"- rows after dataset filter: **{stats['total']}** (with count {stats['with_count']}, missing count {stats['missing_count']})")
    lines.append(f"- current default threshold (common.resolve_min_gaussians): **{threshold}**")
    lines.append(f"- sparse now (count < {threshold}): **{len(sparse)}** (train {by_split.get('train', 0)}, val {by_split.get('val', 0)}, test {by_split.get('test', 0)}, unlisted {by_split.get('unlisted', 0)})")
    lines.append('')
    lines.append('## Count distribution')
    lines.append('')
    _md_table(lines, ['statistic', 'value'], [
        ['total', stats['total']],
        ['with count', stats['with_count']],
        ['missing count', stats['missing_count']],
        ['min', stats['min']],
        ['max', stats['max']],
        ['mean', stats['mean']],
        ['median', stats['median']],
        *[[f'p{level}', quantiles.get(f'p{level}')] for level in QUANTILE_LEVELS],
    ])
    lines.append('')
    lines.append('### Histogram')
    lines.append('')
    _md_table(lines, ['count range', 'tiles'], [[_hist_label(bucket), bucket.get('count', 0)] for bucket in stats['histogram']])
    lines.append('')
    lines.append(f"Missing count rows are excluded from the histogram and quantiles ({stats['missing_count']} row(s)).")
    lines.append('')
    lines.append('## Threshold sweep')
    lines.append('')
    _md_table(lines, ['threshold', 'kept', 'sparse', 'missing', 'kept train', 'kept val', 'kept test', 'kept unlisted'], [
        [entry['threshold'], entry['kept'], entry['sparse'], entry['missing_count'],
         entry['kept_splits'].get('train', 0), entry['kept_splits'].get('val', 0),
         entry['kept_splits'].get('test', 0), entry['kept_splits'].get('unlisted', 0)]
        for entry in sweep
    ])
    lines.append('')
    lines.append('kept = count >= threshold; sparse = count < threshold; missing counts are neither kept nor sparse.')
    lines.append('')
    lines.append(f'## Current sparse tiles (count < {threshold})')
    lines.append('')
    lines.append(f'{len(sparse)} sparse tiles; split = manifest split from data.v4_splits (unlisted if absent).')
    lines.append('')
    lines.append(f"### Top sparse (top {len(result['top_sparse'])})")
    lines.append('')
    if result['top_sparse']:
        _md_table(lines, ['sid', 'count', 'split', 'prepare_split', 'area_m2', 'count_per_m2', 'manifest_hits'], [
            [row.get('sid'), row.get('count'), row.get('split'), row.get('prepare_split'), row.get('area_m2'), row.get('count_per_m2'), ', '.join(row.get('manifest_hits') or [])]
            for row in result['top_sparse']
        ])
    else:
        lines.append('No sparse tiles at the current threshold.')
    lines.append('')
    lines.append(f"### Manifest val/test sparse tiles ({len(result['manifest_val_test_sparse'])})")
    lines.append('')
    if result['manifest_val_test_sparse']:
        _md_table(lines, ['sid', 'count', 'split', 'manifest_hits', 'area_m2', 'count_per_m2'], [
            [row.get('sid'), row.get('count'), row.get('split'), ', '.join(row.get('manifest_hits') or []), row.get('area_m2'), row.get('count_per_m2')]
            for row in result['manifest_val_test_sparse']
        ])
    else:
        lines.append('None of the current sparse tiles is present in a manifest val/test split.')
    lines.append('')
    lines.append(f'### All current sparse tiles ({len(sparse)})')
    lines.append('')
    if sparse:
        _md_table(lines, ['sid', 'count', 'split', 'tile', 'manifest_hits'], [
            [row.get('sid'), row.get('count'), row.get('split'), row.get('tile'), ', '.join(row.get('manifest_hits') or [])]
            for row in sparse
        ])
    else:
        lines.append('No sparse tiles at the current threshold.')
    lines.append('')
    lines.append(f"## Preview targets (top {len(result['preview_targets'])})")
    lines.append('')
    lines.append('Split is what data.prepare would assign (manifest split, or train when unlisted).')
    lines.append('')
    if result['preview_targets']:
        _md_table(lines, ['sid', 'split', 'count'], [[target['sid'], target['split'], target['count']] for target in result['preview_targets']])
    else:
        lines.append('No preview targets.')
    lines.append('')
    lines.append('## GT contact sheet')
    lines.append('')
    sheet = result.get('sheet') or {}
    lines.append(f"- requested: {'yes' if sheet.get('requested') else 'no'}")
    lines.append(f"- generated: {'yes' if sheet.get('generated') else 'no'}")
    if sheet.get('generated'):
        lines.append(f"- file: {sheet.get('path')}")
        lines.append(f"- size: {sheet.get('width')}x{sheet.get('height')}, grid {sheet.get('columns')}x{sheet.get('rows')}")
        lines.append(f"- tiles shown: {sheet.get('tiles_shown')} / {sheet.get('tiles_requested')}")
        lines.append(f"- images shown: {sheet.get('images_shown')}")
        lines.append(f"- missing image refs: {sheet.get('missing_images')} (unreadable: {sheet.get('images_unreadable', 0)})")
        lines.append(f"- missing view slots: {sheet.get('missing_slots')}")
        lines.append(f"- tiles without images: {sheet.get('tiles_without_images')}, tiles without manifest: {sheet.get('tiles_without_manifest')}")
        refs = sheet.get('missing_image_refs') or []
        if refs:
            lines.append('- missing image refs:')
            for ref in refs[:50]:
                lines.append(f'  - {_fmt_md(ref)}')
            if len(refs) > 50:
                lines.append(f'  - ... and {len(refs) - 50} more (see sparse_audit.json)')
    elif sheet.get('requested'):
        lines.append(f"- reason: {sheet.get('reason', 'not generated')}")
    else:
        lines.append('- not requested (pass --sheet to build sparse_gt_sheet.jpg)')
    lines.append('')
    lines.append('## Files')
    lines.append('')
    outputs = result.get('outputs') or {}
    for key in ('json', 'md', 'csv', 'txt', 'sheet'):
        name = outputs.get(key)
        if name:
            lines.append(f'- {name}')
    lines.append('')
    lines.append('## Notes')
    lines.append('')
    lines.append('- count missing (null): excluded from kept/sparse and from sparse_rows; see missing_count / unknown_count_rows.')
    lines.append('- split = manifest split from data.v4_splits (test > val > train override; unlisted if absent).')
    lines.append('- prepare_split = the split prepare would use: manifest split when listed, otherwise train.')
    lines.append('- sparse_rows are sorted by count descending; top_sparse = first --top rows; preview_targets uses prepare_split.')
    lines.append('- area_m2 = bbox area from bounds_xy_m; count_per_m2 = count / area_m2; both null when bounds are unparseable.')
    return '\n'.join(lines)


def _render_sparse_csv(rows):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow([
            row.get('sid', ''),
            row.get('gs_key', ''),
            row.get('tile', ''),
            row.get('model', ''),
            row.get('ply', ''),
            row.get('count', ''),
            row.get('split', ''),
            row.get('prepare_split', ''),
            row.get('area_m2', ''),
            row.get('count_per_m2', ''),
            ';'.join(row.get('manifest_hits') or []),
        ])
    return buffer.getvalue()


def _write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(text)


def _slug(text):
    '''Use data._slug (the same sid prepare uses for unique gs_keys), with a local fallback.'''
    function = getattr(data_mod, '_slug', None)
    if callable(function):
        try:
            return function(text)
        except Exception:
            pass
    return re.sub(r'[^A-Za-z0-9._-]+', '_', str(text)).strip('_') or 'item'


def sparse_audit(a):
    '''Run the rubble sparse-tile audit for argparse args 'a' and return the JSON payload.

    Attributes read (missing ones fall back): root (required), dataset ('rubble'), out
    (required), thresholds (default "0,1000,5000,10000,20000,30000,50000"), sheet (False),
    sheet_limit (24), views (1), top (20), optional min_gaussians override.

    Writes into OUT_DIR: sparse_audit.json, sparse_audit.md, sparse_tiles.csv (sid first
    column), sparse_tiles.txt (one sid per line), and sparse_gt_sheet.jpg when sheet is set.
    JSON top-level keys include sparse_rows, top_sparse and preview_targets. The last line
    printed is exactly 'SPARSE-AUDIT OK <out>'.
    '''
    root_arg = getattr(a, 'root', None)
    if root_arg is None or str(root_arg).strip() == '':
        raise SystemExit('sparse-audit: --root is required')
    out_arg = getattr(a, 'out', None)
    if out_arg is None or str(out_arg).strip() == '':
        raise SystemExit('sparse-audit: --out is required')
    root = Path(root_arg)
    out_dir = Path(out_arg)
    dataset = getattr(a, 'dataset', None) or DEFAULT_DATASET
    thresholds = parse_thresholds(getattr(a, 'thresholds', None))
    top_n = getattr(a, 'top', 20)
    top_n = 20 if top_n is None else max(0, int(top_n))
    sheet_requested = bool(getattr(a, 'sheet', False))
    sheet_limit = getattr(a, 'sheet_limit', 24)
    sheet_limit = 24 if sheet_limit is None else max(0, int(sheet_limit))
    views_arg = getattr(a, 'views', 1)
    views_arg = 1 if views_arg is None else max(1, int(views_arg))

    all_rows = load_index(root)
    rows = filter_dataset(all_rows, dataset)
    if not rows:
        raise SystemExit(f'sparse-audit: no rows for dataset {dataset!r} in {root / INDEX_REL}')

    keyed_rows = [row for row in rows if row.get('gs_key')]
    split_map = data_mod.v4_splits(root, keyed_rows) if keyed_rows else {}
    split_map = split_map or {}
    manifest_rows = load_manifest_rows(root)
    matched = match_manifests(manifest_rows, rows)
    min_override = getattr(a, 'min_gaussians', None)
    current_threshold = int(resolve_min_gaussians(dataset, override=min_override))

    stats = count_stats(rows)
    sweep = sweep_thresholds(rows, thresholds, split_map)

    prepared = []
    with_bounds_count = 0
    area_count = 0
    unparsed_count = 0
    area_total = 0.0
    for row in rows:
        count = parse_count(row.get('count'))
        raw_bounds = row.get('bounds_xy_m')
        has_bounds = raw_bounds is not None and raw_bounds != '' and raw_bounds != [] and raw_bounds != {}
        area = bounds_area_m2(raw_bounds)
        if has_bounds:
            with_bounds_count += 1
        if area is not None:
            area_count += 1
            area_total += area
        elif has_bounds:
            unparsed_count += 1
        density = count_per_m2(count, area) if area is not None else None
        gs_key = row.get('gs_key')
        split = split_map.get(gs_key, UNLISTED) if gs_key else UNLISTED
        if split not in SPLITS:
            split = UNLISTED
        prepared.append({
            'row': row,
            'gs_key': gs_key,
            'sid': _slug(gs_key if gs_key is not None else ''),
            'count': count,
            'area_m2': _clean_number(area, 4) if area is not None else None,
            'count_per_m2': _clean_number(density, 3) if density is not None else None,
            'split': split,
        })

    unknown_rows = [
        {
            'sid': item['sid'],
            'gs_key': item['gs_key'],
            'tile': item['row'].get('tile'),
            'model': item['row'].get('model'),
            'count': None,
            'split': item['split'],
        }
        for item in prepared
        if item['count'] is None
    ]

    def _hits(gs_key):
        hits = []
        for record in matched.get(gs_key, []):
            hit = f"mv{record.get('views')}:{record.get('split')}"
            if hit not in hits:
                hits.append(hit)
        return hits

    sparse_rows = []
    for item in prepared:
        if item['count'] is None or item['count'] >= current_threshold:
            continue
        row = item['row']
        gs_key = item['gs_key']
        split = item['split']
        sparse_rows.append({
            'sid': item['sid'],
            'gs_key': gs_key,
            'tile': row.get('tile'),
            'model': row.get('model'),
            'ply': row.get('ply'),
            'dataset': row_dataset(row),
            'count': item['count'],
            'split': split,
            'manifest_split': split,
            'prepare_split': split if split in SPLITS else 'train',
            'area_m2': item['area_m2'],
            'count_per_m2': item['count_per_m2'],
            'manifest_hits': _hits(gs_key),
            'manifest_val_test': bool(split in ('val', 'test') or any(record.get('split') in ('val', 'test') for record in matched.get(gs_key, []))),
        })
    sparse_rows.sort(key=lambda row: (-row['count'], str(row['gs_key'])))

    sparse_by_split = {label: 0 for label in SPLIT_LABELS}
    for row in sparse_rows:
        sparse_by_split[row['split']] += 1
    manifest_val_test_sparse = [row for row in sparse_rows if row['manifest_val_test']]
    top_sparse = sparse_rows[:top_n]
    preview_targets = [
        {'sid': row['sid'], 'split': row['prepare_split'], 'count': row['count']}
        for row in top_sparse
    ]

    bounds_summary = {
        'rows_total': len(rows),
        'rows_with_bounds': with_bounds_count,
        'rows_without_bounds': len(rows) - with_bounds_count,
        'area_available': area_count,
        'area_unparsed': unparsed_count,
        'area_total_m2': _clean_number(area_total, 3) if area_total else 0,
        'sparse_area_available': sum(1 for row in sparse_rows if row.get('area_m2') is not None),
    }
    gs_keys = [str(item['gs_key']) for item in prepared if item['gs_key']]
    key_counts = Counter(gs_keys)
    duplicate_keys = sorted(key for key, count in key_counts.items() if count > 1)
    duplicates = {
        'unique_gs_keys': len(key_counts),
        'duplicate_gs_key_rows': len(gs_keys) - len(key_counts),
        'duplicate_gs_keys': duplicate_keys,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / SHEET_NAME
    if sheet_requested:
        sheet_info = build_contact_sheet(sparse_rows, matched, root, sheet_path, views=views_arg, sheet_limit=sheet_limit)
    else:
        sheet_info = {
            'requested': False,
            'generated': False,
            'path': None,
            'file': SHEET_NAME,
            'sheet_limit': sheet_limit,
            'views': views_arg,
            'tiles_requested': 0,
            'tiles_shown': 0,
            'images_shown': 0,
            'images_unreadable': 0,
            'missing_images': 0,
            'missing_slots': 0,
            'tiles_without_images': 0,
            'tiles_without_manifest': 0,
            'missing_image_refs': [],
            'tiles': [],
        }

    outputs = {
        'json': 'sparse_audit.json',
        'md': 'sparse_audit.md',
        'csv': 'sparse_tiles.csv',
        'txt': 'sparse_tiles.txt',
        'sheet': SHEET_NAME if sheet_info.get('generated') else None,
    }
    result = {
        'dataset': str(dataset),
        'root': str(root),
        'out_dir': str(out_dir),
        'index_path': str(root / INDEX_REL),
        'current_threshold': current_threshold,
        'default_threshold': current_threshold,
        'thresholds': thresholds,
        'stats': stats,
        'sweep': sweep,
        'sparse_by_split': sparse_by_split,
        'sparse_rows': sparse_rows,
        'top_sparse': top_sparse,
        'preview_targets': preview_targets,
        'manifest_val_test_sparse': manifest_val_test_sparse,
        'unknown_count_rows': unknown_rows,
        'bounds_summary': bounds_summary,
        'duplicates': duplicates,
        'sheet': sheet_info,
        'outputs': outputs,
    }

    _write_text(out_dir / 'sparse_audit.json', json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    _write_text(out_dir / 'sparse_audit.md', _render_markdown(result) + '\n')
    _write_text(out_dir / 'sparse_tiles.csv', _render_sparse_csv(sparse_rows))
    text_lines = '\n'.join(str(row['sid']) for row in sparse_rows)
    if text_lines:
        text_lines += '\n'
    _write_text(out_dir / 'sparse_tiles.txt', text_lines)
    print('SPARSE-AUDIT OK ' + str(out_arg), flush=True)
    return result

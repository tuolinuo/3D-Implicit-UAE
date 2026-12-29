'''CPU tests for uni3d.gaussian.sparse (sparse-audit) on a synthetic V4 root.

A TempDirectory holds index.jsonl, mv8/mv16 manifests and tiny PNGs; assertions cover
count statistics, threshold sweep, manifest split hits, sparse lists, the JSON contract,
CSV/TXT outputs and the GT contact sheet. No real V4 data, no GPU and no network.
'''
from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import uni3d.gaussian.sparse as sparse_mod
from uni3d.gaussian.data import v4_splits
from uni3d.gaussian.sparse import (
    DEFAULT_HIST_EDGES,
    DEFAULT_THRESHOLDS,
    bounds_area_m2,
    count_histogram,
    count_per_m2,
    count_stats,
    filter_dataset,
    load_index,
    load_manifest_rows,
    make_contact_sheet,
    match_manifests,
    parse_bounds_xy,
    parse_count,
    parse_thresholds,
    resolve_image_path,
    sparse_audit,
    sweep_thresholds,
)

_MISSING = object()
SPARSE_SIDS = [
    'rubble_tile_b', 'rubble_tile_i', 'rubble_tile_h', 'rubble_tile_j',
    'alt_tile_x', 'rubble_tile_g', 'rubble_tile_m', 'rubble_tile_a',
]
SPARSE_COUNTS = [49999, 49999, 45000, 30000, 20000, 12000, 10000, 100]


def _row(gs_key, count, tile, bounds=_MISSING, dataset=None):
    row = {
        'gs_key': gs_key,
        'tile': tile,
        'model': gs_key.split('/')[0] + '_model',
        'ply': f'tiles/64m/{tile}.ply',
    }
    if count is not _MISSING:
        row['count'] = count
    if bounds is not _MISSING:
        row['bounds_xy_m'] = bounds
    if dataset is not None:
        row['dataset'] = dataset
    return row


def _manifest_row(gs_key, tile, images, dataset='rubble'):
    return {
        'gs_key': gs_key,
        'tile': tile,
        'dataset': dataset,
        'views': [{'image': image} for image in images],
    }


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')


def _sweep_expectation():
    return [
        (0, 11, 0, 1, {'train': 4, 'val': 3, 'test': 2, 'unlisted': 2}),
        (50000, 3, 8, 1, {'train': 2, 'val': 0, 'test': 1, 'unlisted': 0}),
        (50001, 2, 9, 1, {'train': 1, 'val': 0, 'test': 1, 'unlisted': 0}),
        (90000, 1, 10, 1, {'train': 0, 'val': 0, 'test': 1, 'unlisted': 0}),
        (90001, 0, 11, 1, {'train': 0, 'val': 0, 'test': 0, 'unlisted': 0}),
    ]


class SparseAuditTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / 'v4'
        self._write_fixture()

    def tearDown(self):
        self._tmp.cleanup()

    def _write_fixture(self):
        rows = [
            _row('rubble/tile_a', 100, 'tile_a', [[0, 0], [10, 10]]),
            _row('rubble/tile_b', 49999, 'tile_b', [[0, 0], [20, 10]], dataset='rubble'),
            _row('rubble/tile_c', 50000, 'tile_c', [0, 0, 10, 20]),
            _row('rubble/tile_d', 50001, 'tile_d', 'oops'),
            _row('rubble/tile_e', 90000, 'tile_e', [[0, 0], [10, 30]]),
            _row('rubble/tile_f', _MISSING, 'tile_f', [[0, 0], [10, 10]]),
            _row('rubble/tile_g', 12000, 'tile_g', [[0, 0], [5, 5]]),
            _row('rubble/tile_h', 45000, 'tile_h'),
            _row('rubble/tile_i', 49999, 'tile_i', {'min': [0, 0], 'max': [10, 10]}),
            _row('rubble/tile_j', 30000, 'tile_j', [[0, 0], [4, 5]]),
            _row('rubble/tile_m', 10000, 'tile_m', [[0, 0], [10, 10]]),
            _row('alt/tile_x', 20000, 'tile_x', [[0, 0], [50, 20]], dataset='rubble'),
            _row('sciart/tile_s', 10, 'tile_s', [[0, 0], [1, 1]]),
            _row('sciart/tile_s2', 70000, 'tile_s2', [[0, 0], [1, 1]]),
        ]
        _write_jsonl(self.root / 'subsets/3dgs/index.jsonl', rows)

        train = [
            _manifest_row('rubble/tile_a', 'tile_a', ['subsets/mv8/images/tile_a_0.png', 'subsets/mv8/images/tile_a_1.png']),
            _manifest_row('rubble/tile_c', 'tile_c', ['subsets/mv8/images/tile_c_0.png']),
            _manifest_row('rubble/tile_d', 'tile_d', ['subsets/mv8/images/tile_d_0.png']),
            _manifest_row('rubble/tile_h', 'tile_h', ['subsets/mv8/images/tile_h_0.png']),
        ]
        val = [
            _manifest_row('rubble/tile_b', 'tile_b', ['data/nvs_dataset_v3/subsets/mv8/images/tile_b_0.png', 'subsets/mv8/images/tile_b_missing.png']),
            _manifest_row('rubble/tile_i_manifest', 'rubble/tile_i', ['subsets/mv8/images/tile_i_0.png']),
        ]
        test = [
            _manifest_row('rubble/tile_e', 'tile_e', ['subsets/mv8/images/tile_e_0.png']),
            _manifest_row('rubble/tile_j', 'tile_j', ['subsets/mv8/images/tile_j_0.png']),
        ]
        mv16_val = [
            _manifest_row('rubble/tile_m', 'tile_m', ['subsets/mv16/images/tile_m_0.png']),
        ]
        _write_jsonl(self.root / 'subsets/mv8/train.jsonl', train)
        _write_jsonl(self.root / 'subsets/mv8/val.jsonl', val)
        _write_jsonl(self.root / 'subsets/mv8/test.jsonl', test)
        _write_jsonl(self.root / 'subsets/mv16/val.jsonl', mv16_val)

        image_rels = [
            'subsets/mv8/images/tile_a_0.png',
            'subsets/mv8/images/tile_a_1.png',
            'subsets/mv8/images/tile_b_0.png',
            'subsets/mv8/images/tile_c_0.png',
            'subsets/mv8/images/tile_d_0.png',
            'subsets/mv8/images/tile_e_0.png',
            'subsets/mv8/images/tile_h_0.png',
            'subsets/mv8/images/tile_i_0.png',
            'subsets/mv8/images/tile_j_0.png',
            'subsets/mv16/images/tile_m_0.png',
        ]
        for index, rel in enumerate(image_rels):
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (40 + (index % 3) * 8, 30 + (index % 2) * 10), (40 + 20 * index, 90, 140)).save(path)
        self.bad_image = self.tmp / 'bad.png'
        self.bad_image.write_bytes(b'not a png')

    def _args(self, out, **overrides):
        values = dict(
            root=str(self.root),
            dataset='rubble',
            out=str(out),
            thresholds='0,50000,50001,90000,90001',
            sheet=False,
            sheet_limit=24,
            views=1,
            top=3,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def _run(self, args):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            result = sparse_audit(args)
        return result, stream.getvalue()

    def test_filter_dataset_and_index(self):
        rows = load_index(self.root)
        self.assertEqual(len(rows), 14)
        rubble = filter_dataset(rows, 'rubble')
        keys = [row['gs_key'] for row in rubble]
        self.assertEqual(len(rubble), 12)
        self.assertIn('alt/tile_x', keys)  # explicit dataset='rubble' beats prefix 'alt'
        self.assertNotIn('sciart/tile_s', keys)
        self.assertEqual(len(filter_dataset(rows, 'sciart')), 2)
        self.assertEqual(len(filter_dataset(rows, 'all')), 14)
        self.assertEqual(len(filter_dataset(rows, 'rubble, sciart')), 14)
        self.assertEqual(sparse_mod.row_dataset({'gs_key': 'rubble/x'}), 'rubble')
        self.assertEqual(sparse_mod.row_dataset({'gs_key': 'x/y', 'dataset': 'rubble'}), 'rubble')
        with self.assertRaises(SystemExit):
            load_index(self.tmp / 'missing_root')

    def test_count_stats_quantiles_and_histogram(self):
        stats = count_stats([100, 49999, 50000, 50001, 90000, None])
        self.assertEqual(stats['total'], 6)
        self.assertEqual(stats['with_count'], 5)
        self.assertEqual(stats['missing_count'], 1)
        self.assertEqual(stats['min'], 100)
        self.assertEqual(stats['max'], 90000)
        self.assertEqual(stats['mean'], 48020)
        self.assertEqual(stats['median'], 50000)
        quantiles = stats['quantiles']
        self.assertEqual(quantiles['p0'], 100)
        self.assertEqual(quantiles['p25'], 49999)
        self.assertEqual(quantiles['p50'], 50000)
        self.assertEqual(quantiles['p75'], 50001)
        self.assertEqual(quantiles['p100'], 90000)
        self.assertAlmostEqual(quantiles['p90'], 74000.4)
        self.assertAlmostEqual(quantiles['p95'], 82000.2)
        self.assertAlmostEqual(quantiles['p99'], 88400.04)
        self.assertEqual(stats['histogram_edges'], list(DEFAULT_HIST_EDGES))
        self.assertEqual([bucket['count'] for bucket in stats['histogram']], [1, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0])
        self.assertEqual(stats['histogram'][-1], {'lo': 5000000, 'hi': None, 'count': 0})
        self.assertEqual(sum(bucket['count'] for bucket in stats['histogram']), stats['with_count'])
        self.assertEqual(count_histogram([0, 9, 10, 99, 100], [0, 10, 100])[-1]['count'], 1)
        self.assertEqual([bucket['count'] for bucket in count_histogram([0, 9, 10, 99, 100], [0, 10, 100])], [2, 2, 1])

        empty = count_stats([])
        self.assertEqual((empty['total'], empty['with_count'], empty['missing_count']), (0, 0, 0))
        self.assertIsNone(empty['min'])
        self.assertIsNone(empty['median'])
        self.assertEqual(sum(bucket['count'] for bucket in empty['histogram']), 0)

        # rows (dicts) are accepted directly; missing / invalid counts become missing_count
        row_stats = count_stats([{'count': 1}, {}, {'count': '2,000'}, {'count': None}])
        self.assertEqual((row_stats['total'], row_stats['with_count'], row_stats['missing_count']), (4, 2, 2))
        self.assertEqual((row_stats['min'], row_stats['max']), (1, 2000))

    def test_parse_count_and_thresholds(self):
        self.assertIsNone(parse_count(None))
        self.assertIsNone(parse_count(''))
        self.assertIsNone(parse_count('bad'))
        self.assertIsNone(parse_count(-1))
        self.assertIsNone(parse_count(True))
        self.assertIsNone(parse_count(float('nan')))
        self.assertEqual(parse_count(0), 0)
        self.assertEqual(parse_count('12,345'), 12345)
        self.assertEqual(parse_count('50000.0'), 50000)
        self.assertEqual(parse_count(50000.0), 50000)

        self.assertEqual(parse_thresholds('0, 1000,50000'), [0, 1000, 50000])
        self.assertEqual(parse_thresholds([50000, 0, 50000]), [0, 50000])
        self.assertEqual(parse_thresholds(None), list(DEFAULT_THRESHOLDS))
        self.assertEqual(parse_thresholds(''), list(DEFAULT_THRESHOLDS))
        self.assertEqual(parse_thresholds(50000), [50000])
        self.assertEqual(parse_thresholds('0, 50000.0'), [0, 50000])
        with self.assertRaises(ValueError):
            parse_thresholds('0,nope')
        with self.assertRaises(ValueError):
            parse_thresholds('1.5')

    def test_bounds_parsing_and_density(self):
        self.assertEqual(parse_bounds_xy([[0, 0], [10, 20]]), (0.0, 0.0, 10.0, 20.0))
        self.assertAlmostEqual(bounds_area_m2([[0, 0], [10, 20]]), 200.0)
        self.assertAlmostEqual(bounds_area_m2([0, 0, 10, 20]), 200.0)
        self.assertAlmostEqual(bounds_area_m2({'min': [0, 0], 'max': [10, 20]}), 200.0)
        self.assertAlmostEqual(bounds_area_m2({'xmin': 0, 'ymin': 0, 'xmax': 10, 'ymax': 20}), 200.0)
        self.assertAlmostEqual(bounds_area_m2({'x': [0, 10], 'y': [0, 20]}), 200.0)
        self.assertAlmostEqual(bounds_area_m2([[0, 0], [10, 0], [10, 20], [0, 20]]), 200.0)
        self.assertAlmostEqual(bounds_area_m2('[[0, 0], [4, 5]]'), 20.0)
        self.assertAlmostEqual(bounds_area_m2('0,0,10,20'), 200.0)
        self.assertIsNone(parse_bounds_xy('oops'))
        self.assertIsNone(parse_bounds_xy(None))
        self.assertIsNone(parse_bounds_xy([1, 2, 3]))
        self.assertIsNone(bounds_area_m2([[0, 0], [0, 0]]))
        self.assertIsNone(bounds_area_m2({'unexpected': 1}))
        self.assertEqual(count_per_m2(1000, 200), 5.0)
        self.assertIsNone(count_per_m2(None, 200))
        self.assertIsNone(count_per_m2(1000, 0))

    def test_resolve_image_path_rules(self):
        self.assertIsNotNone(resolve_image_path(self.root, 'subsets/mv8/images/tile_a_0.png'))
        stripped = resolve_image_path(self.root, 'data/nvs_dataset_v3/subsets/mv8/images/tile_b_0.png')
        self.assertIsNotNone(stripped)
        self.assertEqual(stripped.name, 'tile_b_0.png')
        self.assertIsNone(resolve_image_path(self.root, 'subsets/mv8/images/missing.png'))
        self.assertIsNone(resolve_image_path(self.root, '../escape.png'))
        self.assertIsNone(resolve_image_path(self.root, 'data/nvs_dataset_v3/../escape.png'))
        self.assertIsNone(resolve_image_path(self.root, ''))
        self.assertIsNone(resolve_image_path(self.root, None))

    def test_manifest_matching_and_v4_splits(self):
        rows = filter_dataset(load_index(self.root), 'rubble')
        split_map = v4_splits(self.root, rows)
        expected = {
            'rubble/tile_a': 'train',
            'rubble/tile_c': 'train',
            'rubble/tile_d': 'train',
            'rubble/tile_h': 'train',
            'rubble/tile_b': 'val',
            'rubble/tile_i': 'val',
            'rubble/tile_m': 'val',
            'rubble/tile_e': 'test',
            'rubble/tile_j': 'test',
        }
        for key, split in expected.items():
            self.assertEqual(split_map.get(key), split, key)
        for key in ('rubble/tile_f', 'rubble/tile_g', 'alt/tile_x'):
            self.assertNotIn(key, split_map)

        manifest_rows = load_manifest_rows(self.root)
        self.assertEqual(len(manifest_rows), 9)
        matched = match_manifests(manifest_rows, rows)
        # tile_i is matched through the (dataset, basename(tile)) fallback, not gs_key
        self.assertEqual([(record['views'], record['split']) for record in matched['rubble/tile_i']], [(8, 'val')])
        # tile_m exists only in the mv16 val manifest
        self.assertEqual([(record['views'], record['split']) for record in matched['rubble/tile_m']], [(16, 'val')])
        self.assertIn('rubble/tile_b', matched)
        self.assertNotIn('rubble/tile_g', matched)
        self.assertNotIn('alt/tile_x', matched)

    def test_sweep_thresholds(self):
        rows = filter_dataset(load_index(self.root), 'rubble')
        split_map = v4_splits(self.root, rows)
        sweep = sweep_thresholds(rows, '0,50000,50001,90000,90001', split_map)
        self.assertEqual(len(sweep), 5)
        for entry, (threshold, kept, sparse, missing, splits) in zip(sweep, _sweep_expectation()):
            self.assertEqual(entry['threshold'], threshold)
            self.assertEqual(entry['kept'], kept)
            self.assertEqual(entry['sparse'], sparse)
            self.assertEqual(entry['missing_count'], missing)
            self.assertEqual(entry['kept_splits'], splits)
            self.assertEqual(entry['total'], 12)
            self.assertEqual(entry['kept'] + entry['sparse'] + entry['missing_count'], entry['total'])
        unassigned = sweep_thresholds(rows, [0], None)[0]
        self.assertEqual(unassigned['kept_splits'], {'train': 0, 'val': 0, 'test': 0, 'unlisted': 11})

    def test_sparse_audit_json_contract_and_files(self):
        out = self.tmp / 'out_plain'
        result, stdout = self._run(self._args(out))
        self.assertEqual(stdout.strip().splitlines()[-1], 'SPARSE-AUDIT OK ' + str(out))

        payload = json.loads((out / 'sparse_audit.json').read_text(encoding='utf-8'))
        self.assertEqual(payload, result)  # JSON round-trip: serializable with allow_nan=False
        self.assertEqual(result['dataset'], 'rubble')
        self.assertEqual(result['current_threshold'], 50000)
        self.assertEqual(result['default_threshold'], 50000)
        self.assertEqual(result['thresholds'], [0, 50000, 50001, 90000, 90001])
        for key in (
            'sparse_rows', 'top_sparse', 'preview_targets', 'stats', 'sweep',
            'sparse_by_split', 'manifest_val_test_sparse', 'unknown_count_rows',
            'bounds_summary', 'sheet', 'outputs',
        ):
            self.assertIn(key, result)

        stats = result['stats']
        self.assertEqual((stats['total'], stats['with_count'], stats['missing_count']), (12, 11, 1))
        self.assertEqual((stats['min'], stats['max'], stats['mean'], stats['median']), (100, 90000, 37009, 45000))
        quantiles = stats['quantiles']
        self.assertEqual(quantiles['p0'], 100)
        self.assertEqual(quantiles['p5'], 5050)
        self.assertEqual(quantiles['p10'], 10000)
        self.assertEqual(quantiles['p25'], 16000)
        self.assertEqual(quantiles['p50'], 45000)
        self.assertAlmostEqual(quantiles['p75'], 49999.5)
        self.assertEqual(quantiles['p90'], 50001)
        self.assertAlmostEqual(quantiles['p95'], 70000.5)
        self.assertAlmostEqual(quantiles['p99'], 86000.1)
        self.assertEqual(quantiles['p100'], 90000)
        self.assertEqual([bucket['count'] for bucket in stats['histogram']], [1, 0, 0, 2, 1, 4, 3, 0, 0, 0, 0, 0])
        self.assertEqual(stats['histogram_edges'], list(DEFAULT_HIST_EDGES))
        self.assertEqual(sum(bucket['count'] for bucket in stats['histogram']), stats['with_count'])

        for entry, (threshold, kept, sparse, missing, splits) in zip(result['sweep'], _sweep_expectation()):
            self.assertEqual((entry['threshold'], entry['kept'], entry['sparse'], entry['missing_count']), (threshold, kept, sparse, missing))
            self.assertEqual(entry['kept_splits'], splits)
            self.assertEqual(entry['kept'] + entry['sparse'] + entry['missing_count'], entry['total'])

        sparse = result['sparse_rows']
        self.assertEqual([row['sid'] for row in sparse], SPARSE_SIDS)
        self.assertEqual([row['count'] for row in sparse], SPARSE_COUNTS)
        self.assertEqual(result['sparse_by_split'], {'train': 2, 'val': 3, 'test': 1, 'unlisted': 2})
        required = {'sid', 'gs_key', 'count', 'split', 'manifest_split', 'tile', 'model', 'count_per_m2'}
        for row in sparse:
            self.assertTrue(required <= set(row), row['sid'])
            self.assertEqual(row['split'], row['manifest_split'])
            self.assertEqual(row['prepare_split'], row['split'] if row['split'] in ('train', 'val', 'test') else 'train')
        by_sid = {row['sid']: row for row in sparse}
        tile_b = by_sid['rubble_tile_b']
        self.assertEqual((tile_b['gs_key'], tile_b['tile'], tile_b['model']), ('rubble/tile_b', 'tile_b', 'rubble_model'))
        self.assertEqual(tile_b['count'], 49999)
        self.assertEqual(tile_b['split'], 'val')
        self.assertEqual(tile_b['manifest_hits'], ['mv8:val'])
        self.assertTrue(tile_b['manifest_val_test'])
        self.assertEqual(tile_b['area_m2'], 200)
        self.assertEqual(tile_b['count_per_m2'], 249.995)
        tile_i = by_sid['rubble_tile_i']
        self.assertEqual(tile_i['manifest_hits'], ['mv8:val'])
        self.assertEqual(tile_i['area_m2'], 100)
        self.assertEqual(tile_i['count_per_m2'], 499.99)
        tile_h = by_sid['rubble_tile_h']
        self.assertEqual((tile_h['split'], tile_h['prepare_split']), ('train', 'train'))
        self.assertIsNone(tile_h['area_m2'])
        self.assertIsNone(tile_h['count_per_m2'])
        tile_j = by_sid['rubble_tile_j']
        self.assertEqual((tile_j['split'], tile_j['prepare_split'], tile_j['manifest_hits']), ('test', 'test', ['mv8:test']))
        self.assertEqual(tile_j['count_per_m2'], 1500)
        alt_x = by_sid['alt_tile_x']
        self.assertEqual((alt_x['split'], alt_x['prepare_split'], alt_x['manifest_hits']), ('unlisted', 'train', []))
        self.assertEqual(alt_x['dataset'], 'rubble')
        self.assertEqual(alt_x['area_m2'], 1000)
        self.assertEqual(alt_x['count_per_m2'], 20)
        tile_m = by_sid['rubble_tile_m']
        self.assertEqual((tile_m['split'], tile_m['prepare_split'], tile_m['manifest_hits']), ('val', 'val', ['mv16:val']))
        self.assertEqual(tile_m['count_per_m2'], 100)
        tile_a = by_sid['rubble_tile_a']
        self.assertEqual((tile_a['split'], tile_a['count_per_m2']), ('train', 1))
        tile_g = by_sid['rubble_tile_g']
        self.assertEqual((tile_g['split'], tile_g['count_per_m2']), ('unlisted', 480))
        for kept_sid in ('rubble_tile_c', 'rubble_tile_d', 'rubble_tile_e', 'rubble_tile_f'):
            self.assertNotIn(kept_sid, by_sid)

        self.assertEqual([row['sid'] for row in result['top_sparse']], SPARSE_SIDS[:3])
        self.assertEqual(result['top_sparse'], sparse[:3])
        self.assertEqual(result['preview_targets'], [
            {'sid': 'rubble_tile_b', 'split': 'val', 'count': 49999},
            {'sid': 'rubble_tile_i', 'split': 'val', 'count': 49999},
            {'sid': 'rubble_tile_h', 'split': 'train', 'count': 45000},
        ])
        self.assertEqual([row['sid'] for row in result['manifest_val_test_sparse']], ['rubble_tile_b', 'rubble_tile_i', 'rubble_tile_j', 'rubble_tile_m'])
        self.assertEqual([row['sid'] for row in result['unknown_count_rows']], ['rubble_tile_f'])
        self.assertEqual(result['bounds_summary'], {
            'rows_total': 12,
            'rows_with_bounds': 11,
            'rows_without_bounds': 1,
            'area_available': 10,
            'area_unparsed': 1,
            'area_total_m2': 2145,
            'sparse_area_available': 7,
        })
        self.assertEqual(result['duplicates']['unique_gs_keys'], 12)
        self.assertEqual(result['duplicates']['duplicate_gs_key_rows'], 0)

        self.assertFalse(result['sheet']['requested'])
        self.assertFalse(result['sheet']['generated'])
        self.assertIsNone(result['outputs']['sheet'])
        self.assertFalse((out / 'sparse_gt_sheet.jpg').exists())

        for name in ('sparse_audit.json', 'sparse_audit.md', 'sparse_tiles.csv', 'sparse_tiles.txt'):
            path = out / name
            self.assertTrue(path.is_file(), name)
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b'\xef\xbb\xbf'), name)
            self.assertNotIn(b'\r\n', raw, name)

        self.assertEqual((out / 'sparse_tiles.txt').read_text(encoding='utf-8').splitlines(), SPARSE_SIDS)
        self.assertTrue((out / 'sparse_tiles.txt').read_text(encoding='utf-8').endswith('\n'))
        with open(out / 'sparse_tiles.csv', encoding='utf-8', newline='') as fh:
            csv_rows = list(csv.DictReader(fh))
        self.assertEqual([row['sid'] for row in csv_rows], SPARSE_SIDS)
        self.assertEqual(csv_rows[0]['gs_key'], 'rubble/tile_b')
        self.assertEqual(csv_rows[0]['count'], '49999')
        self.assertEqual(csv_rows[0]['split'], 'val')
        self.assertEqual(csv_rows[0]['manifest_hits'], 'mv8:val')
        self.assertEqual(csv_rows[0]['area_m2'], '200')
        self.assertEqual(csv_rows[0]['count_per_m2'], '249.995')
        self.assertEqual(csv_rows[2]['area_m2'], '')
        self.assertEqual(csv_rows[2]['count_per_m2'], '')
        self.assertEqual(len(csv_rows), 8)

        markdown = (out / 'sparse_audit.md').read_text(encoding='utf-8')
        for needle in (
            '# sparse-audit: rubble',
            '## Count distribution',
            '## Threshold sweep',
            '## Current sparse tiles (count < 50000)',
            '### Top sparse (top 3)',
            '### Manifest val/test sparse tiles (4)',
            '## Preview targets (top 3)',
            '## GT contact sheet',
            'rubble_tile_b',
            'rubble_tile_m',
            'not requested',
        ):
            self.assertIn(needle, markdown)

    def test_sparse_audit_sheet_views_missing_and_manifest(self):
        out = self.tmp / 'out_sheet'
        result, stdout = self._run(self._args(out, sheet=True, sheet_limit=8, views=2, top=3, thresholds=[0, 50000]))
        self.assertEqual(stdout.strip().splitlines()[-1], 'SPARSE-AUDIT OK ' + str(out))
        self.assertEqual(result['thresholds'], [0, 50000])
        sheet = result['sheet']
        self.assertTrue(sheet['requested'])
        self.assertTrue(sheet['generated'])
        sheet_path = out / 'sparse_gt_sheet.jpg'
        self.assertTrue(sheet_path.is_file())
        self.assertEqual(sheet['path'], str(sheet_path))
        with Image.open(sheet_path) as image:
            self.assertEqual(image.format, 'JPEG')
            self.assertEqual(image.size, (sheet['width'], sheet['height']))
        self.assertEqual(sheet['tiles_requested'], 8)
        self.assertEqual(sheet['tiles_shown'], 8)
        self.assertEqual(sheet['images_shown'], 7)
        self.assertEqual(sheet['images_unreadable'], 0)
        self.assertEqual(sheet['missing_images'], 1)
        self.assertEqual(sheet['missing_image_refs'], ['subsets/mv8/images/tile_b_missing.png'])
        self.assertEqual(sheet['missing_slots'], 9)
        self.assertEqual(sheet['tiles_without_images'], 2)
        self.assertEqual(sheet['tiles_without_manifest'], 2)
        self.assertEqual([tile['sid'] for tile in sheet['tiles']], SPARSE_SIDS)
        tiles = {tile['sid']: tile for tile in sheet['tiles']}

        tile_b = tiles['rubble_tile_b']
        self.assertEqual(tile_b['images'], [{'rel': 'data/nvs_dataset_v3/subsets/mv8/images/tile_b_0.png', 'path': 'subsets/mv8/images/tile_b_0.png'}])
        self.assertEqual(tile_b['missing_images'], ['subsets/mv8/images/tile_b_missing.png'])
        self.assertEqual(tile_b['missing_slots'], 1)
        self.assertEqual(tile_b['manifest_hits'], ['mv8:val'])
        tile_i = tiles['rubble_tile_i']
        self.assertEqual([image['path'] for image in tile_i['images']], ['subsets/mv8/images/tile_i_0.png'])
        self.assertEqual(tile_i['manifest_hits'], ['mv8:val'])
        tile_m = tiles['rubble_tile_m']
        self.assertEqual([image['path'] for image in tile_m['images']], ['subsets/mv16/images/tile_m_0.png'])
        self.assertEqual(tile_m['manifest_hits'], ['mv16:val'])
        tile_a = tiles['rubble_tile_a']
        self.assertEqual([image['path'] for image in tile_a['images']], ['subsets/mv8/images/tile_a_0.png', 'subsets/mv8/images/tile_a_1.png'])
        self.assertEqual(tile_a['missing_slots'], 0)
        for sid in ('alt_tile_x', 'rubble_tile_g'):
            self.assertEqual(tiles[sid]['images'], [])
            self.assertEqual(tiles[sid]['missing_slots'], 2)
            self.assertEqual(tiles[sid]['manifest_hits'], [])
        self.assertEqual(result['outputs']['sheet'], 'sparse_gt_sheet.jpg')
        markdown = (out / 'sparse_audit.md').read_text(encoding='utf-8')
        self.assertIn('- generated: yes', markdown)
        self.assertIn('missing image refs: 1', markdown)
        self.assertIn('sparse_gt_sheet.jpg', markdown)
        self.assertEqual(len(result['sparse_rows']), 8)  # top only trims top_sparse / preview_targets
        self.assertEqual(len(result['top_sparse']), 3)

    def test_sheet_limit_and_single_view(self):
        out = self.tmp / 'out_sheet_limited'
        result, _stdout = self._run(self._args(out, sheet=True, sheet_limit=3, views=1, top=2))
        sheet = result['sheet']
        self.assertTrue(sheet['generated'])
        self.assertEqual(sheet['tiles_requested'], 3)
        self.assertEqual(sheet['tiles_shown'], 3)
        self.assertEqual([tile['sid'] for tile in sheet['tiles']], SPARSE_SIDS[:3])
        self.assertEqual(sheet['images_shown'], 3)
        self.assertEqual(sheet['missing_images'], 0)
        self.assertEqual(sheet['missing_slots'], 0)
        self.assertEqual(sheet['tiles_without_images'], 0)
        self.assertEqual(sheet['tiles_without_manifest'], 0)
        self.assertEqual([row['sid'] for row in result['top_sparse']], SPARSE_SIDS[:2])
        self.assertEqual(result['preview_targets'], [
            {'sid': 'rubble_tile_b', 'split': 'val', 'count': 49999},
            {'sid': 'rubble_tile_i', 'split': 'val', 'count': 49999},
        ])
        self.assertTrue((out / 'sparse_gt_sheet.jpg').is_file())

    def test_make_contact_sheet_direct_ascii_and_placeholders(self):
        cells = [
            {'title': 'rubble_tile_a | count=1 | split=train', 'images': [str(self.root / 'subsets/mv8/images/tile_a_0.png'), str(self.root / 'subsets/mv8/images/tile_a_1.png')]},
            {'title': '缺失 tile | count=0 | split=unlisted', 'images': [str(self.bad_image)]},
        ]
        out_path = self.tmp / 'direct.jpg'
        rendered = make_contact_sheet(cells, out_path, views=2, columns=2, thumb_size=64, gap=4, pad=4, title_height=18)
        self.assertTrue(out_path.is_file())
        self.assertEqual(rendered['tiles'], 2)
        self.assertEqual(rendered['columns'], 2)
        self.assertEqual(rendered['rows'], 1)
        self.assertEqual(rendered['images_placed'], 2)  # two good images; the corrupt one is a placeholder
        self.assertEqual(rendered['images_read_failed'], 1)
        self.assertEqual(len(rendered['titles']), 2)
        self.assertTrue(all(title.isascii() for title in rendered['titles']))
        self.assertIn('?', rendered['titles'][1])  # non-ASCII replaced, no CJK font needed
        with Image.open(out_path) as image:
            self.assertEqual(image.format, 'JPEG')
            self.assertEqual(image.size, (rendered['width'], rendered['height']))
        with self.assertRaises(ValueError):
            make_contact_sheet([], self.tmp / 'empty.jpg')

    def test_missing_dataset_exits(self):
        args = self._args(self.tmp / 'out_bad', dataset='no_such_dataset')
        with self.assertRaises(SystemExit) as caught:
            sparse_audit(args)
        self.assertIn('no rows for dataset', str(caught.exception))


if __name__ == '__main__':
    unittest.main()

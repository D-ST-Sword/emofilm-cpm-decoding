import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emofilm_cpm import upstream


class UpstreamTests(unittest.TestCase):
    def test_installed_registry(self):
        record = upstream.registry()
        self.assertEqual(len(record['runs']), 399)
        self.assertEqual(sum(r['n_volumes'] for r in record['runs']), 272008)
        self.assertEqual(len(record['physiology']), 16)
        self.assertEqual(record['roi_labels'][412:414], ['VTA_L', 'VTA_R'])
        for run in record['runs']:
            self.assertEqual(len(run['bold']['sha256']), 64)
            self.assertIn('/' + run['session'] + '/', run['bold']['path'])

    def test_inventory_is_bound_to_release(self):
        with patch.object(upstream, 'REGISTRY_SHA256', '0' * 64):
            with self.assertRaises(ValueError):
                upstream.registry()

    def test_source_hash_and_annex_link(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            data = root / 'data'
            data.write_bytes(b'source')
            folder = root / 'bids'
            folder.mkdir()
            (folder / 'linked').symlink_to(data)
            spec = dict(path='linked', bytes=6, sha256=hashlib.sha256(b'source').hexdigest())
            self.assertEqual(upstream.source_path(folder, spec), folder / 'linked')
            data.write_bytes(b'change')
            with self.assertRaises(ValueError):
                upstream.source_path(folder, spec)
            spec['path'] = '../data'
            with self.assertRaises(ValueError):
                upstream.source_path(folder, spec)

    def test_output_is_atomic_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            output = root / 'output'
            with self.assertRaises(ValueError):
                with upstream.output_directory(output) as staging:
                    (staging / 'partial').write_text('partial')
                    raise ValueError('invalid input')
            self.assertFalse(output.exists())
            self.assertEqual(list(root.iterdir()), [])
            with upstream.output_directory(output) as staging:
                (staging / 'done').write_text('done')
            with self.assertRaises(FileExistsError):
                with upstream.output_directory(output):
                    pass
            with self.assertRaises(ValueError):
                with upstream.output_directory(output / 'child', output):
                    pass

    def test_regression_tolerances_and_masks(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'run.npz'
            data = dict(fmri=np.ones((3, 2), dtype=np.float32),
                        hrf=np.ones((3, 2), dtype=np.float32),
                        decoder_valid=np.array([False, True, True]))
            np.savez(path, **data)
            with np.load(path) as reference:
                actual = {key: value.copy() for key, value in data.items()}
                actual['hrf'][0, 0] += 1e-7
                upstream.compare_run(actual, reference, 'test')
                actual['decoder_valid'][0] = True
                with self.assertRaises(ValueError):
                    upstream.compare_run(actual, reference, 'test')
                actual = {key: value.copy() for key, value in data.items()}
                actual['fmri'][0, 0] += 1e-7
                with self.assertRaises(ValueError):
                    upstream.compare_run(actual, reference, 'test')


if __name__ == '__main__':
    unittest.main()

import importlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from emofilm_cpm.residual_inference import project, shifted_partial_curves, pearson_columns, holm


class ResidualPipelineTests(unittest.TestCase):
    def test_projection_and_shift(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(160, 4))
        y = rng.normal(size=(160, 2)) + x[:, :2]
        p = 0.5 * y + rng.normal(size=y.shape)
        q, e = project(x, np.column_stack([y, p]), 1e-10)
        ey, ep = e[:, :2], e[:, 2:]
        self.assertLess(np.max(np.abs(q.T @ e)), 1e-12)
        curves, _ = shifted_partial_curves(q, ey, ep)
        for shift in [0, 1, 37, 159]:
            rotated = np.roll(ep, shift, axis=0)
            residual = rotated - q @ (q.T @ rotated)
            np.testing.assert_allclose(curves[shift], pearson_columns(ey, residual), atol=1e-12)

    def test_holm(self):
        np.testing.assert_allclose(holm([0.03, 0.01, 0.2]), [0.06, 0.03, 0.2])

    def test_import_has_no_analysis_side_effect(self):
        with tempfile.TemporaryDirectory() as temporary:
            before = list(Path(temporary).iterdir())
            importlib.import_module('emofilm_cpm.residual_inference')
            self.assertEqual(before, list(Path(temporary).iterdir()))


if __name__ == '__main__':
    unittest.main()

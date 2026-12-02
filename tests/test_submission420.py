import copy
import hashlib
import importlib
import json
from pathlib import Path
import pkgutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from emofilm_cpm import current420
from emofilm_cpm.current420 import SEEDS, SUBJECTS, kernels, mean_protocol
from emofilm_cpm.current420.dispatch import make_task_model
from emofilm_cpm.current420.engine import replace_activations
from emofilm_cpm.current420.policy import CONTROL_NAMES, validate_task
from emofilm_cpm.current420.run import task_grid
from emofilm_cpm.current420.verify import grid, verify
from emofilm_cpm.current420.summarize import verified_csv

ROOT = Path(__file__).resolve().parents[1]


class Submission420Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_current_saved_snapshot(self):
        result = verify(ROOT)
        self.assertEqual(result['main_folds'], 6300)
        self.assertEqual(result['route_folds'], 7200)
        self.assertEqual(result['mean_ablation_folds'], 1200)
        self.assertEqual(result['matched_score_rows'], 1800)

    def test_modules_import_without_executing_analysis(self):
        for item in pkgutil.walk_packages(current420.__path__, current420.__name__ + '.'):
            importlib.import_module(item.name)

    def test_all_ten_seed_tasks_are_explicit_and_valid(self):
        tasks = task_grid()
        self.assertEqual(len(tasks), 420)
        self.assertEqual(len({t['task_id'] for t in tasks}), 420)
        self.assertEqual({t['seed'] for t in tasks}, set(SEEDS))
        self.assertEqual(sum(t['family'] == 'main' for t in tasks), 210)
        self.assertEqual(sum(t['family'] == 'routes' for t in tasks), 160)
        self.assertEqual(sum(t['family'] == 'target_excluded' for t in tasks), 50)
        for task in tasks:
            self.assertEqual(validate_task(task), task)
        for seed in (True, 99, 4.0):
            with self.assertRaises(ValueError):
                validate_task(dict(tasks[0], seed=seed))
        self.assertEqual(len(mean_protocol.ABLATION_TASK_IDS) * len(SUBJECTS), 1200)

    def test_each_configuration_forward_backward_current_activation(self):
        columns = json.loads((ROOT/'reference/420/cohort/columns.json').read_text())
        config = dict(hidden_dim=16, n_layers=1, n_heads=4, dropout=0.)
        for task in [t for t in task_grid() if t['seed'] == 0]:
            with self.subTest(task=task['task_id']):
                model, loss, key, indices = make_task_model(task, config, columns, CONTROL_NAMES)
                self.assertTrue(replace_activations(model, .01))
                self.assertFalse(any(type(m) is torch.nn.ReLU for m in model.modules()))
                x, y = torch.randn(2, 4, task['n_rois']), torch.randn(2, 4, 50)
                output = model(x)
                self.assertEqual(output[key].shape, (2, 4, len(indices)))
                value = loss(output, y)['total']
                self.assertTrue(torch.isfinite(value))
                value.backward()

    def test_grid_rejects_missing_and_duplicate_rows(self):
        good = pd.DataFrame([(s,p) for s in SEEDS for p in SUBJECTS], columns=['seed','subject'])
        expected = list(good.itertuples(index=False, name=None))
        grid(good, ['seed','subject'], expected, 'test')
        for bad in (good.iloc[:-1], pd.concat([good.iloc[:-1], good.iloc[:1]])):
            with self.assertRaises(ValueError):
                grid(bad, ['seed','subject'], expected, 'test')

    def test_scores_require_actual_sha(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'scores.csv'
            path.write_text('score\n0.5\n')
            self.assertEqual(verified_csv(path, hashlib.sha256(path.read_bytes()).hexdigest()).score[0], .5)
            with self.assertRaises(ValueError):
                verified_csv(path, '0'*64)

    def test_current_readout_dimensions_and_exclusion(self):
        from emofilm_cpm.current420 import readout_protocol as p
        self.assertEqual(p.SEEDS, SEEDS)
        self.assertEqual(len(p.FILMS), 14)
        for target in p.TARGETS:
            ix = p.predictor_indices(target)
            self.assertFalse(set(ix) & set(p.GROUPS[target]))
            mapping = p.blank_map(target, p.METHODS)
            mapping['alphas'][:] = p.ALPHAS[0]
            p.validate_map(mapping, target)
            mapping['weights'][0,0,p.GROUPS[target][0],0] = 1
            with self.assertRaises(ValueError):
                p.validate_map(mapping, target)
        rng = np.random.default_rng(17)
        x, y = rng.normal(size=(40,8)), rng.normal(size=(40,2))
        w,b = kernels.annotation_readout_path(x,y,(.1,1.),'block_pca1',[[0,1],[2,3],[4,5],[6,7]])
        self.assertEqual(w.shape,(2,8,2))
        self.assertTrue(np.isfinite(w).all() and np.isfinite(b).all())

    def test_matched_synthetic_aggregation_and_bad_axes(self):
        from emofilm_cpm.current420.matched_statistics import aggregate
        rng = np.random.default_rng(42)
        rows = [dict(seed=s, subject=p, arm=a, definition=d, r=float(rng.uniform(.1,.5)),
                     mse=.1, pooled_unique_r=.2, flattened_window_r=.2)
                for s in SEEDS for p in SUBJECTS for a in ('C','S','CS') for d in ('Feeling4','Feeling7')]
        result = aggregate(rows)
        self.assertEqual(len(result['participant_seed_averages.csv']),180)
        self.assertEqual(len(result['paired_contrasts.csv']),2)
        self.assertTrue(all(r['n_seeds']==10 and r['n_subjects']==30 for r in result['summary.csv']))
        for bad in (rows[:-1], rows[:-1]+[rows[0]], [dict(rows[0],seed=99)]+rows[1:],
                    [dict(rows[0],r=float('nan'))]+rows[1:]):
            with self.assertRaises(ValueError):
                aggregate(bad)

    def test_mean_replacement_and_physiology_correlations(self):
        from emofilm_cpm.current420.scientific.ablation_base import test_mean, mean_block
        from emofilm_cpm.current420.physiology_isc import corr, circular_corr
        x = torch.randn(4,20,30)
        means = test_mean(x)
        replaced = mean_block(x, means, 0, 0, 10)
        torch.testing.assert_close(replaced[:,:,10:], x[:,:,10:])
        torch.testing.assert_close(replaced[:,:,:10], means[:,:,:10].expand(4,20,10))
        a = np.random.default_rng(19).normal(size=120)
        b = .5*a + np.random.default_rng(20).normal(size=120)
        r, n = corr(a,b)
        self.assertEqual(n,120)
        self.assertAlmostEqual(r, circular_corr(a,b)[0],places=12)

    def test_temporal_sampling_restarts_per_run(self):
        from emofilm_cpm.current420.temporal import reconstruct, correlations, RATES
        run, starts, ids = np.array([0,0,1,1]), np.array([0,5,0,5]), np.arange(4)
        t = starts[:,None] + np.arange(20)
        y = np.stack((np.sin(t*.2),np.cos(t*.17)),axis=-1).astype(np.float32)
        p = y + np.arange(4)[:,None,None]*.1
        keys, pu, yu, groups = reconstruct(p,y,ids,run,starts)
        self.assertEqual([len(np.concatenate([g[::k] for g in groups])) for k in RATES], [50,10,6,4,2])
        from scipy.stats import pearsonr
        np.testing.assert_allclose(correlations(pu,yu),[pearsonr(pu[:,j],yu[:,j]).statistic for j in range(2)],atol=1e-12)
        with self.assertRaises(ValueError):
            reconstruct(p,y,np.array([0,0,2,3]),run,starts)


if __name__ == '__main__':
    unittest.main()

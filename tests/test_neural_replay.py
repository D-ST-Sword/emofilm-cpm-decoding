import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy import stats

from emofilm_cpm import reference
from emofilm_cpm import replay_main as main
from emofilm_cpm import replay_routes as routes
from emofilm_cpm import replay_matched as matched
from emofilm_cpm import replay_ablation as ablation
from emofilm_cpm import _matched_definitions as matched_defs
from emofilm_cpm._route_definitions import ComponentRouteModel
from release_fixtures import publish_fixture

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = Path(Path.cwd().anchor)


def synthetic_main():
    rows = []
    rng = np.random.default_rng(871)
    for roi, condition in reference.MAIN_CONDITIONS:
        for seed in main.SEEDS:
            for subject in reference.SUBJECTS:
                score = dict(mean_r=float(rng.uniform(.1, .6)), unique_timepoint_mean_r=float(rng.uniform(.1, .6)),
                             n_windows=20, n_unique_timepoints=40)
                rows.append(dict(task=dict(n_rois=roi, condition=condition, seed=seed), subject=subject,
                                 revision='original_relu' if len(rows) < 2163 else 'leaky_relu_v2_20261015',
                                 score=score, saved_score=score.copy(), numeric_tolerance_pass=True))
    return rows


def route_metadata(policy_sha):
    policy = routes.POLICIES[policy_sha]
    task = dict(task_id='roi400_appraisal_noskip_seed4', n_rois=400, target_component='appraisal', use_skip=False, seed=4)
    context = dict(subjects=list(reference.SUBJECTS), folds={'sub-S01': {'test_subject': 'sub-S01'}},
                   release={'data/windows/' + n: {'sha256': 'a'*64}
                            for n in ('fmri421.npy', 'targets.npy', 'run_index.npy', 'start_tr.npy')})
    context['training_release'] = copy.deepcopy(context['release'])
    aux = [c for c in routes.INDICES if c != 'appraisal']
    meta = dict(task=task, test_subject='sub-S01', policy=copy.deepcopy(policy), policy_sha256=policy_sha,
        code_sha256=routes.CODE_HASHES.copy(), engine_sha256=routes.ENGINE_HASH, config_sha256=main.PROTOCOL_SHA,
        fold_hashes=context['folds']['sub-S01'], input_cache_sha256={n: 'a'*64 for n in ('fmri421.npy', 'targets.npy', 'run_index.npy', 'start_tr.npy')},
        target_indices=routes.INDICES['appraisal'], auxiliary_indices=[i for c in aux for i in routes.INDICES[c]],
        replaced_modules=['heads.'+c+'.net.1' for c in aux]+['feeling_head.1'], quality=dict(valid=True, finite=True))
    return meta, context


class NeuralReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_extracted_definition_fingerprints(self):
        provenance = json.loads((ROOT / 'provenance/neural_pipeline.json').read_text())
        for record in provenance['source_extractions']:
            nodes = {n.name: n for n in ast.parse((ROOT / record['path']).read_text()).body
                     if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            for name, sha in record['definitions_ast_sha256'].items():
                with self.subTest(path=record['path'], definition=name):
                    self.assertEqual(hashlib.sha256(ast.dump(nodes[name]).encode()).hexdigest(), sha)

    def test_imports_have_no_archive_paths_or_training_calls(self):
        for name in ('replay_main.py', 'replay_routes.py', 'replay_matched.py', 'replay_ablation.py',
                     '_route_definitions.py', '_matched_definitions.py'):
            text = (ROOT / 'src/emofilm_cpm' / name).read_text()
            self.assertNotIn(str(ANCHOR / 'Volumes') + '/', text)
            self.assertNotIn(str(ANCHOR / 'root' / 'autodl'), text)
            self.assertNotIn('spec_from_file_location', text)
            self.assertNotIn('.backward(', text)
            self.assertNotIn('optim.', text)

    def test_artifact_hash_failure_precedes_model_load(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'checkpoints/task/sub-S01'
            folder.mkdir(parents=True)
            (folder / 'complete.json').write_text('{}')
            (folder / 'best_model.pt').write_bytes(b'valid-size')
            registry = publish_fixture(root, 'main')
            with patch('emofilm_cpm.artifacts.published_groups', return_value=registry):
                pack = main.ArtifactPack(root, stage='main')
            (folder / 'best_model.pt').write_bytes(b'wrong-size')
            with patch('emofilm_cpm.models.load_checkpoint') as loader:
                with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                    main.checked_model(pack, 'checkpoints/task/sub-S01', {'bundle': root})
                loader.assert_not_called()

    def test_paths_and_outputs_reject_escape_and_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'inputs'
            source.mkdir()
            for name in ('../outside', str(ANCHOR / 'absolute'), 'a/../../outside', '.', 'a\\b'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    main.local_path(source, name)
            (source / 'escape').symlink_to(root)
            with self.assertRaises(ValueError):
                main.local_path(source, 'escape/a')
            with self.assertRaises(ValueError):
                main.fresh_output(source / 'output', source)
            output = main.fresh_output(root / 'new', source)
            self.assertFalse(output.exists())

    def test_canonical_noncontiguous_grid_and_duplicate_rejection(self):
        rows = synthetic_main()
        keys = [main.main_key(r['task'], r['subject']) for r in rows]
        self.assertIn('sub-S32', reference.SUBJECTS)
        self.assertNotIn('sub-S12', reference.SUBJECTS)
        main.validate_main_grid(keys, reference.SUBJECTS, reference.MAIN_CONDITIONS)
        for bad in (keys[:-1], keys[:-1]+[keys[0]], keys[:-1]+[(*keys[-1][:-1], 'sub-S12')]):
            with self.assertRaises(ValueError):
                main.validate_main_grid(bad, reference.SUBJECTS, reference.MAIN_CONDITIONS)

    def test_main_fresh_tables_ten_seed_participant_means_and_44_contrasts(self):
        rows = synthetic_main()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            hashes = main.write_main_summaries(rows, out)
            self.assertEqual(len(hashes), 5)
            subjects = pd.read_csv(out / 'subject_metrics.csv')
            wanted = [r['score']['mean_r'] for r in rows if r['task']['n_rois'] == 400
                      and r['task']['condition'] == 'full_cpm' and r['subject'] == 'sub-S32']
            got = subjects.query("n_rois == 400 and condition == 'full_cpm' and subject == 'sub-S32'").mean_r.item()
            self.assertAlmostEqual(got, np.mean(wanted), places=14)
            defs = pd.read_csv(out / 'paired_comparisons.csv').to_dict('records')
            self.assertEqual(len(defs), 44)
            self.assertEqual([(r['comparison'], r['metric']) for r in defs],
                             [(label, metric) for label, _, _ in reference._main_comparisons() for metric in reference.METRICS])
            self.assertEqual([r['b'] for r in defs if r['comparison'] == 'control7_vs_feeling7'],
                             ['400:feeling_only']*2)
            frozen = pd.read_csv(out / 'fold_metrics.csv').to_dict('records')
            subjects, contrasts = main.aggregate({main.main_key(r['task'], r['subject']): r for r in rows},
                                                  frozen, defs, reference.SUBJECTS, np, stats)
            self.assertEqual(len(subjects), 1260)
            self.assertTrue(all(abs(r['delta_change']) < 1e-14 and not r['sign_changed'] for r in contrasts))

    def test_matched_bootstrap_and_holm_equal_frozen_analysis(self):
        source = ROOT / 'reference/legacy399/matched_temporal'
        folds = pd.read_csv(source / 'seed_subject_scores.csv')
        frame = pd.concat([folds.assign(mode=m) for m in ('saved_arrays', 'head_replay', 'full_chain')])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            hashes = matched.write_matched_summaries(frame, output)
            self.assertEqual(len(hashes), 15)
            for mode in ('saved_arrays', 'head_replay', 'full_chain'):
                for name in ('summary', 'seed_means', 'paired_contrasts', 'participant_seed_averages'):
                    keys = {'summary': ['definition', 'arm'], 'seed_means': ['seed', 'definition'],
                            'paired_contrasts': ['definition', 'contrast'],
                            'participant_seed_averages': ['subject', 'arm', 'definition']}[name]
                    actual = pd.read_csv(output / mode / (name + '.csv')).sort_values(keys).reset_index(drop=True)
                    expected = pd.read_csv(source / (name + '.csv')).sort_values(keys).reset_index(drop=True)
                    pd.testing.assert_frame_equal(actual, expected, atol=1e-12, rtol=1e-9)
        for invalid in (frame.iloc[:-1], frame[frame['mode'] != 'saved_arrays'],
                        pd.concat([frame, frame.iloc[:1]])):
            with tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
                matched.write_matched_summaries(invalid, Path(temp))

    def test_both_route_policies_exact_and_mutations_rejected(self):
        for sha in routes.POLICIES:
            original, context = route_metadata(sha)
            folder = ANCHOR / 'synthetic' / 'roi400_appraisal_noskip_seed4' / 'sub-S01'
            routes.validate_metadata(original, folder, context)
            for key, value in [('loss', 'wrong'), ('negative_slope', .02), ('revision', 'unknown'),
                               ('slots_per_gpu', 99), ('comparison_unit', 'seeds only')]:
                wrong = copy.deepcopy(original)
                wrong['policy'][key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    routes.validate_metadata(wrong, folder, context)
            wrong = copy.deepcopy(original)
            wrong['task']['seed'] = 123
            with self.assertRaisesRegex(ValueError, 'Out-of-scope'):
                routes.validate_metadata(wrong, folder, context)

    def test_route_grid_reference_only_and_duplicates(self):
        context = dict(subjects=list(reference.SUBJECTS))
        records = {}
        for roi in (400, 421):
            for target in routes.TARGETS:
                for skip in (False, True):
                    for seed in routes.REFERENCE_SEEDS:
                        task = dict(n_rois=roi, target_component=target, use_skip=skip, seed=seed)
                        task['task_id'] = f"roi{roi}_{target}_{'skip' if skip else 'noskip'}_seed{seed}"
                        for subject in reference.SUBJECTS:
                            records[f"checkpoints/{task['task_id']}/{subject}"] = dict(task=task, test_subject=subject)
        class Pack:
            root = ANCHOR / 'synthetic'
            data = {'rows': [{'folder': p} for p in records]}
            def json(self, name, expected=None):
                return records[str(Path(name).parent)]
        pack = Pack()
        with patch.object(routes, 'validate_metadata'):
            rows, expected = routes.route_rows(pack, context)
            self.assertEqual(len(rows), len(expected))
            self.assertEqual(len(rows), 1920)
            pack.data = {'rows': pack.data['rows'][:-1]}
            with self.assertRaises(ValueError):
                routes.route_rows(pack, context)
            pack.data['rows'].append(pack.data['rows'][0])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                routes.route_rows(pack, context)

    def test_route_training_hashes_are_not_replaced_by_current_input_hashes(self):
        original, context = route_metadata(next(iter(routes.POLICIES)))
        context['release']['data/windows/fmri421.npy']['sha256'] = 'b' * 64
        folder = ANCHOR / 'synthetic' / original['task']['task_id'] / original['test_subject']
        routes.validate_metadata(original, folder, context)
        changed = copy.deepcopy(original)
        changed['input_cache_sha256']['fmri421.npy'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'Noncanonical window cache'):
            routes.validate_metadata(changed, folder, context)

    def test_route_coverage_preserves_every_condition_and_policy_revision(self):
        policies = list(routes.POLICIES)
        rows = []
        for roi in (400, 421):
            for target in routes.TARGETS:
                for skip in (False, True):
                    for seed in (4, 456):
                        for subject in ('sub-S01', 'sub-S02'):
                            task = dict(n_rois=roi, target_component=target, use_skip=skip, seed=seed)
                            policy = policies[1] if seed == 456 else policies[0]
                            rows.append(dict(folder=f'{roi}/{target}/{skip}/{seed}/{subject}',
                                             metadata=dict(task=task, policy_sha256=policy)))
        def identity(row):
            meta = row['metadata']
            task = meta['task']
            return task['n_rois'], task['target_component'], task['use_skip'], meta['policy_sha256']
        selected = routes.select_route_rows(rows, coverage=True)
        self.assertEqual(len(selected), 32)
        self.assertEqual({identity(row) for row in selected}, {identity(row) for row in rows})
        self.assertEqual(selected, routes.select_route_rows(rows[::-1], coverage=True))
        self.assertEqual(selected, routes.select_route_rows(rows, coverage=True, max_folds=32))
        self.assertEqual(rows[:3], routes.select_route_rows(rows, max_folds=3))
        self.assertEqual(rows, routes.select_route_rows(rows))
        with self.assertRaisesRegex(ValueError, 'truncate route variant coverage'):
            routes.select_route_rows(rows, coverage=True, max_folds=31)

    def test_matched_uses_current_subcortical_values_with_strict_coordinates(self):
        ids = np.array([2, 0])
        arrays = dict(fmri421=np.zeros((3, 20, 421), dtype=np.float32),
                      targets=np.zeros((3, 20, 50), dtype=np.float32))
        cached = dict(window_ids=ids.copy(), y=arrays['targets'][ids, :, 25:32].copy(),
                      S=arrays['fmri421'][ids, :, 400:421].copy())
        np.testing.assert_array_equal(matched.current_subcortical(cached, arrays, ids), cached['S'])
        arrays['fmri421'][2, 3, 400] = 5e-6
        with self.assertRaisesRegex(ValueError, 'Cached features/labels/IDs mismatch'):
            matched.current_subcortical(cached, arrays, ids)
        with self.assertRaisesRegex(ValueError, 'Cached features/labels/IDs mismatch'):
            matched.current_subcortical(cached, arrays, ids, regenerated=False)
        current = matched.current_subcortical(cached, arrays, ids, regenerated=True)
        np.testing.assert_array_equal(current, arrays['fmri421'][ids, :, 400:421])
        self.assertNotEqual(current[0, 3, 0], cached['S'][0, 3, 0])
        for key, value in (('window_ids', ids[::-1]), ('y', cached['y'] + 1e-7),
                           ('S', cached['S'].astype(np.float64)), ('S', cached['S'][:1])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                matched.current_subcortical(dict(cached, **{key: value}), arrays, ids, regenerated=True)
        for value in (2e-5, np.nan, np.inf):
            arrays['fmri421'][2, 3, 400] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                matched.current_subcortical(cached, arrays, ids, regenerated=True)
        arrays['fmri421'][2, 3, 400] = 10000.
        cached['S'][0, 3, 0] = 10000.01
        with self.assertRaises(ValueError):
            matched.current_subcortical(cached, arrays, ids, regenerated=True)

    def test_routes_all_variants_frozen_forward(self):
        for roi in (400, 421):
            for target in routes.TARGETS:
                for skip in (False, True):
                    model = ComponentRouteModel(target, n_rois=roi, hidden_size=16, n_layers=1, n_heads=4, dropout=.1, use_skip=skip)
                    names = routes.apply_leaky(model, torch)
                    self.assertEqual(names[-1], 'feeling_head.1')
                    model.eval().requires_grad_(False)
                    with torch.inference_mode():
                        y = model(torch.randn(2, 4, roi))['target']
                    self.assertEqual(y.shape, (2, 4, len(routes.INDICES[target])))
                    self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_fresh_route_comparisons_keep_original_holm_families(self):
        rows = synthetic_main()
        rng = np.random.default_rng(392)
        route_results = []
        for roi in (400, 421):
            for target in routes.TARGETS:
                for skip in (False, True):
                    for seed in routes.REFERENCE_SEEDS:
                        for subject in reference.SUBJECTS:
                            route_results.append(dict(task=dict(n_rois=roi, target_component=target, use_skip=skip, seed=seed),
                                subject=subject, score=dict(mean_r=float(rng.uniform(.1, .6)), unique_timepoint_mean_r=float(rng.uniform(.1, .6)))))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / 'main', root / 'routes'
            source.mkdir()
            output.mkdir()
            hashes = main.write_main_summaries(rows, source)
            main.write_json(source / 'status.json', dict(status='NUMERICAL_REPLAY_PASS', all_6300_replayed=True,
                fresh_summary_sha256=hashes, results=rows))
            routes.write_route_summaries(route_results, source, output)
            folds = pd.read_csv(output / 'fold_metrics_complete4.csv')
            self.assertEqual(set(folds.seed), set(routes.REFERENCE_SEEDS))
            self.assertEqual(len(folds), 2880)
            self.assertEqual(len(pd.read_csv(output / 'route_summary_complete4.csv')), 24)
            self.assertEqual(len(pd.read_csv(output / 'skip_gain_vs_feeling.csv')), 32)
            result = reference.verify_routes(output)
            self.assertEqual(result['excluded_seed'], 123)

    def test_matched_original_scaler_and_batch128_eval(self):
        x = np.random.default_rng(12).normal(size=(129, 3, 30)).astype('float32')
        mean, scale = matched_defs.standardize_fit(x)
        self.assertTrue(np.array_equal(mean, x.astype(float).reshape(-1, 30).mean(0).astype('float32')))
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sizes = []
            def forward(self, value):
                self.sizes.append(len(value))
                self.assert_eval = not self.training and not torch.is_grad_enabled()
                return value[..., :7]
        head = Head()
        result = matched.infer(head, (x-mean)/scale)
        self.assertEqual(head.sizes, [128, 1])
        self.assertTrue(head.assert_eval)
        self.assertEqual(result.shape, (129, 3, 7))

    def test_ablation_global_overlapping_mean_and_clone(self):
        nf = torch.arange(129*20*30, dtype=torch.float32).reshape(129, 20, 30)
        original = nf.clone()
        means = ablation.test_mean(nf)
        self.assertTrue(torch.equal(means, nf.mean(dim=(0, 1), keepdim=True)))
        block = ablation.mean_block(nf, means, 128, 10, 15)
        self.assertTrue(torch.equal(nf, original))
        self.assertTrue(torch.equal(block[..., 10:15], means[..., 10:15].expand(1, 20, 5)))
        self.assertTrue(torch.equal(block[..., :10], nf[128:, ..., :10]))

    def test_saved_ids_and_targets_and_numeric_failure(self):
        rng = np.random.default_rng(91)
        p = rng.normal(size=(3, 4, 2)).astype('float32')
        ids = np.arange(3)
        saved = dict(predictions=p, targets=p.copy(), window_ids=ids.copy())
        routes.validate_saved(saved, ids, p, np)
        saved['window_ids'] = ids[::-1]
        with self.assertRaises(ValueError):
            routes.validate_saved(saved, ids, p, np)
        self.assertFalse(ablation.prediction_difference(p+10, p)['passed'])


if __name__ == '__main__':
    unittest.main()

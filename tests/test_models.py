import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from emofilm_cpm import models
from emofilm_cpm import training
from emofilm_cpm._training_definitions import fit as original_fit
from emofilm_cpm.training import fit

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = json.loads((ROOT / 'reference/legacy399/columns.json').read_text())
CONFIG = dict(hidden_dim=16, n_layers=1, n_heads=4, dropout=0.0,
              epochs=2, lr=.002, weight_decay=.01, patience=2)


def checkpoint_fixture(folder, revision='original_relu'):
    model, _, key, _ = models.make_model('feeling4_skip', 400, CONFIG, COLUMNS, revision=revision)
    model.eval()
    protocol = json.dumps({'training': CONFIG}).encode()
    (folder / 'protocol.json').write_bytes(protocol)
    (folder / 'columns.json').write_text(json.dumps(COLUMNS))
    metadata = dict(task=dict(condition='feeling4_skip', n_rois=400),
                    config_sha256=hashlib.sha256(protocol).hexdigest(),
                    code_sha256=dict(models.MODEL_SOURCE_SHA256), training_revision=revision)
    if revision == 'leaky_relu_v2_20261015':
        metadata['policy'] = dict(revision=revision, activation='LeakyReLU', negative_slope=.01)
        metadata['replaced_modules'] = [n for n, m in model.named_modules()
                                         if isinstance(m, torch.nn.LeakyReLU)]
    (folder / 'complete.json').write_text(json.dumps(metadata))
    torch.save(model.state_dict(), folder / 'best_model.pt')
    return model, key, metadata


def legacy_metadata():
    # Scalar fingerprints and field names from the inspected direct-run records.
    return dict(
        code_sha256={**models.MODEL_SOURCE_SHA256,
                     'train.py': 'c3af9965d5142a4967a8e318288fc927dbb6179bf8442dff283cd040dc1e347a'},
        config_sha256='80326eb2e6abc85ddb1d8912c3a3531d821ce2f880cddfe74c912f9ccd69c263',
        task=dict(task_id='roi400_feeling4_skip_seed0', condition='feeling4_skip',
                  n_rois=400, seed=0, n_folds=30, node_partition=0),
        test_subject='sub-S01', execution_stage='initial4', cuda='12.8', cudnn=91002,
        torch='2.8.0+cu128', gpu='NVIDIA GeForce RTX 5090', dataloader_workers=2,
        peak_gpu_bytes=1, timing={}, metrics={},
    )


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_models_forward_and_backward_both_revisions(self):
        for n_rois in [400, 421]:
            for condition in models.MAIN_CONDITIONS:
                for revision in models.REVISIONS:
                    with self.subTest(n_rois=n_rois, condition=condition, revision=revision):
                        torch.manual_seed(7)
                        model, loss, key, ix = models.make_model(condition, n_rois, CONFIG, COLUMNS, revision=revision)
                        output = model(torch.randn(2, 4, n_rois))
                        self.assertEqual(output[key].shape, (2, 4, len(ix)))
                        value = loss(output, torch.randn(2, 4, 50))['total']
                        self.assertTrue(torch.isfinite(value))
                        value.backward()
                        for param in model.parameters():
                            if param.grad is not None:
                                self.assertTrue(torch.isfinite(param.grad).all())
                        active_type = torch.nn.LeakyReLU if revision.startswith('leaky') else torch.nn.ReLU
                        self.assertTrue(any(isinstance(m, active_type) for m in model.modules()))

    def test_control7_resolves_names_not_obsolete_index_constant(self):
        model, loss, _, _ = models.make_model('control7', 400, CONFIG, COLUMNS, revision='original_relu')
        self.assertEqual(model.feature_indices, [9, 1, 12, 14, 19, 18, 33])
        self.assertEqual(model.feature_indices, loss.feature_indices)
        self.assertEqual(COLUMNS[20], 'Tackle')
        self.assertEqual(COLUMNS[43], 'Regard')

    def test_target_permutations_are_rejected(self):
        for a, b in [(25, 27), (37, 38), (12, 14)]:
            columns = COLUMNS.copy()
            columns[a], columns[b] = columns[b], columns[a]
            with self.subTest(columns=(a, b)), self.assertRaisesRegex(ValueError, 'column order'):
                models.make_model('feeling4_skip', 400, CONFIG, columns, revision='original_relu')

    def test_model_fingerprints_match_extraction_provenance(self):
        manifest = json.loads((ROOT / 'provenance/sources.json').read_text())
        records = {r['path']: r for r in manifest['files']}
        for original, extracted in [('legacy_models.py', '_model_definitions.py'),
                                    ('models.py', '_factory.py')]:
            record = records['src/emofilm_cpm/' + extracted]
            self.assertEqual(Path(record['source']).name, original)
            self.assertEqual(models.MODEL_SOURCE_SHA256[original], record['source_sha256'])
        with self.assertRaises(TypeError):
            models.MODEL_SOURCE_SHA256['models.py'] = 'changed'

    def test_skip_route_is_additive_and_not_present_in_no_skip(self):
        for mode in ['skip', 'noskip']:
            model, _, _, ix = models.make_model('feeling4_' + mode, 400, CONFIG, COLUMNS,
                                               revision='leaky_relu_v2_20261015')
            model.eval()
            x = torch.randn(2, 4, 400)
            output = model(x)
            expected = model.feeling_head(output['non_feeling'])
            if mode == 'skip':
                expected = expected + model.skip_weight * model.skip_proj(model.encoder(x)[0])
            else:
                self.assertFalse(hasattr(model, 'skip_proj'))
            torch.testing.assert_close(output['feeling'], expected)
            self.assertEqual(ix, [25, 26, 29, 30])

    def test_cpu_training_core_smoke(self):
        torch.manual_seed(2)
        model, loss, _, _ = models.make_model('feeling4_noskip', 400, CONFIG, COLUMNS,
                                             revision='leaky_relu_v2_20261015')
        data = TensorDataset(torch.randn(8, 4, 400), torch.randn(8, 4, 50), torch.arange(8))
        dl = DataLoader(data, batch_size=4)
        state, timing = fit(model, loss, dl, dl, CONFIG, torch.device('cpu'))
        self.assertIsNotNone(state)
        self.assertEqual(timing['training_steps'], 4)
        self.assertEqual(len(timing['history']), 2)

    def test_checkpoint_roundtrip_requires_recorded_revision(self):
        for revision in models.REVISIONS:
            with tempfile.TemporaryDirectory() as name:
                folder = Path(name)
                model, key, metadata = checkpoint_fixture(folder, revision)
                loaded = models.load_checkpoint(folder, folder / 'protocol.json', folder / 'columns.json')[0]
                x = torch.randn(2, 4, 400)
                torch.testing.assert_close(model(x)[key], loaded(x)[key], rtol=0, atol=0)
                metadata['training_revision'] = 'unknown'
                (folder / 'complete.json').write_text(json.dumps(metadata))
                with self.assertRaises(ValueError):
                    models.load_checkpoint(folder, folder / 'protocol.json', folder / 'columns.json')

    def test_checkpoint_rejects_missing_and_mismatched_source_hashes(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            _, _, good = checkpoint_fixture(folder)
            variants = [None, [], {}]
            for key in models.MODEL_SOURCE_SHA256:
                missing = dict(models.MODEL_SOURCE_SHA256)
                del missing[key]
                variants.extend([missing, {**models.MODEL_SOURCE_SHA256, key: '0' * 64}])
            variants.append({'_model_definitions.py': models.MODEL_SOURCE_SHA256['legacy_models.py'],
                             '_factory.py': models.MODEL_SOURCE_SHA256['models.py']})
            for sources in variants:
                record = dict(good, code_sha256=sources)
                (folder / 'complete.json').write_text(json.dumps(record))
                with self.subTest(sources=sources), patch.object(models.torch, 'load') as load:
                    with self.assertRaisesRegex(ValueError, 'model-source'):
                        models.load_checkpoint(folder, folder / 'protocol.json', folder / 'columns.json')
                    load.assert_not_called()
            good['code_sha256']['unrelated_scheduler.py'] = 'not-a-model-fingerprint'
            (folder / 'complete.json').write_text(json.dumps(good))
            models.load_checkpoint(folder, folder / 'protocol.json', folder / 'columns.json')

    def test_checkpoint_rejects_missing_or_contradictory_revisions_before_weights(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            _, _, good = checkpoint_fixture(folder, 'leaky_relu_v2_20261015')
            records = []
            for revision in [None, 'original_relu', 'unknown']:
                records.append(dict(good, training_revision=revision))
            missing = copy.deepcopy(good)
            del missing['training_revision']
            records.append(missing)
            stripped = copy.deepcopy(missing)
            del stripped['policy'], stripped['replaced_modules']
            records.append(stripped)
            for field in ['policy', 'replaced_modules', 'policy_sha256']:
                record = legacy_metadata()
                record[field] = None
                records.append(record)
            for record in records:
                (folder / 'complete.json').write_text(json.dumps(record))
                with self.subTest(record=record), patch.object(models.torch, 'load') as load:
                    with self.assertRaises(ValueError):
                        models.load_checkpoint(folder, folder / 'protocol.json', folder / 'columns.json')
                    load.assert_not_called()

    def test_only_verified_legacy_record_variants_are_accepted(self):
        direct = legacy_metadata()
        spawn = dict(direct,
                     runtime_adapter_sha256='8f3b6cd80a93f6ab3e8bc38a5b995c0f3179b6639b1a88ca6556dc8afc7378f5',
                     multiprocessing_start_method='spawn', worker_dataset_storage='reopened_readonly_memmaps')
        cache = dict(spawn,
                     runtime_cache_adapter_sha256='e0f080dca5ca3a472c3496efffe6303735bc077af6821b6e567961f43e795e14',
                     input_cache_sha256={}, input_storage='byte_identical_readonly_tmpfs_cache')
        for good in [direct, spawn, cache]:
            self.assertEqual(models._checkpoint_revision(good), 'original_relu')
            bad = copy.deepcopy(good)
            bad['code_sha256']['train.py'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'unverified legacy'):
                models._checkpoint_revision(bad)
        for field, value in [('config_sha256', '0' * 64), ('execution_stage', 'reserve6'),
                             ('runtime_adapter_sha256', '0' * 64), ('new_unknown_adapter', True)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                models._checkpoint_revision(dict(spawn, **{field: value}))
        bad = dict(cache, runtime_cache_adapter_sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, 'cache adapter'):
            models._checkpoint_revision(bad)
        bad = copy.deepcopy(direct)
        bad['task']['seed'] = 4
        with self.assertRaisesRegex(ValueError, 'Legacy task'):
            models._checkpoint_revision(bad)

    def test_checkpoint_rejects_protocol_columns_policy_and_module_mismatch(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            _, _, good = checkpoint_fixture(folder, 'leaky_relu_v2_20261015')
            records = [dict(good, config_sha256='0' * 64), dict(good, replaced_modules=[])]
            for field, value in [('revision', 'original_relu'), ('activation', 'ReLU'),
                                 ('negative_slope', .02)]:
                records.append(dict(good, policy={**good['policy'], field: value}))
            for record in records:
                (folder / 'complete.json').write_text(json.dumps(record))
                with self.subTest(record=record), patch.object(models.torch, 'load') as load:
                    with self.assertRaises(ValueError):
                        models.load_checkpoint(folder, folder / 'protocol.json', folder / 'columns.json')
                    load.assert_not_called()
            (folder / 'complete.json').write_text(json.dumps(good))
            columns = COLUMNS.copy()
            columns[25], columns[27] = columns[27], columns[25]
            (folder / 'columns.json').write_text(json.dumps(columns))
            with self.assertRaisesRegex(ValueError, 'column order'):
                models.load_checkpoint(folder, folder / 'protocol.json', folder / 'columns.json')


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model, self.loss, _, _ = models.make_model('feeling4_skip', 400, CONFIG, COLUMNS,
                                                       revision='original_relu')
        self.batches = [(torch.randn(2, 4, 400), torch.randn(2, 4, 50), torch.arange(2))]

    def test_invalid_settings_rejected_before_inner_loop(self):
        cases = []
        for key in ['epochs', 'patience']:
            cases.extend((key, value) for value in [None, False, True, 0, -1, 1.5, '2'])
        for key in ['lr', 'weight_decay']:
            cases.extend((key, value) for value in [None, True, -.1, float('nan'), float('inf'), '0.1'])
        cases.append(('lr', 0))
        for key, value in cases:
            with self.subTest(key=key, value=value), patch.object(training, '_fit') as inner:
                with self.assertRaises(ValueError):
                    fit(self.model, self.loss, self.batches, self.batches,
                        {**CONFIG, key: value}, 'cpu')
                inner.assert_not_called()
        for value in [False, True, 0, -1, 1.5]:
            with self.subTest(benchmark_steps=value), self.assertRaises(ValueError):
                fit(self.model, self.loss, self.batches, self.batches, CONFIG, 'cpu', value)

    def test_empty_and_one_shot_loaders_rejected_before_training(self):
        data = TensorDataset(torch.zeros(1, 4, 400), torch.zeros(1, 4, 50), torch.arange(1))
        empty_drop_last = DataLoader(data, batch_size=2, drop_last=True)
        for empty in [[], empty_drop_last, iter(self.batches)]:
            for split in ['train', 'validation']:
                train, val = (empty, self.batches) if split == 'train' else (self.batches, empty)
                with self.subTest(split=split, loader=empty), patch.object(training, '_fit') as inner:
                    with self.assertRaises(ValueError):
                        fit(self.model, self.loss, train, val, CONFIG, 'cpu')
                    inner.assert_not_called()

    def test_actual_empty_iterations_rejected_even_with_positive_length(self):
        class MisleadingLoader:
            def __len__(self):
                return 1

            def __iter__(self):
                return iter(())

        class DrainingLoader:
            def __init__(self, batches):
                self.batches = batches

            def __iter__(self):
                batches, self.batches = self.batches, []
                return iter(batches)

        for empty in [MisleadingLoader(), DrainingLoader(self.batches)]:
            with self.assertRaisesRegex(ValueError, 'Training loader yielded no batches'):
                fit(self.model, self.loss, empty, self.batches, CONFIG, 'cpu')
        with self.assertRaisesRegex(ValueError, 'Validation loader yielded no batches'):
            fit(self.model, self.loss, self.batches, MisleadingLoader(), CONFIG, 'cpu')

    def test_malformed_or_empty_batches_rejected(self):
        x, y, ids = self.batches[0]
        for batch in [(x, y), (x[:0], y[:0], ids[:0]), (x, y[:, :1], ids),
                      (x, y[:, :, :49], ids), (x[:, 0], y, ids)]:
            with self.subTest(shapes=[getattr(v, 'shape', None) for v in batch]):
                with self.assertRaises(ValueError):
                    fit(self.model, self.loss, [batch], self.batches, CONFIG, 'cpu')

    def test_wrapper_preserves_rng_batches_and_exact_training_results(self):
        cfg = {**CONFIG, 'dropout': .3, 'weight_decay': 0.0}
        base, loss, _, _ = models.make_model('feeling4_skip', 400, cfg, COLUMNS, revision='original_relu')
        original, guarded = copy.deepcopy(base), copy.deepcopy(base)
        data = TensorDataset(torch.randn(8, 4, 400), torch.randn(8, 4, 50), torch.arange(8))
        results = []
        for runner, model in [(original_fit, original), (fit, guarded)]:
            train = DataLoader(data, batch_size=4, shuffle=True,
                               generator=torch.Generator().manual_seed(77))
            val = DataLoader(data, batch_size=4)
            torch.manual_seed(100)
            state, result = runner(model, loss, train, val, cfg, torch.device('cpu'))
            results.append((state, result, torch.get_rng_state().clone()))
        for name, value in results[0][0].items():
            torch.testing.assert_close(value, results[1][0][name], rtol=0, atol=0)
        self.assertEqual(results[0][1]['history'], results[1][1]['history'])
        self.assertEqual(results[0][1]['training_steps'], results[1][1]['training_steps'])
        self.assertTrue(torch.equal(results[0][2], results[1][2]))

    def test_benchmark_behavior_preserved(self):
        state, result = fit(self.model, self.loss, self.batches, self.batches,
                            CONFIG, 'cpu', benchmark_steps=1)
        self.assertIsNone(state)
        self.assertEqual(result['training_steps'], 1)


if __name__ == '__main__':
    unittest.main()

"""Fail-closed full420 manifest, byte identity, shape and LOSO validation."""
import csv
import json
from pathlib import Path
import re
import numpy as np
from .atomic import sha256
from .policy import (PROTOCOL_ID, TRAINING, CONTROL_NAMES, validate_subject,
                    INPUT_MANIFEST_SHA256, INPUT_IDENTITY_SHA256)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Release:
    def __init__(self, root, inputs):
        self.root = Path(root).resolve(strict=True)
        self.inputs = Path(inputs).resolve(strict=True)
        require(self.inputs == self.root / 'inputs', 'Inputs must be the isolated ROOT/inputs directory')
        self.stats = {}
        seal = self.inputs / 'manifests/input_sha256.json'
        require(seal.resolve().is_relative_to(self.inputs), 'Input seal escapes ROOT/inputs')
        self.seal_sha256 = sha256(seal)
        require(self.seal_sha256 == INPUT_MANIFEST_SHA256, 'Release SHA seal differs from approved full420 input')
        manifest = json.loads(seal.read_text())
        require(manifest.get('schema_version') == 1 and manifest.get('protocol_id') == PROTOCOL_ID,
                'Not a structured full420 SHA manifest v1')
        self.files = manifest['files']
        require(isinstance(self.files, dict) and self.files, 'Missing input file hashes')
        # Hash every listed input once per task process, before any array is loaded.
        for relative, row in self.files.items():
            path = self.path(relative)
            require(path.suffix.lower() in ('.json', '.csv', '.npy', '.npz', '.tsv', '.txt')
                    or path.name.endswith('.tsv.gz')
                    or (relative.startswith('provenance/') and path.suffix == '.py'),
                    'Non-input/trained artifact in the input seal: ' + relative)
            require(re.fullmatch(r'[0-9a-f]{64}', row['sha256']) is not None, 'Invalid SHA256')
            require(path.stat().st_size == row['size_bytes'] and sha256(path) == row['sha256'],
                    'Input integrity failure: ' + relative)
            self.stats[relative] = self.stat(path)
        self.identity = self.read_json('manifests/input_identity.json')
        for key, expected in dict(protocol_id=PROTOCOL_ID, n_runs=420, n_subjects=30,
                                  n_windows=42539, trained_artifacts=False).items():
            require(self.identity.get(key) == expected, 'Invalid full420 identity: ' + key)
        self.identity_sha256 = self.files['manifests/input_identity.json']['sha256']
        require(self.identity_sha256 == INPUT_IDENTITY_SHA256, 'Wrong full420 identity pin')
        self.config = self.read_json('config/protocol.json')
        require(self.config.get('protocol_id') == PROTOCOL_ID, 'Wrong protocol_id')
        require(self.config.get('training') == TRAINING, 'Training hyperparameters differ from approved deployment')
        require(self.config.get('control7_declared_names') == CONTROL_NAMES, 'Control7 named ordering changed')
        require(self.config.get('split') == 'LOSO; validation is last sorted remaining subject', 'LOSO rule changed')
        decoding = self.config['decoding']
        for key, expected in dict(sequence_length=20, stride=5, bold_delay_trs=4,
                                  target='original_unconvolved_consensus_rating',
                                  window_origin='first_supported_row_of_each_contiguous_run_segment',
                                  test_aggregation='legacy_window_flattened_primary_plus_unique_timepoint_secondary').items():
            require(decoding.get(key) == expected, 'Decoding protocol changed: ' + key)
        self.columns = self.read_json('manifests/columns.json')
        approved = json.loads(Path(__file__).with_name('approved_columns.json').read_text())
        require(self.columns == approved, 'Target column identity/order changed')
        self.index = self.read_json('manifests/window_index.json')
        self.subjects = self.index['subjects']
        require(len(self.subjects) == 30 and self.subjects == sorted(set(self.subjects)), 'Invalid subjects')
        for subject in self.subjects:
            validate_subject(subject)
        require(self.index['n_windows'] == 42539 and self.index['window_length'] == 20
                and self.index['n_rois'] == 421 and self.index['cortical_indices'] == [0, 400], 'Window layout changed')
        with self.path('manifests/runs.csv').open(newline='') as stream:
            self.runs = list(csv.DictReader(stream))
        require(len(self.runs) == 420 and len(set(r['run_id'] for r in self.runs)) == 420, 'Not 420 unique runs')
        require([r['run_id'] for r in self.runs] == self.index['run_ids'], 'Run index ordering changed')
        require(sorted(set(r['subject'] for r in self.runs)) == self.subjects, 'Run subject coverage differs')
        x, y = self.array('fmri421'), self.array('targets')
        require(x.shape == (42539, 20, 421) and y.shape == (42539, 20, 50), 'Unexpected full420 array shapes')
        require(x.dtype == np.float32 and y.dtype == np.float32, 'Expected float32 windows')
        self.run_index, self.start_tr, self.subject_code = [self.array(n) for n in ('run_index', 'start_tr', 'subject_code')]
        for array in (self.run_index, self.start_tr, self.subject_code):
            require(array.shape == (42539,) and array.dtype.kind in 'iu', 'Invalid window metadata array')
        require(np.array_equal(np.unique(self.run_index), np.arange(420)), 'Missing or invalid run coverage')
        require(np.array_equal(np.unique(self.subject_code), np.arange(30)), 'Missing subject coverage')
        require((self.start_tr >= 0).all(), 'Negative start TR')
        expected_code = np.array([self.subjects.index(r['subject']) for r in self.runs])
        require(np.array_equal(self.subject_code, expected_code[self.run_index]), 'Run/subject index mismatch')
        self.folds = self.read_json('manifests/fold_window_hashes.json')
        source_folds = self.read_json('manifests/folds.json')
        require(len(self.folds) == 30 and {f['test_subject'] for f in self.folds} == set(self.subjects), 'Need 30 unique folds')
        require(len(source_folds) == 30 and {f['test'] for f in source_folds} == set(self.subjects), 'Invalid declared folds')
        declared = {f['test']: f for f in source_folds}
        self.fold_ids = {}
        for fold in self.folds:
            subject = fold['test_subject']
            remaining = [s for s in self.subjects if s != subject]
            expected = dict(train=remaining[:-1], validation=[remaining[-1]], test=[subject])
            declaration = declared[subject]
            require(declaration['train'] == expected['train'] and declaration['validation'] == remaining[-1],
                    'Declared LOSO train/validation mismatch')
            ids = {}
            for split, subjects in expected.items():
                entry = fold[split]
                path = self.path(entry['path'])
                require(entry['sha256'] == self.files[entry['path']]['sha256'], 'Fold SHA disagrees with seal')
                a = np.load(path, allow_pickle=False)
                expected_ids = np.flatnonzero(np.isin(self.subject_code, [self.subjects.index(s) for s in subjects]))
                require(a.dtype == np.int64 and a.ndim == 1 and len(a) == entry['n_windows'], 'Invalid fold indices')
                require(np.array_equal(a, expected_ids), 'Fold IDs violate complete LOSO partition: ' + subject + '/' + split)
                require(len(a) >= (128 if split == 'train' else 1), 'Empty loader/drop_last fold')
                ids[split] = a
            self.fold_ids[subject] = ids
        self.folds.sort(key=lambda f: f['test_subject'])
        self.verify_unchanged()

    @staticmethod
    def stat(path):
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def path(self, relative):
        path = Path(relative)
        require(not path.is_absolute() and '..' not in path.parts and relative in self.files,
                'Unsealed or escaping input path: ' + relative)
        target = self.inputs / path
        require(target.resolve(strict=True).is_relative_to(self.inputs), 'Input symlink escapes isolated release')
        require(target.is_file(), 'Missing input: ' + relative)
        return target

    def read_json(self, relative):
        return json.loads(self.path(relative).read_text())

    def array(self, name):
        return np.load(self.path('data/windows/' + name + '.npy'), mmap_mode='r', allow_pickle=False)

    def verify_unchanged(self):
        require(sha256(self.inputs / 'manifests/input_sha256.json') == self.seal_sha256, 'Input seal changed')
        for relative, stat in self.stats.items():
            require(self.stat(self.path(relative)) == stat, 'Verified input changed during process: ' + relative)

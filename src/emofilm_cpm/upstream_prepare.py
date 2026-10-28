"""Fixed-protocol preparation from caller-authenticated ROI signals and clocks.

Source identity, clock evidence and the complete 399-run cohort are verified by
the caller. Buffers retain supported interpolation values even outside movie
bounds; the separate masks determine which rows may enter analyses.
"""

import json
import re
from pathlib import Path

import numpy as np

from ._alignment_definitions import spatial_design
from ._analysis_common import sha256, write_json
from .alignment import subject_folds, supported_interp, window_starts


TR_SECONDS = 1.3
WINDOW_LENGTH = 20
WINDOW_STRIDE = 5
BOLD_DELAY_TRS = 4
N_ROIS = 421
N_RATINGS = 50
RUN_FIELDS = (
    'fmri', 'scan_time_s', 'film_time_s', 'annotation', 'annotation_valid',
    'hrf', 'hrf_filtered', 'spatial_valid', 'decoder_target',
    'decoder_label_time_s', 'decoder_valid', 'window_starts',
)


def protocol():
    """Return a fresh copy of the fixed preparation settings, not overrides."""
    return {
        'tr_seconds': TR_SECONDS,
        'decoding': {
            'target': 'original_unconvolved_consensus_rating',
            'bold_delay_trs': BOLD_DELAY_TRS,
            'sequence_length': WINDOW_LENGTH,
            'stride': WINDOW_STRIDE,
            'window_origin': 'first_supported_row_of_each_contiguous_run_segment',
        },
        'spatial': {
            'hrf': 'spm', 'hrf_duration_seconds': 32.0, 'dt_seconds': 0.1,
            'minimum_history_seconds': 32.0,
            'filter': {'detrend': True, 'standardize': False,
                       'high_pass': 0.01, 'low_pass': 0.1},
        },
    }


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
        raise ValueError(f'{name} must contain finite real numbers')
    return array


def _scalar(value, name):
    array = _real_array(value, name)
    if array.ndim != 0:
        raise ValueError(f'{name} must be a scalar')
    return float(array)


def _ratings(values, times):
    values = _real_array(values, 'ratings_values').astype(np.float64, copy=False)
    times = _real_array(times, 'ratings_times').astype(np.float64, copy=False)
    if (values.ndim != 2 or values.shape[1] != N_RATINGS or times.ndim != 1
            or len(times) < 2 or len(values) != len(times)
            or not np.all(np.diff(times) > 0)):
        raise ValueError('Require at least two 50-column ratings and matching increasing times')
    return values, times


def load_ratings(tsv, sidecar, expected_columns):
    """Read plain/gzipped ratings and their JSON sidecar; return values, times.

    expected_columns is the caller's trusted, ordered list of 50 unique names.
    Calculations retain float64 source precision until run buffers are stored.
    """
    metadata = json.loads(Path(sidecar).read_text(encoding='utf-8'))
    expected_columns = list(expected_columns)
    if (len(expected_columns) != N_RATINGS
            or any(not isinstance(name, str) or not name for name in expected_columns)
            or len(set(expected_columns)) != N_RATINGS):
        raise ValueError('expected_columns must contain 50 unique, nonempty names')
    if not isinstance(metadata, dict) or metadata.get('Columns') != expected_columns:
        raise ValueError('Rating column names/order differ from expected_columns')
    if not {'StartTime', 'SamplingFrequency'}.issubset(metadata):
        raise ValueError('Rating sidecar requires StartTime and SamplingFrequency')
    start = _scalar(metadata['StartTime'], 'StartTime')
    frequency = _scalar(metadata['SamplingFrequency'], 'SamplingFrequency')
    if frequency <= 0:
        raise ValueError('SamplingFrequency must be positive')
    values = np.loadtxt(tsv, delimiter='\t', ndmin=2)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        times = start + np.arange(len(values)) / frequency
    return _ratings(values, times)


def _float32(values):
    with np.errstate(over='ignore', invalid='ignore'):
        return np.asarray(values, dtype=np.float32)


def build_run(fmri, onset, duration, ratings_values, ratings_times):
    """Return exactly the deployed run NPZ fields, without writing any files.

    Use the deployed arithmetic, not decoder_targets: that convenience helper
    snaps clock roundoff and clears invalid buffers, changing prepared inputs.
    """
    fmri = _real_array(fmri, 'fmri')
    if fmri.ndim != 2 or fmri.shape[1] != N_ROIS or len(fmri) < WINDOW_LENGTH:
        raise ValueError('fmri must have shape (n, 421) with at least 20 volumes')
    fmri = _float32(fmri)
    if not np.isfinite(fmri).all():
        raise ValueError('fmri is not finite when stored as float32')
    onset, duration = _scalar(onset, 'onset'), _scalar(duration, 'duration')
    if onset < 0 or duration <= 0:
        raise ValueError('Require nonnegative onset and positive duration')
    values, times = _ratings(ratings_values, ratings_times)
    scan = np.arange(len(fmri)) * TR_SECONDS
    film_time = scan - onset
    annotation = supported_interp(times, values, film_time)
    valid = np.isfinite(annotation).all(axis=1) & (film_time >= 0) & (film_time < duration)
    label_time = film_time - BOLD_DELAY_TRS * TR_SECONDS
    targets = supported_interp(times, values, label_time)
    decoder_valid = (np.isfinite(targets).all(axis=1)
                     & (film_time >= 0) & (film_time < duration))
    starts = window_starts(decoder_valid, WINDOW_LENGTH, WINDOW_STRIDE)
    if not len(starts):
        raise ValueError('Run has no complete supported decoding windows')
    spatial = protocol()['spatial']
    hrf, filtered = spatial_design(values, times, film_time, TR_SECONDS, spatial)
    fields = {
        'fmri': fmri, 'scan_time_s': scan, 'film_time_s': film_time,
        'annotation': _float32(annotation), 'annotation_valid': valid,
        'hrf': _float32(hrf), 'hrf_filtered': _float32(filtered),
        'spatial_valid': valid & (film_time >= times[0] + spatial['minimum_history_seconds']),
        'decoder_target': _float32(targets), 'decoder_label_time_s': label_time,
        'decoder_valid': decoder_valid, 'window_starts': starts,
    }
    validate_run(fields)
    return fields


def validate_run(fields):
    """Validate saved fields without rewriting them; return None on success.

    Recompute *all* starts from contiguous mask segments, including their stride
    origins. Source-dependent mask equality needs ratings and movie duration and
    is established by build_run, not inferred from these metadata-free arrays.
    """
    if set(fields) != set(RUN_FIELDS):
        raise ValueError('Run fields differ from the prepared NPZ schema')
    arrays = {name: np.asarray(fields[name]) for name in RUN_FIELDS}
    fmri = arrays['fmri']
    if fmri.ndim != 2 or fmri.shape[1] != N_ROIS or len(fmri) < WINDOW_LENGTH:
        raise ValueError('fmri must have shape (n, 421) with at least 20 volumes')
    n = len(fmri)
    for name in ('fmri', 'annotation', 'hrf', 'hrf_filtered', 'decoder_target'):
        array = arrays[name]
        width = N_ROIS if name == 'fmri' else N_RATINGS
        if array.shape != (n, width) or array.dtype != np.float32:
            raise ValueError(f'{name} must be float32 with shape ({n}, {width})')
        if np.isinf(array).any() or (name in ('fmri', 'hrf', 'hrf_filtered')
                                    and not np.isfinite(array).all()):
            raise ValueError(f'{name} contains invalid nonfinite values')
        if name in ('annotation', 'decoder_target'):
            if not (np.isfinite(array).all(axis=1) | np.isnan(array).all(axis=1)).all():
                raise ValueError(f'{name} contains partially nonfinite rows')
    for name in ('scan_time_s', 'film_time_s', 'decoder_label_time_s'):
        array = arrays[name]
        if array.shape != (n,) or array.dtype != np.float64 or not np.isfinite(array).all():
            raise ValueError(f'{name} must be finite float64 with shape ({n},)')
    scan, film_time = arrays['scan_time_s'], arrays['film_time_s']
    if not np.array_equal(scan, np.arange(n) * TR_SECONDS):
        raise ValueError('scan_time_s differs from the fixed TR clock')
    if film_time[0] > 0 or not np.array_equal(film_time, scan + film_time[0]):
        raise ValueError('film_time_s must subtract a constant nonnegative onset')
    if not np.array_equal(arrays['decoder_label_time_s'], film_time - BOLD_DELAY_TRS * TR_SECONDS):
        raise ValueError('decoder_label_time_s differs from the fixed 4-TR delay')
    for name in ('annotation_valid', 'spatial_valid', 'decoder_valid'):
        mask = arrays[name]
        if mask.shape != (n,) or mask.dtype != bool:
            raise ValueError(f'{name} must be a Boolean vector with shape ({n},)')
    for name, mask_name in (('annotation', 'annotation_valid'), ('decoder_target', 'decoder_valid')):
        mask = arrays[mask_name]
        if not np.isfinite(arrays[name][mask]).all() or np.any(film_time[mask] < 0):
            raise ValueError(f'{mask_name} selects unsupported rows')
    if np.any(arrays['spatial_valid'] & ~arrays['annotation_valid']):
        raise ValueError('spatial_valid must be a subset of annotation_valid')
    starts = arrays['window_starts']
    if (starts.ndim != 1 or starts.dtype != np.int64 or not len(starts)
            or np.any(starts < 0) or np.any(starts > n - WINDOW_LENGTH)):
        raise ValueError('window_starts must be nonempty, in-range int64 starts')
    expected = window_starts(arrays['decoder_valid'], WINDOW_LENGTH, WINDOW_STRIDE)
    if not np.array_equal(starts, expected):
        raise ValueError('window_starts differ from contiguous valid segments and their stride')


def _identifier(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError(f'{name} must be a nonempty, path-safe identifier')
    return value


def _count(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _read_run(root, row):
    subject = _identifier(row['subject'], 'subject')
    film = _identifier(row['film'], 'film')
    run_id = _identifier(row['run_id'], 'run_id')
    if run_id != f'{subject}_{film}' or row['data'] != f'data/runs/{run_id}.npz':
        raise ValueError('Run identity differs from subject/film or its data path')
    path = root / row['data']
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Run data path escapes the prepared root')
    with np.load(path, allow_pickle=False) as archive:
        fields = {name: archive[name] for name in archive.files}
    validate_run(fields)
    if len(fields['window_starts']) != _count(row['n_windows'], 'n_windows'):
        raise ValueError(f'{run_id}: n_windows differs from saved starts')
    if len(fields['fmri']) != _count(row['n_volumes'], 'n_volumes'):
        raise ValueError(f'{run_id}: n_volumes differs from saved fmri')
    if 'tr' in row and _scalar(row['tr'], 'tr') != TR_SECONDS:
        raise ValueError(f'{run_id}: TR differs from the fixed protocol')
    return fields


def build_windows(root, rows):
    """Materialize staged run NPZs into the deployed window/fold file layout.

    rows is an ordered iterable of mappings containing subject, film, run_id,
    data, n_volumes and n_windows (numeric counts, not unparsed CSV strings).
    root already contains data/runs and may contain manifests/runs.csv. All
    window/fold destinations must be new. The caller owns atomic publication
    of this staging root; this function never trains or creates task manifests.
    Return the window_index mapping. Run arrays are loaded one run at a time.
    """
    root = Path(root)
    rows = [dict(row) for row in rows]
    if not rows:
        raise ValueError('Need at least one prepared run')
    required = {'subject', 'film', 'run_id', 'data', 'n_volumes', 'n_windows'}
    if any(not required.issubset(row) for row in rows):
        raise ValueError('Run rows are missing identity, path or count fields')
    subjects = sorted({_identifier(row['subject'], 'subject') for row in rows})
    folds = subject_folds(subjects)
    run_ids = [_identifier(row['run_id'], 'run_id') for row in rows]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError('Duplicate run_id in window rows')
    if len(rows) > np.iinfo(np.int16).max + 1 or len(subjects) > np.iinfo(np.int16).max + 1:
        raise ValueError('Run or subject indices exceed int16 storage')
    folder, manifests = root / 'data/windows', root / 'manifests'
    destinations = [folder] + [manifests / name for name in (
        'folds.json', 'window_index.json', 'fold_indices', 'fold_window_hashes.json')]
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise FileExistsError('Window/fold outputs already exist; use a new staging root')
    n = 0
    for row in rows:
        fields = _read_run(root, row)
        if fields['window_starts'][-1] > np.iinfo(np.int32).max:
            raise ValueError('Window starts exceed int32 storage')
        n += len(fields['window_starts'])
    del fields
    folder.mkdir(parents=True, exist_ok=False)
    arrays = {}
    try:
        for name, shape, dtype in (
            ('fmri421', (n, WINDOW_LENGTH, N_ROIS), np.float32),
            ('targets', (n, WINDOW_LENGTH, N_RATINGS), np.float32),
            ('subject_code', (n,), np.int16), ('run_index', (n,), np.int16),
            ('start_tr', (n,), np.int32),
        ):
            arrays[name] = np.lib.format.open_memmap(folder / f'{name}.npy', mode='w+',
                                                    dtype=dtype, shape=shape)
        codes = {subject: i for i, subject in enumerate(subjects)}
        offset = 0
        for ri, row in enumerate(rows):
            fields = _read_run(root, row)
            starts = fields['window_starts']
            indices = starts[:, None] + np.arange(WINDOW_LENGTH)
            stop = offset + len(starts)
            arrays['fmri421'][offset:stop] = fields['fmri'][indices]
            arrays['targets'][offset:stop] = fields['decoder_target'][indices]
            arrays['subject_code'][offset:stop] = codes[row['subject']]
            arrays['run_index'][offset:stop] = ri
            arrays['start_tr'][offset:stop] = starts
            offset = stop
        if offset != n:
            raise ValueError('Window count changed during materialization')
        for array in arrays.values():
            array.flush()
        index = {'subjects': subjects, 'run_ids': run_ids, 'n_windows': n,
                 'window_length': WINDOW_LENGTH, 'n_rois': N_ROIS, 'cortical_indices': [0, 400]}
        write_json(manifests / 'window_index.json', index)
        write_json(manifests / 'folds.json', folds)
        fold_info = []
        (manifests / 'fold_indices').mkdir(parents=True, exist_ok=False)
        for fold in folds:
            entry = {'test_subject': fold['test']}
            for split, ids in (('train', fold['train']), ('validation', [fold['validation']]),
                               ('test', [fold['test']])):
                ix = np.flatnonzero(np.isin(arrays['subject_code'], [codes[s] for s in ids]))
                path = manifests / 'fold_indices' / f"{fold['test']}_{split}.npy"
                np.save(path, ix)
                entry[split] = {'n_windows': len(ix), 'path': str(path.relative_to(root)),
                                'sha256': sha256(path)}
            fold_info.append(entry)
        write_json(manifests / 'fold_window_hashes.json', fold_info)
        return index
    finally:
        for array in arrays.values():
            array._mmap.close()

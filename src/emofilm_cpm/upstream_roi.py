"""Extract 421 ROI signals from an authenticated, already-preprocessed BOLD run.

Callers bind exact BOLD/atlas paths to their source manifest, including session,
atlas hashes and map order. No downloading, registration or raw preprocessing is
performed. Label atlases use nearest-neighbor resampling to BOLD; probability
maps must already share its grid. Cleaning uses detrending, a
0.01--0.10 Hz Butterworth filter and population (ddof=0) z scores, explicitly
independent of Nilearn's version-dependent standardization defaults.
Numeric regression tests cover Nilearn 0.12.1 and 0.14.0. Bitwise reproduction
also requires pinning the NumPy/SciPy stack, not just the Nilearn version.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg


HO_LABELS = (
    'Amygdala_L', 'Amygdala_R', 'Hippocampus_L', 'Hippocampus_R',
    'Caudate_L', 'Caudate_R', 'Putamen_L', 'Putamen_R',
    'Pallidum_L', 'Pallidum_R', 'Thalamus_L', 'Thalamus_R',
    'NAcc_L', 'NAcc_R', 'Brainstem',
)
HO_COLUMNS = (0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
VTA_LABELS = ('VTA_L', 'VTA_R')
ATAG_LABELS = ('SN_L', 'SN_R', 'STN_L', 'STN_R', 'RN_L', 'RN_R', 'PAG')
ROI_LABELS = (
    tuple(f'Schaefer400_{index:03d}' for index in range(1, 401))
    + tuple(HO_LABELS[index] for index in HO_COLUMNS) + VTA_LABELS + ATAG_LABELS
)


def _population_zscore(signals):
    values = signals - signals.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    scale[scale < np.finfo(np.float64).eps] = 1.0
    return values / scale


def _check_affine(image, name):
    affine = image.affine
    if (not np.isfinite(affine).all() or np.linalg.det(affine[:3, :3]) == 0
            or not np.array_equal(affine[3], [0, 0, 0, 1])):
        raise ValueError(f'{name}: invalid affine')


def _check_grid(image, reference, name):
    _check_affine(image, name)
    if (image.shape[:3] != reference.shape[:3]
            or not np.array_equal(image.affine, reference.affine)):
        raise ValueError(f'{name}: spatial grid differs from BOLD')


def _check_clock(image, expected_volumes, expected_tr):
    if (isinstance(expected_volumes, (bool, np.bool_))
            or not isinstance(expected_volumes, (int, np.integer))
            or expected_volumes < 1):
        raise ValueError('expected_volumes must be a positive integer')
    if image.ndim != 4 or image.shape[3] != expected_volumes:
        raise ValueError('BOLD volume count differs from expected_volumes')
    if (isinstance(expected_tr, (bool, np.bool_)) or not np.isfinite(expected_tr)
            or expected_tr <= 0 or expected_tr >= 5):
        raise ValueError('expected_tr must be positive and support the 0.10 Hz filter')
    factors = {'sec': 1.0, 'msec': 0.001, 'usec': 0.000001}
    unit = image.header.get_xyzt_units()[1]
    if unit not in factors:
        raise ValueError('BOLD must declare a temporal unit')
    # Compare in the header's own representation, without a broad TR tolerance.
    dtype = image.header.structarr['pixdim'].dtype
    expected_header_tr = np.asarray(expected_tr / factors[unit], dtype=dtype).item()
    if image.header.get_zooms()[3] != expected_header_tr:
        raise ValueError('BOLD TR differs from expected_tr')


def _check_labels(image, width, name):
    if image.ndim != 3:
        raise ValueError(f'{name}: require a 3-D label image')
    values = image.get_fdata()
    if not np.array_equal(np.unique(values), np.arange(width + 1)):
        raise ValueError(f'{name}: labels must be exactly 0..{width}')


def _label_image(image, reference, width, name):
    from nilearn.image import resample_to_img

    _check_affine(image, name)
    _check_labels(image, width, name)
    if (image.shape != reference.shape[:3]
            or not np.array_equal(image.affine, reference.affine)):
        image = resample_to_img(image, reference, interpolation='nearest',
                                force_resample=False, copy_header=True)
    _check_grid(image, reference, name)
    _check_labels(image, width, name)
    return image


def _map_design(image, width, name):
    if image.ndim != 4 or image.shape[3] != width:
        raise ValueError(f'{name}: require exactly {width} probability maps')
    maps = image.get_fdata(dtype=np.float32)
    if not np.isfinite(maps).all() or np.any(maps < 0) or np.any(maps > 1):
        raise ValueError(f'{name}: maps must contain finite probabilities in [0, 1]')
    support = np.any(maps != 0, axis=3)
    coordinates = np.where(support)
    if not coordinates[0].size:
        raise ValueError(f'{name}: empty map support')
    bbox = tuple(slice(int(axis.min()), int(axis.max()) + 1) for axis in coordinates)
    support_crop = support[bbox]
    matrix = maps[bbox + (slice(None),)][support_crop, :]
    if np.linalg.matrix_rank(matrix) != width:
        raise ValueError(f'{name}: map matrix is rank deficient')
    return bbox, support_crop, matrix


def _extract_maps(bold, design, tr):
    from nilearn.signal import clean

    bbox, support, matrix = design
    data = bold[bbox + (slice(None),)][support, :]
    raw = linalg.lstsq(matrix, data)[0].T
    filtered = clean(raw, detrend=True, standardize=False,
                     standardize_confounds=True, t_r=tr,
                     low_pass=0.10, high_pass=0.01)
    return _population_zscore(filtered).astype(np.float32, copy=False)


def extract_run(bold_path, atlas_paths, expected_volumes, expected_tr=1.3):
    """Return float32[n, 421] in ROI_LABELS order, or reject invalid input.

    atlas_paths requires schaefer (labels 0..400), ho (labels 0..15 in
    HO_LABELS order), vta (VTA_LABELS order), and atag (ATAG_LABELS order).
    Label atlases are resampled with nearest-neighbor interpolation, without
    changing their label order. The latter two must be fixed, already-resampled
    4-D probability maps. All semantic identity/order is bound by the caller.
    """
    import nibabel as nib
    from nilearn.maskers import NiftiLabelsMasker

    if set(atlas_paths) != {'schaefer', 'ho', 'vta', 'atag'}:
        raise ValueError('Require exactly schaefer, ho, vta and atag atlas paths')
    bold_img = nib.load(str(bold_path))
    _check_clock(bold_img, expected_volumes, expected_tr)
    _check_grid(bold_img, bold_img, 'BOLD')
    atlases = {name: nib.load(str(path)) for name, path in atlas_paths.items()}
    for name in ('vta', 'atag'):
        _check_grid(atlases[name], bold_img, name)
    for name, width in (('schaefer', 400), ('ho', 15)):
        atlases[name] = _label_image(atlases[name], bold_img, width, name)
    designs = {name: _map_design(atlases[name], width, name)
               for name, width in (('vta', 2), ('atag', 7))}

    source_dtype = bold_img.get_data_dtype()
    if not (np.issubdtype(source_dtype, np.integer)
            or np.issubdtype(source_dtype, np.floating)):
        raise ValueError('BOLD must contain real numeric data')
    dtype = np.float64 if source_dtype.itemsize > 4 else np.float32
    bold = bold_img.get_fdata(dtype=dtype)
    if not np.isfinite(bold).all():
        raise ValueError('BOLD contains non-finite values')
    header = bold_img.header.copy()
    header.set_data_dtype(dtype)
    float_img = bold_img.__class__(bold, bold_img.affine, header)
    blocks = []
    for name, width in (('schaefer', 400), ('ho', 15)):
        masker = NiftiLabelsMasker(
            labels_img=atlases[name], resampling_target=None,
            standardize=False, detrend=True, high_pass=0.01, low_pass=0.10,
            t_r=expected_tr, reports=False,
        )
        values = masker.fit_transform(float_img)
        if (values.shape != (expected_volumes, width)
                or not np.array_equal(masker.labels_, np.arange(width + 1))):
            raise ValueError(f'{name}: extracted labels or shape differ')
        values = _population_zscore(values).astype(np.float32, copy=False)
        blocks.append(values if name == 'schaefer' else values[:, HO_COLUMNS])
    blocks.extend(_extract_maps(bold, designs[name], expected_tr) for name in ('vta', 'atag'))
    result = np.concatenate(blocks, axis=1)
    if result.shape != (expected_volumes, 421) or not np.isfinite(result).all():
        raise ValueError('Invalid extracted ROI signals')
    return result


def _check_sha256(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in '0123456789abcdef' for char in value)):
        raise ValueError('Require a trusted lowercase SHA-256 digest')


def verify_vta_cache(cache_path, metadata_path, *, expected_cache_sha256,
                     expected_metadata_sha256, expected_runs=None,
                     expected_reference_sha256=None, expected_maps_sha256=None):
    """Authenticate a finalized VTA cache and return a tuple of float32 runs.

    Both expected file digests must come from a trusted external manifest.
    expected_runs, when supplied, is an ordered sequence of mappings containing
    subject, film and n_volumes. Cache files do not encode session; the caller
    must bind these unique subject/film pairs to its session-aware manifest.
    Reference and derived-map digests can also be bound to that manifest.
    """
    _check_sha256(expected_cache_sha256)
    _check_sha256(expected_metadata_sha256)
    raw_metadata = Path(metadata_path).read_bytes()
    if hashlib.sha256(raw_metadata).hexdigest() != expected_metadata_sha256:
        raise ValueError('VTA metadata checksum mismatch')
    metadata = json.loads(raw_metadata)
    if metadata.get('cache_sha256') != expected_cache_sha256:
        raise ValueError('VTA metadata names a different cache digest')
    if metadata.get('roi_labels') != list(VTA_LABELS):
        raise ValueError('VTA metadata label order differs')
    for actual, expected in (
        (metadata.get('reference_dataset_sha256'), expected_reference_sha256),
        (metadata.get('derived_maps', {}).get('sha256'), expected_maps_sha256),
    ):
        _check_sha256(actual)
        if expected is not None:
            _check_sha256(expected)
            if actual != expected:
                raise ValueError('VTA source or derived-map digest differs')
    extraction = metadata.get('extraction', {})
    required = dict(source_derivative='space-MNI_desc-ppres_bold', backend='bbox',
                    detrend=True, high_pass_hz=0.01, low_pass_hz=0.10,
                    tr_seconds=1.3, standardize=True)
    if any(extraction.get(key) != value for key, value in required.items()):
        raise ValueError('VTA extraction parameters differ')

    # Hash the same open file before allowing its trusted object arrays to load.
    with Path(cache_path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
        if digest.hexdigest() != expected_cache_sha256:
            raise ValueError('VTA cache checksum mismatch')
        stream.seek(0)
        with np.load(stream, allow_pickle=True) as archive:
            keys = {'vta_timeseries', 'valid_indices', 'subjects', 'films', 'n_volumes', 'roi_labels'}
            if not keys.issubset(archive.files):
                raise ValueError('VTA cache is missing required arrays')
            cache = {key: archive[key] for key in keys}
    count = len(cache['vta_timeseries'])
    if count < 1 or any(cache[key].shape != (count,)
                        for key in ('valid_indices', 'subjects', 'films', 'n_volumes')):
        raise ValueError('VTA cache run array lengths differ')
    if (not np.issubdtype(cache['valid_indices'].dtype, np.integer)
            or not np.array_equal(cache['valid_indices'], np.arange(count))):
        raise ValueError('VTA cache indices differ from the ordered run sequence')
    if not np.issubdtype(cache['n_volumes'].dtype, np.integer) or np.any(cache['n_volumes'] <= 0):
        raise ValueError('VTA cache volume counts must be positive integers')
    if not np.array_equal(cache['roi_labels'], VTA_LABELS):
        raise ValueError('VTA cache label order differs')
    identities = list(zip(cache['subjects'].tolist(), cache['films'].tolist()))
    if (any(not isinstance(value, str) or not value for pair in identities for value in pair)
            or len(set(identities)) != count):
        raise ValueError('VTA cache identities must be unique subject/film strings')
    summary = metadata.get('signal_summary', {})
    if (summary.get('n_runs') != count
            or summary.get('n_subjects') != len(set(cache['subjects']))
            or summary.get('n_timepoints') != int(cache['n_volumes'].sum())):
        raise ValueError('VTA metadata counts differ from the cache')
    if expected_runs is not None:
        expected = [(row['subject'], row['film'], row['n_volumes']) for row in expected_runs]
        actual = [(subject, film, int(n)) for (subject, film), n
                  in zip(identities, cache['n_volumes'])]
        if actual != expected:
            raise ValueError('VTA cache differs from the expected ordered runs')
    runs = []
    for index, n_volumes in enumerate(cache['n_volumes']):
        values = np.asarray(cache['vta_timeseries'][index], dtype=np.float32)
        if (values.shape != (n_volumes, 2) or not np.isfinite(values).all()
                or np.any(values.std(axis=0) == 0)):
            raise ValueError(f'Invalid VTA signals at run {index}')
        runs.append(values)
    return tuple(runs)

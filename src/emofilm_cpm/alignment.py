"""Validated access to the corrected analysis's time and split definitions."""
import numpy as np

from . import _alignment_definitions as original


def _interpolation_inputs(times, values, query):
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    query = np.asarray(query, dtype=float)
    if (times.ndim != 1 or query.ndim != 1 or values.ndim != 2
            or len(times) < 2 or len(times) != len(values) or values.shape[1] == 0
            or not np.isfinite(times).all() or not np.isfinite(values).all()
            or not np.isfinite(query).all() or not np.all(np.diff(times) > 0)):
        raise ValueError("Expected finite, increasing times and matching 2-D ratings")
    return times, values, query


def supported_interp(times, values, query):
    """Interpolate observed ratings only; unsupported queries return NaN."""
    return original.supported_interp(*_interpolation_inputs(times, values, query))


def _snap_clock_boundaries(values, boundaries, scale):
    """Use operand magnitudes before cancellation to bound clock roundoff."""
    for boundary in boundaries:
        tolerance = np.finfo(float).eps * (scale + abs(boundary))
        values = np.where(np.abs(values - boundary) <= tolerance, boundary, values)
    return values


def decoder_targets(scan_seconds, movie_onset_seconds, annotation_times, ratings,
                    *, movie_duration_seconds, tr_seconds=1.3, delay_trs=4):
    """Apply movie bounds and delayed rating support, without endpoint padding."""
    scan_seconds = np.asarray(scan_seconds, dtype=float)
    if (scan_seconds.ndim != 1 or not np.isfinite(scan_seconds).all()
            or not np.all(np.diff(scan_seconds) > 0)
            or not np.isfinite(movie_onset_seconds) or not np.isfinite(tr_seconds)
            or tr_seconds <= 0 or not np.isfinite(delay_trs) or delay_trs < 0
            or not np.isfinite(movie_duration_seconds) or movie_duration_seconds <= 0):
        raise ValueError("Invalid scan coordinates, movie timing, TR or delay")
    movie_time = scan_seconds - movie_onset_seconds
    delay = tr_seconds * delay_trs
    annotation_times, ratings, query = _interpolation_inputs(
        annotation_times, ratings, movie_time - delay)
    scale = np.abs(scan_seconds) + abs(movie_onset_seconds)
    query = _snap_clock_boundaries(query, annotation_times[[0, -1]], scale + abs(delay))
    movie_time = _snap_clock_boundaries(movie_time, (0., movie_duration_seconds), scale)
    targets = original.supported_interp(annotation_times, ratings, query)
    valid = ((movie_time >= 0) & (movie_time < movie_duration_seconds)
             & np.isfinite(targets).all(axis=1))
    targets[~valid] = np.nan
    return targets, valid


def window_starts(valid, length=20, stride=5):
    valid = np.asarray(valid)
    if (valid.ndim != 1 or valid.dtype != bool or isinstance(length, bool)
            or isinstance(stride, bool) or not isinstance(length, (int, np.integer))
            or not isinstance(stride, (int, np.integer)) or length <= 0 or stride <= 0):
        raise ValueError("Expected a Boolean mask and positive integer window settings")
    return original.window_starts(valid, length, stride)


def subject_folds(subjects):
    """LOSO; validation is the last sorted subject remaining after test removal."""
    subjects = list(subjects)
    if len(set(subjects)) < 3 or any(not isinstance(s, str) or not s for s in subjects):
        raise ValueError("Need at least three distinct, nonempty subject identifiers")
    return original.folds(subjects)

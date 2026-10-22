"""Definitions extracted without changing their bodies; see provenance/sources.json."""
import numpy as np

def supported_interp(times, values, query):
    times, values, query = np.asarray(times), np.asarray(values), np.asarray(query)
    if len(times) != len(values) or not np.all(np.diff(times) > 0):
        raise ValueError("Invalid annotation clock")
    return np.column_stack([np.interp(query, times, values[:, j], left=np.nan, right=np.nan)
                            for j in range(values.shape[1])])


def window_starts(valid, length=20, stride=5):
    """Never join separated valid segments into a synthetic continuous window."""
    indices = np.flatnonzero(valid)
    pieces = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return np.array([s for p in pieces if len(p) >= length
                     for s in range(int(p[0]), int(p[-1]) - length + 2, stride)], dtype=np.int64)


def folds(subjects):
    subjects = sorted(set(subjects))
    output = []
    for subject in subjects:
        remaining = [s for s in subjects if s != subject]
        output.append({"test": subject, "validation": remaining[-1], "train": remaining[:-1]})
    return output


def spatial_design(values, times, film_times, tr, config):
    from scipy.signal import fftconvolve
    from nilearn.glm.first_level import spm_hrf
    from nilearn.signal import clean
    dt = config["dt_seconds"]
    grid = np.arange(times[0], times[-1] + dt/2, dt)
    signal = supported_interp(times, values, np.minimum(grid, times[-1]))
    kernel = spm_hrf(dt, oversampling=1, time_length=config["hrf_duration_seconds"])
    convolved = fftconvolve(signal, kernel[:, None], mode="full", axes=0)
    ct = times[0] + np.arange(len(convolved))*dt
    # Zeros are baseline outside the convolution support, never observed ratings.
    sampled = np.column_stack([np.interp(film_times, ct, convolved[:, j], left=0, right=0)
                               for j in range(values.shape[1])])
    filtered = clean(sampled, t_r=tr, **config["filter"])
    return sampled, filtered

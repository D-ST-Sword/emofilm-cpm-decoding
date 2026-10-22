"""Frozen arithmetic extracted from the pinned historical sources."""
import numpy as np
import pandas as pd
from scipy import stats

def metrics(p, y):
    p, y = (np.asarray(p, float), np.asarray(y, float))
    assert p.shape == y.shape and p.ndim == 2
    assert np.isfinite(p).all() and np.isfinite(y).all()
    pc, yc = (p - p.mean(0), y - y.mean(0))
    denom = np.sqrt((pc * pc).sum(0) * (yc * yc).sum(0))
    mse = ((p - y) ** 2).mean(0)
    variance = (yc ** 2).mean(0)
    r = np.divide((pc * yc).sum(0), denom, out=np.full(y.shape[1], np.nan), where=denom > 1e-12)
    r2 = 1 - np.divide(mse, variance, out=np.full(y.shape[1], np.nan), where=variance > 1e-12)
    return {'r': r, 'mse': mse, 'r2': r2}

def deduplicate(pred, targets, ids, run_index, start_tr):
    length = pred.shape[1]
    keys = np.stack([np.repeat(run_index[ids], length), (start_tr[ids, None] + np.arange(length)).ravel()], axis=1)
    unique, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    p = np.zeros((len(unique), pred.shape[-1]))
    y = np.zeros((len(unique), targets.shape[-1]))
    np.add.at(p, inv, pred.reshape(-1, pred.shape[-1]))
    np.add.at(y, inv, targets.reshape(-1, targets.shape[-1]))
    p /= counts[:, None]
    y /= counts[:, None]
    assert np.allclose(y[inv], targets.reshape(-1, targets.shape[-1]), atol=1e-06)
    return (unique, p, y)

def score_saved(keys, p, truth, maps, runs, subject, task, columns, target, target_ix, pred_ix, films):
    inputs = np.zeros((len(keys), 37))
    inputs[:, pred_ix] = p
    predictions = np.zeros((len(keys), 3, len(target_ix)), dtype=np.float32)
    rows = []
    for ri in np.unique(keys[:, 0]):
        run = runs.iloc[int(ri)]
        assert run.subject == subject
        fi = films.index(run.film)
        mask = keys[:, 0] == ri
        for mi, method in enumerate(maps['methods']):
            w, b = (maps['weights'][fi, mi], maps['intercepts'][fi, mi])
            assert np.count_nonzero(w[target_ix]) == 0
            pred = inputs[mask] @ w + b
            ideal = truth[mask] @ w + b
            predictions[mask, mi] = pred
            for source, values in [('neural', pred), ('annotation', ideal)]:
                m = metrics(values, truth[mask][:, target_ix])
                for j, index in enumerate(target_ix):
                    rows.append(dict(target=target, seed=task['seed'], subject=subject, film=run.film, run_id=run.run_id, method=str(method), source=source, target_index=index, target_name=columns[index], n_points=int(mask.sum()), **{k: float(v[j]) for k, v in m.items()}))
    df = pd.DataFrame(rows)
    assert np.isfinite(df[['r', 'mse', 'r2']].to_numpy()).all()
    return (df, predictions)

def comparisons(df):
    rows = []
    sources = df.source.unique()

    def add(family, label, a, b):
        aligned = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna()
        assert len(aligned) == 14
        delta = (aligned.a - aligned.b).to_numpy()
        t, p = stats.ttest_1samp(delta, 0.0)
        half = stats.sem(delta) * stats.t.ppf(0.975, len(delta) - 1)
        rows.append(dict(family=family, comparison=label, delta_r=float(delta.mean()), ci_low=float(delta.mean() - half), ci_high=float(delta.mean() + half), t=float(t), p_raw=float(p), n_films=14, positive_films=int((delta > 0).sum())))
    for source in sources:
        s = df[df.source == source]
        primary = s[s.method == 'full'].pivot(index='film', columns='target', values='r')
        for target in ['appraisal', 'expression', 'action', 'physiology']:
            add(source + '_primary', 'feeling_minus_' + target, primary.feeling, primary[target])
        fp = s[s.target == 'feeling'].pivot(index='film', columns='method', values='r')
        add(source + '_primary', 'feeling_full_minus_pca2', fp['full'], fp['pca2'])
        equal = s[s.method == 'block_pca1'].pivot(index='film', columns='target', values='r')
        for target in ['appraisal', 'expression', 'action', 'physiology']:
            add(source + '_equal_dimensions', 'feeling_minus_' + target, equal.feeling, equal[target])
    result = pd.DataFrame(rows)
    result['p_holm'] = np.nan
    for _, group in result.groupby('family'):
        ordered = group.sort_values('p_raw')
        adjusted = np.minimum(1.0, np.maximum.accumulate(ordered.p_raw.to_numpy() * (len(ordered) - np.arange(len(ordered)))))
        result.loc[ordered.index, 'p_holm'] = adjusted
    return result

"""Scientific definitions from src/analysis420/vendor/pool/analyze.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
import itertools
from pathlib import Path
from ..kernels import groups
GROUPS=groups()
METRICS=["r","mse","r2"]

def metrics(prediction, truth):
    p, y = np.asarray(prediction, float), np.asarray(truth, float)
    assert p.shape == y.shape and p.ndim == 2
    assert np.isfinite(p).all() and np.isfinite(y).all()
    pc, yc = p - p.mean(0), y - y.mean(0)
    denom = np.sqrt((pc ** 2).sum(0) * (yc ** 2).sum(0))
    assert (denom > 1e-12).all(), 'Constant prediction or target; inspect explicitly.'
    mse = ((p - y) ** 2).mean(0)
    return {'r': (pc * yc).sum(0) / denom,
            'mse': mse, 'r2': 1 - mse / (yc ** 2).mean(0)}

def variants(target):
    other = [g for g in GROUPS if g != target]
    complete = [i for g in other for i in GROUPS[g]]
    return {'full': complete,
            **{'only_' + g: GROUPS[g] for g in other},
            **{'without_' + g: [i for i in complete if i not in GROUPS[g]] for g in other}}

def moments(a):
    return (len(a), a.sum(0), a.T @ a)

def combine_moments(mom, films):
    return (sum(mom[f][0] for f in films),
            sum(mom[f][1] for f in films),
            sum(mom[f][2] for f in films))

def ridge_path(moment, predictor_ix, target_ix, alphas):
    n, total, gram = moment
    mean = total / n
    centered = gram - np.outer(total, total) / n
    scale = np.sqrt(np.maximum(np.diag(centered)[predictor_ix] / n, 0))
    scale[scale < 1e-12] = 1
    xx = centered[np.ix_(predictor_ix, predictor_ix)] / np.outer(scale, scale)
    xy = centered[np.ix_(predictor_ix, target_ix)] / scale[:, None]
    ev, u = np.linalg.eigh(xx)
    rhs = u.T @ xy
    ws = np.asarray([(u @ (rhs / (np.maximum(ev, 0) + alpha)[:, None])) / scale[:, None]
                     for alpha in alphas])
    bs = mean[target_ix][None, :] - np.einsum('i,aij->aj', mean[predictor_ix], ws)
    return ws, bs

def validation_mse(moment, predictor_ix, target_ix, weights, intercepts):
    n, total, gram = moment
    p, t = predictor_ix, target_ix
    xx, xy = gram[np.ix_(p, p)], gram[np.ix_(p, t)]
    square = np.einsum('aid,ij,ajd->ad', weights, xx, weights)
    square += 2 * intercepts * np.einsum('i,aid->ad', total[p], weights)
    square += n * intercepts ** 2
    square -= 2 * np.einsum('aid,id->ad', weights, xy)
    square -= 2 * intercepts * total[t]
    square += np.diag(gram)[t]
    return square.mean(1) / n

def holm(df, p_column, output_column):
    df[output_column] = np.nan
    for _, group in df.groupby('family'):
        ordered = group.sort_values(p_column)
        adjusted = np.minimum(1., np.maximum.accumulate(ordered[p_column].to_numpy() * (len(ordered) - np.arange(len(ordered)))))
        df.loc[ordered.index, output_column] = adjusted

def summarize(films, out):
    out = Path(out)
    rows = []
    for (source, target, method), group in films.groupby(['source','target','method']):
        assert len(group) == 14 and group.film.nunique() == 14
        for metric in METRICS:
            a = group[metric].to_numpy()
            half = stats.sem(a) * stats.t.ppf(.975, 13)
            rows.append(dict(source=source, target=target, method=method, metric=metric,
                mean=float(a.mean()), ci_low=float(a.mean()-half), ci_high=float(a.mean()+half)))
    pd.DataFrame(rows).to_csv(out / 'condition_summary.csv', index=False)
    signs = np.array(list(itertools.product([-1., 1.], repeat=14)))
    comparisons = []
    def add(family, target, name, a, b):
        paired = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna()
        assert len(paired) == 14
        delta = (paired.a - paired.b).to_numpy()
        t, p = stats.ttest_1samp(delta, 0.)
        half = stats.sem(delta) * stats.t.ppf(.975, 13)
        exact = np.mean(np.abs(signs @ delta / 14) >= abs(delta.mean()) - 1e-14)
        comparisons.append(dict(family=family, target=target, comparison=name,
            delta_r=float(delta.mean()), ci_low=float(delta.mean()-half), ci_high=float(delta.mean()+half),
            t=float(t), p_raw=float(p), p_signflip=float(exact), n_films=14,
            positive_films=int((delta > 0).sum())))
    for source, frame in films.groupby('source'):
        gains = {}
        for target in GROUPS:
            p = frame[frame.target == target].pivot(index='film', columns='method', values='r')
            gains[target] = p['full'] - p['selected_single']
            add(source+'_selected_single', target, 'full_minus_selected_single', p['full'], p['selected_single'])
            for g in GROUPS:
                if g == target:
                    continue
                add(source+'_fixed_singles', target, 'full_minus_only_'+g, p['full'], p['only_'+g])
                add(source+'_refitted_omissions', target, 'full_minus_without_'+g, p['full'], p['without_'+g])
        for target in GROUPS:
            if target != 'feeling':
                add(source+'_gain_specificity', 'feeling', 'feeling_gain_minus_'+target+'_gain', gains['feeling'], gains[target])
    c = pd.DataFrame(comparisons)
    holm(c, 'p_raw', 'p_holm')
    holm(c, 'p_signflip', 'p_signflip_holm')
    c.to_csv(out / 'contrasts.csv', index=False)
    summary = pd.DataFrame(rows)
    table = summary[summary.metric == 'r'].pivot(index=['source','target'], columns='method', values='mean')
    (out / 'RESULTS.txt').write_text(table.to_string() + '\n\n' + c.to_string(index=False) + '\n')

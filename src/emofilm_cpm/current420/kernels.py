"""Explicit imports of the scientific definitions used by the 420-run analysis."""
from importlib import import_module
from types import SimpleNamespace


def groups():
    return dict(appraisal=list(range(10)), expression=list(range(10, 15)),
                action=list(range(15, 25)), feeling=list(range(25, 32)),
                physiology=list(range(32, 37)))


MODULES = {
    'vendor/alignment/common.py': 'common',
    'vendor/derivation/readouts.py': 'ridge',
    'vendor/pool/analyze.py': 'pool',
    'vendor/residual_inference/run.py': 'residual',
    'vendor/public/reference.py': 'paired',
    'vendor/public/replay_ablation.py': 'ablation_base',
    'vendor/main/component_reliance.py': 'ablation_score',
    'vendor/independent/core.py': 'independent',
    'vendor/alignment/prepare_physiology.py': 'physiology_ridge',
}


def definitions(relative, names, namespace=None):
    module = import_module('.scientific.' + MODULES[relative], __package__)
    return SimpleNamespace(**{name: getattr(module, name) for name in names})


def annotation_readout_path(x, y, alphas, method, blocks):
    import numpy as np
    from .verify import require
    require(method in ('full', 'block_pca1'), 'Only full and four-input block_pca1')
    require(len(blocks) == 4 and sorted(i for b in blocks for i in b) == list(range(x.shape[1])),
            'Four disjoint component blocks must partition predictors')
    require(len(alphas) > 0 and np.all(np.asarray(alphas) > 0), 'Positive Ridge penalties required')
    return definitions('vendor/derivation/readouts.py', ['fit_path']).fit_path(x, y, alphas, method, blocks)


def component_pool():
    return definitions('vendor/pool/analyze.py',
                       ['variants', 'moments', 'combine_moments', 'ridge_path', 'validation_mse', 'metrics'])


def paired_statistics():
    return definitions('vendor/public/reference.py', ['paired_stats', 'holm'])

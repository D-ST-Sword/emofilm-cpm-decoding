"""Guarded access to the unchanged training inner loop."""
from collections.abc import Iterable, Iterator, Mapping
import math
from numbers import Integral, Real

import torch

from ._training_definitions import fit as _fit


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')


class _CheckedBatches:
    def __init__(self, loader, split):
        if not isinstance(loader, Iterable) or isinstance(loader, Iterator):
            raise ValueError(f'{split} loader must be re-iterable, not a one-shot iterator')
        try:
            count = len(loader)
        except TypeError:
            count = None
        if count is not None and count <= 0:
            raise ValueError(f'{split} loader contains no batches')
        self.loader, self.split = loader, split

    def __iter__(self):
        count = 0
        for batch in self.loader:
            if not isinstance(batch, (tuple, list)) or len(batch) != 3:
                raise ValueError(f'{self.split} batches must contain (inputs, targets, ids)')
            x, y, _ = batch
            if (not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor)
                    or x.ndim != 3 or y.ndim != 3 or min(x.shape) <= 0
                    or x.shape[:2] != y.shape[:2] or y.shape[-1] != 50):
                raise ValueError(f'{self.split} batches need nonempty [batch, time, ROI] inputs '
                                 'and matching [batch, time, 50] targets')
            count += 1
            yield batch
        if count == 0:
            raise ValueError(f'{self.split} loader yielded no batches')


def fit(model, criterion, train_dl, val_dl, cfg, device, benchmark_steps=None):
    """Fit with validated settings and nonempty, re-iterable batch loaders.

    Validation does not prefetch batches or consume RNG state. Each epoch's
    actual batches are checked, including loaders whose reported length is
    inaccurate. Unsized loaders must still be finite. The original optimizer,
    AMP, scheduling, losses and checkpoint-selection rules are unchanged.
    Invalid batches discovered during iteration abort without rolling back
    earlier updates; only a successful return supplies a fitted checkpoint.
    """
    if not isinstance(cfg, Mapping):
        raise ValueError('Training configuration must be a mapping')
    for name in ('epochs', 'patience'):
        _positive_integer(name, cfg.get(name))
    for name in ('lr', 'weight_decay'):
        value = cfg.get(name)
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value < 0 or (name == 'lr' and value == 0)):
            raise ValueError(f'{name} must be finite and ' + ('positive' if name == 'lr' else 'nonnegative'))
    if benchmark_steps is not None:
        _positive_integer('benchmark_steps', benchmark_steps)
    train = _CheckedBatches(train_dl, 'Training')
    validation = _CheckedBatches(val_dl, 'Validation')
    return _fit(model, criterion, train, validation, cfg, torch.device(device), benchmark_steps)

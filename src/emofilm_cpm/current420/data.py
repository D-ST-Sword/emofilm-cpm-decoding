"""Spawn-safe, immutable memory-mapped full420 inputs only."""
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class Windows(Dataset):
    def __init__(self, inputs, indices, n_rois, augment=False):
        self.x_path = str(inputs / 'data/windows/fmri421.npy')
        self.y_path = str(inputs / 'data/windows/targets.npy')
        self.indices = np.asarray(indices)
        self.n_rois, self.augment = n_rois, augment
        self._open()

    def _open(self):
        self.x = np.load(self.x_path, mmap_mode='r', allow_pickle=False)
        self.y = np.load(self.y_path, mmap_mode='r', allow_pickle=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('x')
        state.pop('y')
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        j = self.indices[index]
        x = torch.from_numpy(np.array(self.x[j], copy=True))
        # Noise is generated over all 421 ROIs before slicing, as in the source.
        if self.augment and torch.rand(()).item() < .3:
            x = x + torch.randn_like(x) * .05
        y = torch.from_numpy(np.array(self.y[j], copy=True))
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise FloatingPointError('Nonfinite full420 input window')
        return x[:, :self.n_rois], y, int(j)


def seed_worker(worker_id):
    torch.set_num_threads(1)
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def loader(inputs, ids, task, cfg, training=False):
    generator = torch.Generator().manual_seed(task['seed'])
    return DataLoader(Windows(inputs, ids, task['n_rois'], training),
                      batch_size=cfg['batch_size'], shuffle=training, drop_last=training,
                      num_workers=2, pin_memory=True, persistent_workers=True,
                      multiprocessing_context='spawn', generator=generator, worker_init_fn=seed_worker)


def close_loaders(loaders):
    for dl in loaders.values():
        iterator = getattr(dl, '_iterator', None)
        if iterator is not None:
            iterator._shutdown_workers()
            dl._iterator = None

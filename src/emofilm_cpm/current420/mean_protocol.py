"""Mean-ablation constants, with the accepted full ten-seed axis."""
from . import SEEDS, SUBJECTS

SLICES = {'Appraisal': (0, 10), 'Expression': (10, 15),
          'Action': (15, 25), 'Physiology': (25, 30)}
BOOTSTRAP_ABLATION = (20000, 20261015)
ABLATION_TASK_IDS = tuple(f'roi{roi}_feeling{width}_noskip_seed{seed}'
                          for roi in (400, 421) for width in (4, 7) for seed in SEEDS)

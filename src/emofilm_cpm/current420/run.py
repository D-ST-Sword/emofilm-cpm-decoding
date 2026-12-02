"""Run one explicitly selected full420 training fold, or validate its inputs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'


def task_grid():
    from . import SEEDS
    from .policy import MAIN400, MAIN421
    tasks = []
    for seed in SEEDS:
        for roi, conditions in ((400, MAIN400), (421, MAIN421)):
            for condition in conditions:
                tasks.append(dict(family='main', n_rois=roi, condition=condition, seed=seed,
                                  task_id=f'roi{roi}_{condition}_seed{seed}'))
            for component in ('appraisal', 'expression', 'action', 'physiology'):
                for skip in (True, False):
                    tasks.append(dict(family='routes', n_rois=roi, target_component=component,
                                      use_skip=skip, seed=seed,
                                      task_id=f"roi{roi}_{component}_{'skip' if skip else 'noskip'}_seed{seed}"))
        for component in ('appraisal', 'expression', 'action', 'feeling', 'physiology'):
            tasks.append(dict(family='target_excluded', n_rois=400, target_component=component,
                              seed=seed, task_id=f'exclude_{component}_seed{seed}'))
    return tasks


def resource_check(root):
    import psutil
    if shutil.disk_usage(root).free < 12 * 1024**3:
        raise RuntimeError('At least 12 GiB free disk is required')
    if psutil.virtual_memory().available < 8 * 1024**3:
        raise RuntimeError('At least 8 GiB available RAM is required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list-tasks', action='store_true')
    parser.add_argument('--root', type=Path, help='Isolated experiment directory containing inputs/')
    parser.add_argument('--task-id')
    parser.add_argument('--subject', help='One held-out participant, e.g. sub-S01')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.list_tasks:
        print(json.dumps(task_grid(), indent=2))
        return
    if not args.root or not args.task_id or not args.subject:
        parser.error('--root, --task-id and --subject are required')
    if __import__('sys').flags.optimize:
        raise RuntimeError('Do not disable scientific assertions with -O')
    from .policy import validate_task
    from .release import Release
    from .training import execute_fold, runtime_hashes
    matches = [t for t in task_grid() if t['task_id'] == args.task_id]
    if len(matches) != 1:
        raise ValueError('Task is not in the full420 ten-seed grid')
    task = validate_task(matches[0])
    root = args.root.resolve(strict=True)
    resource_check(root)
    release = Release(root, root / 'inputs')
    folds = [f for f in release.folds if f['test_subject'] == args.subject]
    if len(folds) != 1:
        raise ValueError('Subject is not in the full420 cohort')
    if args.validate_only:
        print(json.dumps(dict(status='VALIDATED', task=task, subject=args.subject,
                              input_manifest_sha256=release.seal_sha256)))
        return
    import torch
    if args.gpu is None or not torch.cuda.is_available():
        raise RuntimeError('Training requires an explicit --gpu and CUDA; no CPU fallback')
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    base = root / 'results' / task['family'] / task['task_id']
    if not base.resolve().is_relative_to(root / 'results'):
        raise ValueError('Output escapes results/')
    base.mkdir(parents=True, exist_ok=True)
    with (root / 'training420.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute_fold(release, task, folds[0], base, device, runtime_hashes())


if __name__ == '__main__':
    main()

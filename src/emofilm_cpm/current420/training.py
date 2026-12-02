"""Scientific definitions from src/runtime/train.py; see provenance/submission420.json."""
import json
from pathlib import Path
import random
import time
import traceback
from .atomic import inventory, sha256, verify_files, write_json
from .policy import PROTOCOL_ID, validate_task, validate_subject
ARTIFACTS=("best_model.pt","predictions.npz","evaluation.json","history.json","provenance.json")

def runtime_hashes():
    here = Path(__file__).resolve().parent
    return {p.name: sha256(p) for p in sorted(here.iterdir())
            if p.is_file() and p.suffix in ('.py', '.json') and not p.name.startswith('test_')}

def select_task(path, task_id, family=None):
    document = json.loads(Path(path).read_text())
    if isinstance(document, dict):
        tasks = document.get('tasks', [document])
    else:
        tasks = document
    matches = [t for t in tasks if t.get('task_id') == task_id]
    if len(matches) != 1:
        raise ValueError('task-id must select exactly one task JSON record')
    raw = dict(matches[0])
    if family and 'family' not in raw:
        raw['family'] = family
    task = validate_task(raw)
    if family and task['family'] != family:
        raise ValueError('CLI family disagrees with task JSON')
    return task

def checked_complete(folder, expected):
    if folder.is_symlink():
        raise ValueError('Result subject directory may not be a symlink')
    if not (folder / 'complete.json').exists():
        return False
    saved = json.loads((folder / 'complete.json').read_text())
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError('Existing completion identity differs: ' + key)
    if saved.get('status') != 'COMPLETE' or not saved.get('quality', {}).get('valid'):
        raise ValueError('Invalid complete marker')
    if (folder / 'failure.json').exists():
        raise ValueError('Conflicting failure/complete markers')
    if set(saved.get('files', {})) != set(ARTIFACTS):
        raise ValueError('Incomplete artifact inventory')
    verify_files(folder, saved['files'])
    return True

def execute_fold(release, task, fold, base, device, code_hashes):
    import numpy as np
    import torch
    from .data import loader, close_loaders
    from .engine import fit, replace_activations
    from .evaluation import evaluate
    from .dispatch import make_task_model

    subject = fold['test_subject']
    folder = base / subject
    expected = dict(protocol_id=PROTOCOL_ID, family=task['family'], task_id=task['task_id'],
                    task=task, test_subject=subject, subject=subject,
                    input_identity_sha256=release.identity_sha256,
                    input_manifest_sha256=release.seal_sha256, runtime_sha256=code_hashes,
                    config_sha256=release.files['config/protocol.json']['sha256'], fold_hashes=fold)
    if checked_complete(folder, expected):
        print(json.dumps(dict(event='verified_complete', task_id=task['task_id'], subject=subject)), flush=True)
        return 'SKIPPED'
    if folder.exists() and any(folder.iterdir()):
        raise RuntimeError('Previously attempted/incomplete fold; no automatic retry: ' + str(folder))
    folder.mkdir(exist_ok=True)
    record = dict(expected, started_epoch=time.time(), initialization='new_untrained',
                  initialization_seed=task['seed'], checkpoint_loaded=False,
                  activation='LeakyReLU', negative_slope=0.01, dataloader_workers=2,
                  multiprocessing_context='spawn', pin_memory=True, torch_threads=1,
                  torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), device=str(device),
                  device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
                  source_provenance=json.loads(Path(__file__).with_name('source_provenance.json').read_text()))
    write_json(folder / 'attempt.json', record)
    loaders, model = {}, None
    try:
        random.seed(task['seed'])
        np.random.seed(task['seed'])
        torch.manual_seed(task['seed'])
        torch.cuda.manual_seed_all(task['seed'])
        cfg = release.config['training']
        for split in ('train', 'validation', 'test'):
            loaders[split] = loader(release.inputs, release.fold_ids[subject][split], task, cfg, split == 'train')
        model, criterion, key, indices = make_task_model(task, cfg, release.columns,
                                                       release.config['control7_declared_names'])
        record['replaced_modules'] = replace_activations(model, 0.01)
        if not record['replaced_modules']:
            raise ValueError('Missing approved activation replacements')
        record['target_indices'] = list(indices)
        for attr in ('predictor_indices', 'auxiliary_indices', 'target_indices'):
            if hasattr(model, attr):
                record['model_' + attr] = list(getattr(model, attr))
        write_json(folder / 'provenance.json', record)
        model = model.to(device)
        torch.manual_seed(task['seed'])
        torch.cuda.manual_seed_all(task['seed'])
        _, timing = fit(model, criterion, loaders['train'], loaders['validation'], cfg, device, key, folder)
        metrics, quality = evaluate(model, loaders['test'], key, indices, device, folder,
                                    release.run_index, release.start_tr)
        record.update(timing=timing, metrics=metrics, quality=quality, ended_epoch=time.time())
        if not quality['valid']:
            raise FloatingPointError('Nonfinite or constant held-out predictions/undefined correlations')
        release.verify_unchanged()
        if runtime_hashes() != code_hashes:
            raise RuntimeError('Runtime changed during fold; refuse publication')
        write_json(folder / 'provenance.json', record)
        files = inventory(folder, ARTIFACTS)
        write_json(folder / 'complete.json', dict(record, status='COMPLETE', files=files))
        print(json.dumps(dict(event='fold_complete', task_id=task['task_id'], subject=subject,
                              metrics=metrics, quality=quality)), flush=True)
        return 'COMPLETE'
    except BaseException as exc:
        write_json(folder / 'failure.json', dict(record, status='FAILED', error=repr(exc),
                   traceback=traceback.format_exc(), ended_epoch=time.time(), automatic_retry=False))
        raise
    finally:
        close_loaders(loaders)
        del model, loaders
        if device.type == 'cuda':
            torch.cuda.empty_cache()

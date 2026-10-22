"""Model construction and explicit, activation-aware checkpoint loading."""
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import torch

from ._factory import make_model as _make_model
from ._scoring_definitions import replace_activations

CONTROL7_NAMES = ('Urgency', 'PleasantSelf', 'Eyebrows', 'Frown', 'Attention', 'Oppose', 'Heartrate')
COLUMN_NAMES = ('Standards', 'PleasantSelf', 'SocialNorms', 'PleasantOther', 'GoalsOther',
                'Controlled', 'Predictable', 'Suddenly', 'Agent', 'Urgency', 'Lips', 'Tears',
                'Eyebrows', 'Smile', 'Frown', 'Stop', 'Undo', 'Repeat', 'Oppose', 'Attention',
                'Tackle', 'Command', 'Support', 'Move', 'Care', 'Bad', 'Good', 'Calm', 'Strong',
                'IntenseEmotion', 'Alert', 'AtEase', 'Muscle', 'Heartrate', 'Throat', 'Stomach',
                'Warm', 'Anger', 'Guilt', 'WarmHeartedness', 'Disgust', 'Happiness', 'Fear',
                'Regard', 'Anxiety', 'Satisfaction', 'Pride', 'Surprise', 'Love', 'Sad')
REVISIONS = ('original_relu', 'leaky_relu_v2_20261015')
MAIN_CONDITIONS = ('full_cpm', 'without_feeling', 'appraisal_only', 'expression_only',
                   'action_only', 'physiology_only', 'feeling_only', 'control7',
                   'hierarchical_noskip', 'flat_skip', 'flat_noskip', 'emotion_only',
                   'feeling4_skip', 'feeling4_noskip', 'feeling7_skip', 'feeling7_noskip')

# Original source hashes, not hashes of the extracted package modules. Bundling
# these keeps the compatibility check available in wheels without provenance/.
MODEL_SOURCE_SHA256 = MappingProxyType({
    'legacy_models.py': 'c2f3e21fcc7c101fa06de49a61055090726cfca1dd27c7e3a300c64dec1e0b25',
    'models.py': '71482f7fab9835543220a70e22fd21a5a7487d66df0576e6222df45af0d61ca0',
})
_LEGACY_PROTOCOL_SHA256 = '80326eb2e6abc85ddb1d8912c3a3531d821ce2f880cddfe74c912f9ccd69c263'
_LEGACY_TRAIN_SHA256 = 'c3af9965d5142a4967a8e318288fc927dbb6179bf8442dff283cd040dc1e347a'
_LEGACY_ADAPTER_SHA256 = '8f3b6cd80a93f6ab3e8bc38a5b995c0f3179b6639b1a88ca6556dc8afc7378f5'
_LEGACY_CACHE_ADAPTER_SHA256 = 'e0f080dca5ca3a472c3496efffe6303735bc077af6821b6e567961f43e795e14'
_LEGACY_BASE_FIELDS = frozenset((
    'code_sha256', 'config_sha256', 'cuda', 'cudnn', 'dataloader_workers',
    'execution_stage', 'gpu', 'metrics', 'peak_gpu_bytes', 'task',
    'test_subject', 'timing', 'torch',
))
_LEGACY_SPAWN_FIELDS = _LEGACY_BASE_FIELDS | {
    'runtime_adapter_sha256', 'multiprocessing_start_method', 'worker_dataset_storage',
}
_LEGACY_CACHE_FIELDS = _LEGACY_SPAWN_FIELDS | {
    'runtime_cache_adapter_sha256', 'input_cache_sha256', 'input_storage',
}
_ACTIVATION_FIELDS = frozenset(('policy', 'policy_sha256', 'replaced_modules'))


def _verify_legacy_relu(metadata):
    """Recognize only the three inspected, unversioned initial4 record schemas."""
    fields = set(metadata)
    task = metadata.get('task')
    if (fields not in (_LEGACY_BASE_FIELDS, _LEGACY_SPAWN_FIELDS, _LEGACY_CACHE_FIELDS)
            or metadata.get('config_sha256') != _LEGACY_PROTOCOL_SHA256
            or metadata['code_sha256'].get('train.py') != _LEGACY_TRAIN_SHA256
            or metadata.get('execution_stage') != 'initial4'
            or not isinstance(task, dict)):
        raise ValueError('Missing training_revision in unverified legacy metadata')
    seed = task.get('seed')
    if (type(seed) is not int or seed not in (0, 1, 2, 3)
            or task.get('n_folds') != 30 or task.get('node_partition') != seed % 2
            or task.get('task_id') != f"roi{task.get('n_rois')}_{task.get('condition')}_seed{seed}"):
        raise ValueError('Legacy task does not match the verified initial4 schema')
    if fields != _LEGACY_BASE_FIELDS:
        if (metadata['runtime_adapter_sha256'] != _LEGACY_ADAPTER_SHA256
                or metadata['multiprocessing_start_method'] != 'spawn'
                or metadata['worker_dataset_storage'] != 'reopened_readonly_memmaps'):
            raise ValueError('Unverified legacy runtime adapter')
    if fields == _LEGACY_CACHE_FIELDS:
        if (metadata['runtime_cache_adapter_sha256'] != _LEGACY_CACHE_ADAPTER_SHA256
                or metadata['input_storage'] != 'byte_identical_readonly_tmpfs_cache'):
            raise ValueError('Unverified legacy cache adapter')


def _checkpoint_revision(metadata):
    if not isinstance(metadata, dict):
        raise ValueError('Expected a checkpoint metadata object')
    sources = metadata.get('code_sha256')
    if not isinstance(sources, dict):
        raise ValueError('Missing model-source code_sha256 mapping')
    for name, expected in MODEL_SOURCE_SHA256.items():
        if sources.get(name) != expected:
            raise ValueError(f'Unsupported model-source fingerprint: {name}')

    if 'training_revision' not in metadata:
        if _ACTIVATION_FIELDS.intersection(metadata):
            raise ValueError('Missing training_revision with contradictory activation metadata')
        _verify_legacy_relu(metadata)
        return 'original_relu'

    revision = metadata['training_revision']
    if revision not in REVISIONS:
        raise ValueError('Unknown checkpoint training_revision')
    if revision == 'original_relu':
        if _ACTIVATION_FIELDS.intersection(metadata):
            raise ValueError('ReLU revision has contradictory activation metadata')
    else:
        policy = metadata.get('policy')
        if (not isinstance(policy, dict) or policy.get('revision') != revision
                or policy.get('activation') != 'LeakyReLU'
                or policy.get('negative_slope') != 0.01):
            raise ValueError('Activation policy does not match the recorded revision')
    return revision


def make_model(condition, n_rois, config, columns, *, revision):
    if condition not in MAIN_CONDITIONS or revision not in REVISIONS:
        raise ValueError("Unknown model condition or activation revision")
    if n_rois not in (400, 421):
        raise ValueError("This model family expects 400 or 421 ROIs")
    if tuple(columns) != COLUMN_NAMES:
        raise ValueError("Target columns do not match the frozen 50-column order")
    if any(name not in columns[:37] for name in CONTROL7_NAMES):
        raise ValueError("Control-7 names must resolve within the CPM feature columns")
    if (config['hidden_dim'] <= 0 or config['n_heads'] <= 0
            or config['hidden_dim'] % 2 or config['hidden_dim'] % config['n_heads']
            or config['n_layers'] < 1 or not 0 <= config['dropout'] < 1):
        raise ValueError("Invalid encoder dimensions or dropout")
    result = _make_model(condition, n_rois, config, columns, list(CONTROL7_NAMES))
    if revision == 'leaky_relu_v2_20261015':
        replace_activations(result[0], 0.01)
    return result


def load_checkpoint(folder, protocol_path, columns_path, *, device='cpu'):
    """Read the recorded revision, never guess it from state-dict tensor shapes.

    protocol_path must be the original complete protocol whose hash is recorded
    in complete.json, not a hand-written subset of its training configuration.
    Model-source fingerprints are checked against MODEL_SOURCE_SHA256. Missing
    revisions are accepted only for verified initial4 legacy metadata, never
    inferred from weight shapes. This does not verify checkpoint bytes or the
    historical training inputs against an external artifact manifest.
    """
    folder = Path(folder)
    metadata = json.loads((folder / 'complete.json').read_text())
    revision = _checkpoint_revision(metadata)
    raw = Path(protocol_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata.get('config_sha256'):
        raise ValueError("Protocol hash does not match the checkpoint record")
    config, columns = json.loads(raw), json.loads(Path(columns_path).read_text())
    task = metadata['task']
    result = make_model(task['condition'], task['n_rois'], config['training'], columns,
                        revision=revision)
    model = result[0]
    if revision == 'leaky_relu_v2_20261015':
        names = [name for name, module in model.named_modules()
                 if isinstance(module, torch.nn.LeakyReLU)]
        if names != metadata.get('replaced_modules'):
            raise ValueError("Activation replacement locations do not match")
    state = torch.load(folder / 'best_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return (model.to(device).eval(), *result[1:], metadata)

"""Approved scientific protocol and bounded task dispatch, never outcome-tuned."""
import re

PROTOCOL_ID = 'emofilm_clock_corrected_full420_v1_20261104'
INPUT_MANIFEST_SHA256 = '920a8c79e15647730be383b547f615ee25d7871d6b1f9e950bfbd4a607561e28'
INPUT_IDENTITY_SHA256 = '3b85fc5eb51dacf28c13b1761ca0ad31c69835e709df9ae8d938d17daf2d72e3'
TRAINING = dict(batch_size=128, epochs=50, lr=0.002, weight_decay=0.01,
                hidden_dim=256, n_layers=2, n_heads=8, dropout=0.3, patience=15)
CONTROL_NAMES = ['Urgency', 'PleasantSelf', 'Eyebrows', 'Frown', 'Attention', 'Oppose', 'Heartrate']
MAIN400 = ('full_cpm', 'without_feeling', 'appraisal_only', 'expression_only',
           'action_only', 'physiology_only', 'feeling_only', 'control7',
           'hierarchical_noskip', 'flat_skip', 'flat_noskip', 'emotion_only',
           'feeling4_skip', 'feeling4_noskip', 'feeling7_skip', 'feeling7_noskip')
MAIN421 = ('full_cpm', 'feeling4_skip', 'feeling4_noskip', 'feeling7_skip', 'feeling7_noskip')
COMPONENTS = ('appraisal', 'expression', 'action', 'feeling', 'physiology')


def validate_task(task):
    task = dict(task)
    task.setdefault('family', 'main')
    if task['family'] == 'component_routes':
        task['family'] = 'routes'
    if 'target' in task:
        if 'target_component' in task and task['target_component'] != task['target']:
            raise ValueError('Conflicting target aliases')
        task['target_component'] = task.pop('target')
    if 'route' in task:
        if task['route'] not in ('skip', 'noskip'):
            raise ValueError('route must be skip or noskip')
        use_skip = task.pop('route') == 'skip'
        if 'use_skip' in task and task['use_skip'] != use_skip:
            raise ValueError('Conflicting route aliases')
        task['use_skip'] = use_skip
    if type(task.get('seed')) is not int or task['seed'] not in (0, 1, 2, 3, 4, 5, 42, 123, 456, 789):
        raise ValueError('Seed must belong to the ten-initialization submission grid')
    if type(task.get('n_rois')) is not int or task['n_rois'] not in (400, 421):
        raise ValueError('n_rois must be 400 or 421; 420 denotes runs, not ROIs')
    if any(k in task for k in ('checkpoint', 'resume', 'weights', 'pretrained', 'training', 'epochs', 'lr')):
        raise ValueError('Weight loading, resume and task-level training overrides are forbidden')
    if 'protocol_id' in task and task['protocol_id'] != PROTOCOL_ID:
        raise ValueError('Task is not a full420 task')
    family, seed, nroi = task['family'], task['seed'], task['n_rois']
    if family == 'main':
        condition = task.get('condition')
        if condition not in (MAIN400 if nroi == 400 else MAIN421):
            raise ValueError('Task is outside the approved 21 main configurations')
        expected = f'roi{nroi}_{condition}_seed{seed}'
    elif family == 'routes':
        target = task.get('target_component')
        if target not in ('appraisal', 'expression', 'action', 'physiology') or type(task.get('use_skip')) is not bool:
            raise ValueError('Route needs an other-four target and a boolean use_skip')
        expected = f"roi{nroi}_{target}_{'skip' if task['use_skip'] else 'noskip'}_seed{seed}"
    elif family == 'target_excluded':
        target = task.get('target_component')
        if target not in COMPONENTS or nroi != 400:
            raise ValueError('Target-excluded protocol uses five targets and 400 ROIs only')
        expected = f'exclude_{target}_seed{seed}'
    else:
        raise ValueError('Unsupported neural training family: ' + str(family))
    if task.get('task_id') != expected:
        raise ValueError('Expected canonical task_id: ' + expected)
    return task


def validate_subject(subject):
    if not isinstance(subject, str) or re.fullmatch(r'sub-S[0-9]{2}', subject) is None:
        raise ValueError('Invalid subject identifier: ' + str(subject))
    return subject

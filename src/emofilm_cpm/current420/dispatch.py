"""Bounded scientific constructor dispatch; never dynamically imports user code."""
from .models import make_model
from .policy import validate_task


def make_task_model(task, cfg, columns, control_names):
    task = validate_task(task)
    if task['family'] == 'main':
        return make_model(task['condition'], task['n_rois'], cfg, columns, control_names)
    if task['family'] == 'routes':
        from .component_models import make_component_model
        model, criterion = make_component_model(task, cfg)
        return model, criterion, 'target', model.target_indices
    if task['family'] == 'target_excluded':
        from .component_model import TargetExcludedModel, ExcludedLoss
        model = TargetExcludedModel(task['target_component'], cfg, n_rois=400)
        return model, ExcludedLoss(model), 'components', model.predictor_indices
    raise ValueError('Unsupported family')

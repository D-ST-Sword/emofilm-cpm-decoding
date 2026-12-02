"""Aggregate complete 420-run score tables into a new output directory."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from itertools import product

from . import SEEDS, SUBJECTS
from .policy import MAIN400, MAIN421
from .verify import require, read_csv


def verified_csv(path, expected):
    path = Path(path)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Input SHA mismatch')
    return read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('main', 'routes', 'matched'), required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--contrasts', type=Path, help='Saved comparison definitions (main/routes)')
    parser.add_argument('--contrasts-sha256')
    args = parser.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite existing results')
    frame = verified_csv(args.scores, args.sha256)
    if args.family == 'matched':
        from .matched_statistics import aggregate
        outputs = aggregate(frame.to_dict('records'))
    else:
        from .model_statistics import model_summary, paired_contrasts
        conditions = ([(400, c) for c in MAIN400] + [(421, c) for c in MAIN421]
                      if args.family == 'main' else list(product((400, 421),
                      [c + '_' + r for c in ('appraisal', 'expression', 'action', 'physiology', 'feeling4', 'feeling7')
                       for r in ('skip', 'noskip')])))
        outputs = {k + '.csv': v for k, v in model_summary(frame, conditions=conditions,
                   seeds=SEEDS, subjects=SUBJECTS).items()}
        if args.contrasts:
            require(args.contrasts_sha256, 'A contrast-file SHA is required')
            contrasts = verified_csv(args.contrasts, args.contrasts_sha256)
            definitions = [dict(label=r.label, a=ast.literal_eval(r.a), b=ast.literal_eval(r.b),
                                metric=r.metric, family=None if args.family == 'main' else r.metric)
                           for r in contrasts.itertuples()]
            outputs['paired_comparisons.csv'] = paired_contrasts(outputs['subject_metrics.csv'], definitions,
                family_sizes={'mean_r': 12, 'unique_r': 12} if args.family == 'routes' else None)
    args.output.mkdir(parents=True, exist_ok=False)
    import pandas as pd
    for name, value in outputs.items():
        if name.endswith('.csv'):
            pd.DataFrame(value).to_csv(args.output / name, index=False)
        elif name.endswith('.json'):
            (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='COMPLETE', family=args.family, files=sorted(outputs))))


if __name__ == '__main__':
    main()

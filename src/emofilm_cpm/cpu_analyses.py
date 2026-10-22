"""Recompute spatial profiles, clustering and optional behavioral Ridge analyses."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .artifacts import checked_path, digest, new_output, verify_tree


def preflight(bundle):
    bundle = Path(bundle).resolve()
    if digest(bundle / 'config/protocol.json') != '80326eb2e6abc85ddb1d8912c3a3531d821ce2f880cddfe74c912f9ccd69c263':
        raise ValueError('Not the corrected main-analysis protocol')
    release = json.loads((bundle / 'manifests/release_sha256.json').read_text())
    runs = pd.read_csv(bundle / 'manifests/runs.csv')
    if (len(runs), runs.subject.nunique(), runs.film.nunique()) != (399, 30, 14):
        raise ValueError('Requires the corrected 399-run release')
    if runs.run_id.duplicated().any() or runs.data.duplicated().any():
        raise ValueError('Duplicate input run')
    folds = json.loads((bundle / 'manifests/folds.json').read_text())
    subjects = set(runs.subject)
    if len(folds) != 30 or {f['test'] for f in folds} != subjects:
        raise ValueError('Incomplete participant folds')
    for f in folds:
        rest = sorted(subjects - {f['test']})
        if f['train'] != rest[:-1] or f['validation'] != rest[-1]:
            raise ValueError('Noncanonical participant split')
    files = ['manifests/runs.csv', 'manifests/columns.json', 'manifests/folds.json',
             'sources/source414_metadata.json', 'sources/source421_metadata.json', 'config/protocol.json']
    files += runs.data.tolist()
    ratings = sorted((bundle / 'sources/ratings').glob('*.npz'))
    if {p.stem for p in ratings} != set(runs.film):
        raise ValueError('Rating films differ from run manifest')
    files += [p.relative_to(bundle).as_posix() for p in ratings]
    for name in files:
        path = checked_path(bundle, name)
        expected = release[name]
        if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('Input checksum mismatch: ' + name)
    return files


def run(bundle, output, *, refit_ridge=False):
    if sys.flags.optimize:
        raise ValueError('Run without -O; numerical invariants require enabled assertions')
    bundle = Path(bundle).resolve()
    if (bundle / 'artifacts.json').is_file():
        verify_tree(bundle)
    files = preflight(bundle)
    reference_names = {p.name for p in (bundle / 'results/cpu').iterdir() if p.is_file()}
    if len(reference_names) != 81:
        raise ValueError('Expected all 81 frozen CPU result files')
    ridge_names = {'ridge_subject_results.csv', 'ridge_feature_results.csv', 'ridge_summary.csv', 'ridge_stats.json'}
    expected_names = reference_names if refit_ridge else reference_names - ridge_names
    protected = files + ['manifests/release_sha256.json', 'reports/spatial_validation.json']
    protected += ['results/cpu/' + name for name in reference_names]
    before = {name: digest(checked_path(bundle, name)) for name in protected}
    output = new_output(output, bundle)
    staged = output / 'work'
    staged.mkdir()
    for name in files:
        target = staged / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(checked_path(bundle, name))
    from . import _cpu_kernel
    previous = sys.argv
    try:
        sys.argv = ['cpu_analyses', '--root', str(staged)]
        if not refit_ridge:
            sys.argv.append('--skip-ridge')
        _cpu_kernel.main()
    finally:
        sys.argv = previous
    # Input bytes are rechecked; analysis writes only under the new work directory.
    preflight(bundle)
    if any(digest(checked_path(bundle, name)) != sha for name, sha in before.items()):
        raise ValueError('Analysis input or reference changed during execution')
    found = {p.name for p in (staged / 'results/cpu').iterdir() if p.is_file()}
    if found != expected_names:
        raise ValueError('Generated CPU output set is incomplete or unexpected')
    comparisons = []
    for actual in sorted((staged / 'results/cpu').iterdir()):
        expected = bundle / 'results/cpu' / actual.name
        if not expected.is_file():
            raise ValueError('Missing frozen comparison file: ' + actual.name)
        if actual.suffix == '.npy':
            a, b = np.load(actual, allow_pickle=False), np.load(expected, allow_pickle=False)
            passed = a.shape == b.shape and np.allclose(a, b, atol=1e-10, rtol=1e-8, equal_nan=True)
        elif actual.suffix == '.csv':
            a, b = pd.read_csv(actual), pd.read_csv(expected)
            passed = a.shape == b.shape and list(a.columns) == list(b.columns)
            if passed:
                for c in a:
                    if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                        passed = passed and np.allclose(a[c], b[c], atol=1e-10, rtol=1e-8, equal_nan=True)
                    else:
                        passed = passed and a[c].fillna('').equals(b[c].fillna(''))
        else:
            a, b = json.loads(actual.read_text()), json.loads(expected.read_text())
            passed = compare_json(a, b)
        comparisons.append(dict(file=actual.name, passed=bool(passed)))
    actual_report = json.loads((staged / 'reports/spatial_validation.json').read_text())
    reference_report = json.loads((bundle / 'reports/spatial_validation.json').read_text())
    comparisons.append(dict(file='spatial_validation.json', passed=compare_json(actual_report, reference_report)))
    report = dict(status='PASS' if all(r['passed'] for r in comparisons) else 'DIFFERENCES',
                  neural_training=False, behavioral_ridge_refitted=refit_ridge,
                  runs=399, participants=30, films=14, comparisons=comparisons,
                  input_and_reference_hashes=before, inputs_unchanged=True)
    (output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def compare_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(compare_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(compare_json(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return bool(np.isclose(a, b, atol=1e-10, rtol=1e-8, equal_nan=True))
    return type(a) is type(b) and a == b


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--refit-ridge', action='store_true',
                    help='Recompute 150 behavioral Ridge regressions; never trains a neural network')
    args = ap.parse_args()
    report = run(args.bundle, args.output, refit_ridge=args.refit_ridge)
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ('comparisons', 'input_and_reference_hashes')}, indent=2))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())

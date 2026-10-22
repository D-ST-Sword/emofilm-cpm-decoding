"""Author-side export inventories for the prepared-input and residual packs."""
import argparse
import csv
import json
from pathlib import Path

from .artifacts import digest, new_output, relative_name


def file_record(path, name):
    path = Path(path).resolve()
    relative_name(name)
    return dict(path=name, source=str(path), bytes=path.stat().st_size, sha256=digest(path))


def prepared(bundle, output):
    bundle = Path(bundle).resolve()
    output = new_output(output, bundle)
    paths = []
    for folder in ['config', 'manifests', 'data/runs', 'data/windows',
                   'sources/ratings', 'sources/events', 'results/cpu']:
        paths += [p for p in (bundle / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    for name in ['sources/source414_metadata.json', 'sources/source421_metadata.json',
                 'sources/physio_clock_evidence.json',
                 'reports/spatial_validation.json']:
        p = bundle / name
        if p.is_file():
            paths.append(p)
    paths = sorted(set(paths))
    rows = [file_record(p, p.relative_to(bundle).as_posix()) for p in paths]
    report = dict(group='prepared', files=rows)
    (output / 'inventory.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def residual(source, bundle, output):
    source, bundle = Path(source).resolve(), Path(bundle).resolve()
    output = new_output(output, source, bundle)
    staging = output / 'metadata'
    staging.mkdir()
    original = json.loads((source / 'protocol.json').read_text())
    definitions = {k: original[k] for k in ['seeds', 'definitions', 'nonfeeling_indices', 'prediction_fields']}
    definitions_path = staging / 'definitions.json'
    definitions_path.write_text(json.dumps(definitions, indent=2) + '\n')
    rows = [file_record(source / 'inference_2026-10-22/protocol.json', 'protocol.json'),
            file_record(definitions_path, 'definitions.json'),
            file_record(bundle / 'manifests/runs.csv', 'runs.csv')]
    for name in ['per_item.csv', 'summary.csv']:
        rows.append(file_record(source / 'results/orthogonality_qc' / name, 'reference/' + name))
    with (source / 'results/full/input_inventory.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        inputs = list(reader)
    seen = set()
    for row in inputs:
        key = (row['subject'], row['seed'])
        if key in seen:
            raise ValueError('Duplicate subject-seed prediction input')
        seen.add(key)
        path = Path(row['path'])
        if digest(path) != row['sha256']:
            raise ValueError('Changed residual prediction input')
        name = f"predictions/seed{row['seed']}/{row['subject']}.npz"
        rows.append(file_record(path, name))
        row['path'] = name
    if len(inputs) != 300:
        raise ValueError('Expected all 300 residual prediction inputs')
    converted = staging / 'inputs.csv'
    with converted.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(inputs)
    rows.append(file_record(converted, 'inputs.csv'))
    report = dict(group='residual', files=rows)
    (output / 'inventory.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('group', choices=['prepared', 'residual'])
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--source', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.group == 'prepared':
        result = prepared(args.bundle, args.output)
    else:
        if args.source is None:
            ap.error('--source is required for residual exports')
        result = residual(args.source, args.bundle, args.output)
    print(json.dumps(dict(group=result['group'], files=len(result['files']),
                          bytes=sum(r['bytes'] for r in result['files']))))


if __name__ == '__main__':
    main()

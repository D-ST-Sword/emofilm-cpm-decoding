"""Versioned replay assets, separate from the source-code checkout."""
import argparse
import gzip
import hashlib
from importlib.resources import files as resource_files
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def relative_name(name):
    if not isinstance(name, str):
        raise ValueError('Expected a string asset path')
    p = PurePosixPath(name)
    if (not name or name == '.' or p.is_absolute()
            or '..' in p.parts or '\\' in name or str(p) != name):
        raise ValueError('Expected a normalized relative asset path')
    return p


def checked_path(root, name):
    relative_name(name)
    root = Path(root).resolve()
    path = root / name
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError('Asset path escapes its root')
    return path


def new_output(output, *inputs):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Output already exists; use a new directory')
    for source in inputs:
        source = Path(source).resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Input and output directories overlap')
    output.mkdir(parents=True)
    return output


def verify(root, records):
    seen = set()
    for row in records:
        name = row['path']
        if name in seen:
            raise ValueError('Duplicate artifact: ' + name)
        seen.add(name)
        p = checked_path(root, name)
        if not p.is_file() or p.stat().st_size != row['bytes'] or digest(p) != row['sha256']:
            raise ValueError('Artifact checksum mismatch: ' + name)
    return len(seen)


def published_groups():
    """Read the release registry shipped with both source and wheel installs."""
    try:
        record = json.loads(resource_files('emofilm_cpm').joinpath('input_packs.json').read_text())
        groups = record['groups']
        if record['version'] != 1 or not isinstance(groups, dict) or not groups:
            raise ValueError('Invalid release registry')
        for group, row in groups.items():
            relative_name(group)
            sha = row['manifest_sha256']
            if ('/' in group or not isinstance(sha, str) or len(sha) != 64
                    or any(c not in '0123456789abcdef' for c in sha)
                    or type(row['files']) is not int or row['files'] < 1
                    or type(row['uncompressed_bytes']) is not int or row['uncompressed_bytes'] < 0):
                raise ValueError('Invalid release registry entry')
        return groups
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError('Published input registry is unavailable or invalid') from exc


def read_manifest(root, *, manifest_path=None, manifest_sha256=None, group=None):
    """Authenticate a manifest against the installed release before using it."""
    root = Path(root).resolve()
    groups = published_groups()
    path = Path(manifest_path) if manifest_path is not None else root / 'artifacts.json'
    if not path.is_file():
        raise ValueError('Missing published input manifest')
    raw = path.read_bytes()
    record = json.loads(raw)
    if not isinstance(record, dict) or record.get('version') != 1 or not isinstance(record.get('files'), list):
        raise ValueError('Require a published version-1 artifact manifest')
    actual_group = record.get('group')
    if not isinstance(actual_group, str) or actual_group not in groups:
        raise ValueError('Unknown published input group')
    if group is not None and actual_group != group:
        raise ValueError('Input group differs from the required release group')
    expected = groups[actual_group]
    if manifest_sha256 is not None and manifest_sha256 != expected['manifest_sha256']:
        raise ValueError('Conflicting published artifact digest')
    if hashlib.sha256(raw).hexdigest() != expected['manifest_sha256']:
        raise ValueError('Artifact manifest differs from the published release')
    if (len(record['files']) != expected['files']
            or sum(row['bytes'] for row in record['files']) != expected['uncompressed_bytes']):
        raise ValueError('Artifact counts differ from the published release')
    return record


def verify_tree(root, *, manifest_path=None, manifest_sha256=None, group=None):
    path = Path(manifest_path) if manifest_path is not None else Path(root) / 'artifacts.json'
    candidate = json.loads(path.read_text()) if path.is_file() else None
    if isinstance(candidate, dict) and candidate.get('version') == 2:
        from .prepared_bundle import verify_regenerated
        return verify_regenerated(root, path, manifest_sha256=manifest_sha256, group=group)
    record = read_manifest(root, manifest_path=manifest_path,
                           manifest_sha256=manifest_sha256, group=group)
    verify(root, record['files'])
    return record


def unpack(archive, destination):
    """Extract only regular files and directories, without overwriting anything."""
    destination = Path(destination).resolve()
    with tarfile.open(archive, 'r:gz') as source:
        members = source.getmembers()
        seen = set()
        for member in members:
            p = checked_path(destination, member.name)
            if member.name in seen or not (member.isfile() or member.isdir()):
                raise ValueError('Duplicate or unsupported archive member')
            seen.add(member.name)
            if p.exists() and not (p.is_dir() and member.isdir()):
                raise FileExistsError('Archive would overwrite an existing file')
        for member in members:
            p = checked_path(destination, member.name)
            if member.isdir():
                p.mkdir(parents=True, exist_ok=True)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as inp, p.open('xb') as out:
                    shutil.copyfileobj(inp, out, 8 << 20)


def pack(inventory, output, group, max_bytes=1_500_000_000):
    """Author-side export from an explicit file allowlist; source files are read-only."""
    relative_name(group)
    if '/' in group:
        raise ValueError('Group must be a single directory name')
    inventory = json.loads(Path(inventory).read_text())
    rows = inventory['files']
    destinations = set()
    for row in rows:
        relative_name(row['path'])
        if row['path'] in destinations or row['path'] == 'artifacts.json':
            raise ValueError('Duplicate or reserved export path')
        destinations.add(row['path'])
        src = Path(row['source'])
        if not src.is_file() or src.stat().st_size != row['bytes'] or digest(src) != row['sha256']:
            raise ValueError('Source changed before export: ' + row['path'])
    output = Path(output).resolve()
    for row in rows:
        if Path(row['source']).resolve().is_relative_to(output):
            raise ValueError('Archive output overlaps its source files')
    if (output / (group + '-assets.json')).exists() or list(output.glob(group + '-*.tar.gz')):
        raise FileExistsError('This artifact group is already exported')
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(version=1, group=group, files=[{k: r[k] for k in ('path', 'bytes', 'sha256')} for r in rows])
    manifest_bytes = (json.dumps(metadata, indent=2) + '\n').encode()
    import io
    batches, batch, total = [], [], 0
    for row in sorted(rows, key=lambda r: r['path']):
        if batch and total + row['bytes'] > max_bytes:
            batches.append(batch)
            batch, total = [], 0
        batch.append(row)
        total += row['bytes']
    if batch:
        batches.append(batch)
    assets = []
    for number, batch in enumerate(batches, 1):
        dest = output / f'{group}-{number:03d}.tar.gz'
        with dest.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, compresslevel=1) as compressed:
            with tarfile.open(fileobj=compressed, mode='w|', format=tarfile.PAX_FORMAT) as archive:
                if number == 1:
                    info = tarfile.TarInfo(group + '/artifacts.json')
                    info.size = len(manifest_bytes)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(manifest_bytes))
                for row in batch:
                    info = tarfile.TarInfo(group + '/' + row['path'])
                    info.size, info.mode = row['bytes'], 0o644
                    with Path(row['source']).open('rb') as inp:
                        archive.addfile(info, inp)
        assets.append(dict(name=dest.name, bytes=dest.stat().st_size, sha256=digest(dest)))
        print(json.dumps(assets[-1]), flush=True)
    result = dict(files=len(rows), uncompressed_bytes=sum(r['bytes'] for r in rows), assets=assets,
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    for row in rows:
        if digest(row['source']) != row['sha256']:
            raise ValueError('Source changed while exporting: ' + row['path'])
    with (output / (group + '-assets.json')).open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    check = sub.add_parser('verify')
    check.add_argument('--root', type=Path, required=True)
    check.add_argument('--manifest-sha256')
    extract = sub.add_parser('unpack')
    extract.add_argument('--archive', type=Path, required=True)
    extract.add_argument('--destination', type=Path, required=True)
    export = sub.add_parser('pack')
    export.add_argument('--inventory', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--group', required=True)
    args = ap.parse_args()
    if args.command == 'verify':
        record = verify_tree(args.root, manifest_sha256=args.manifest_sha256)
        print(json.dumps(dict(status='PASS', files=len(record['files']))))
    elif args.command == 'unpack':
        unpack(args.archive, args.destination)
    else:
        pack(args.inventory, args.output, args.group)


if __name__ == '__main__':
    main()

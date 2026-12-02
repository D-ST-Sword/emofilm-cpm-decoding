"""Check the explicit Git-visible payload, hashes, and common disclosure risks."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess

MANIFEST = 'provenance/release_files.json'
SECRET_NAMES = (
    r'(?:[A-Za-z0-9]+[_-])*(?:password|passwd|pwd|token|secret|api[_-]?key|access[_-]?token|auth[_-]?token|'
    r'refresh[_-]?token|client[_-]?secret|secret[_-]?key|'
    r'aws[_-]?secret[_-]?access[_-]?key|aws[_-]?session[_-]?token)'
)
SECRET_PATTERNS = (
    r'gh[pousr]_[A-Za-z0-9_]{30,}',
    r'github_pat_[A-Za-z0-9_]{30,}',
    r'\b(?:AKIA|ASIA)[0-9A-Z]{16}\b',
    r'\bsk-[A-Za-z0-9_-]{20,}',
    r'\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}',
    r'\bxox[baprs]-[A-Za-z0-9-]{10,}',
    r'-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',
    rf'(?i)\b{SECRET_NAMES}[\x22\x27]?\s*[:=]\s*[\x22\x27][^\x22\x27\r\n]+[\x22\x27]',
    rf'(?im)^\s*(?:export\s+)?[\x22\x27]?{SECRET_NAMES}[\x22\x27]?\s*[:=]\s*'
    r'[A-Za-z0-9_+/][A-Za-z0-9_./+=:@%\-]{7,}(?=\s*(?:$|[#;,}]))',
    r'(?i)\bauthorization[\x22\x27]?\s*[:=]\s*[\x22\x27]?'
    r'(?:Bearer|Basic)[ \t]+[A-Za-z0-9._~+/-]{8,}={0,2}',
    r'(?i)\b(?:https?|postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://[^/\s:@]+:[^/\s@]+@',
    r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b',
    r'(?<![A-Za-z0-9_./\\:-])(?:file://)?'
    r'/(?:Users|Volumes|root|home|mnt|media|tmp|private|data|workspace|workspaces|srv|opt|var|dev/shm)/'
    r'[^\s\x22\x27<>|]+',
    r'(?i)(?<![A-Za-z0-9])[A-Z]:[\\/][^\s\x22\x27<>|]+',
    r'\\\\[A-Za-z0-9_.-]+\\[^\s\x22\x27<>|]+',
    r'connect\.[a-z0-9.]*seetacloud\.com',
)
ALLOWED_SUFFIXES = {'.py', '.md', '.csv', '.json', '.toml', '.yml', '.yaml', '.txt'}
REVIEWED_LARGE_FILES = {
    'reference/420/temporal/feature_metrics.csv':
        (5457182, '8538079dcd2b430e853f0ab762bd605d36b776eed6de6ac4a0a1a76c319582c2'),
}


def index_entries(root):
    command = ['git', '-C', str(root), 'ls-files', '--stage', '-z']
    result = subprocess.run(command, check=True, capture_output=True)
    entries = {}
    for record in result.stdout.split(b'\0'):
        if not record:
            continue
        metadata, raw_name = record.split(b'\t', 1)
        mode, object_id, stage = metadata.decode('ascii').split()
        name = raw_name.decode('utf-8')
        if stage != '0' or name in entries:
            raise ValueError('Unmerged index entry: ' + name)
        if mode not in ('100644', '100755'):
            raise ValueError('Unsupported Git index mode: ' + name)
        if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', object_id):
            raise ValueError('Invalid Git object identifier: ' + name)
        entries[name] = (mode, object_id)
    return entries


def payload(root):
    command = ['git', '-C', str(root), 'ls-files', '--cached', '--others', '--exclude-standard', '-z']
    result = subprocess.run(command, check=True, capture_output=True)
    return sorted(set(name.decode('utf-8') for name in result.stdout.split(b'\0') if name))


def inspect(root, *, staged=False):
    root = Path(root).resolve()
    files = payload(root)
    entries = index_entries(root)
    if staged and set(files) != set(entries):
        raise ValueError('Untracked release payload; stage the complete reviewed payload first')
    checked = {}
    source_manifest = None
    for name in files:
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError('Missing, linked, or escaping file: ' + name)
        if path.suffix not in ALLOWED_SUFFIXES and name not in ('.gitignore', '.gitattributes'):
            raise ValueError('Unexpected file type: ' + name)
        metadata = path.stat()
        reviewed = REVIEWED_LARGE_FILES.get(name)
        if metadata.st_size > 5_000_000 and (not reviewed or metadata.st_size != reviewed[0]):
            raise ValueError('Large file requires separate review: ' + name)
        data = path.read_bytes()
        if len(data) > 5_000_000 and (len(data), hashlib.sha256(data).hexdigest()) != reviewed:
            raise ValueError('Large file requires separate review: ' + name)
        if staged:
            mode, object_id = entries[name]
            worktree_mode = '100755' if metadata.st_mode & stat.S_IXUSR else '100644'
            if mode != worktree_mode:
                raise ValueError('Index/worktree mode mismatch: ' + name)
            # Hash raw bytes as a Git blob, without clean filters or index writes.
            algorithm = 'sha1' if len(object_id) == 40 else 'sha256'
            header = b'blob ' + str(len(data)).encode('ascii') + b'\0'
            if hashlib.new(algorithm, header + data).hexdigest() != object_id:
                raise ValueError('Index/worktree content mismatch: ' + name)
        content = data.decode('utf-8')
        for pattern in SECRET_PATTERNS:
            if re.search(pattern, content):
                # Do not echo the matched value into logs.
                raise ValueError('Potential private content requires review: ' + name)
        checked[name] = dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        if name == 'provenance/sources.json':
            source_manifest = json.loads(content)
    if source_manifest is None:
        raise ValueError('Missing source manifest in release payload')
    documented_registry = json.loads((root / 'provenance/input_packs.json').read_text())
    installed_registry = json.loads((root / 'src/emofilm_cpm/input_packs.json').read_text())
    if installed_registry != documented_registry:
        raise ValueError('Packaged input registry differs from the documented release')
    for row in source_manifest['files']:
        if row['path'] not in checked or checked[row['path']]['sha256'] != row['sha256']:
            raise ValueError('Frozen source/reference hash mismatch: ' + row['path'])
    return [checked[name] for name in files if name != MANIFEST]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--write-manifest', action='store_true')
    parser.add_argument('--refresh', action='store_true', help='Explicitly reseal after reviewed changes')
    parser.add_argument('--staged', action='store_true',
                        help='Require a fully indexed payload identical to the working tree')
    args = parser.parse_args()
    if args.staged and (args.write_manifest or args.refresh):
        parser.error('--staged checks an existing seal; write or refresh it before staging')
    rows = inspect(args.root, staged=args.staged)
    path = args.root / MANIFEST
    if args.write_manifest:
        if path.exists() and not args.refresh:
            raise FileExistsError('Refusing to replace an existing seal without --refresh')
        path.write_text(json.dumps({'version': 1, 'files': rows}, indent=2) + '\n')
    else:
        if json.loads(path.read_text())['files'] != rows:
            raise ValueError('Release inventory or checksum mismatch')
    print(json.dumps(dict(status='PASS', files=len(rows), staged=args.staged,
                         scope='Payload inventory, source hashes, bounded private-content scan')))


if __name__ == '__main__':
    main()

"""Durable files and completion-last publication on one filesystem."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    atomic_write(path, lambda stream: stream.write(data))


def atomic_weights(state, path):
    import torch
    atomic_write(path, lambda stream: torch.save(state, stream))


def inventory(folder, names):
    return {name: {'sha256': sha256(folder / name), 'size_bytes': (folder / name).stat().st_size}
            for name in names}


def verify_files(folder, files):
    for name, row in files.items():
        if Path(name).name != name or not name or name in ('.', '..'):
            raise ValueError('Artifact filename is not a basename')
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing or linked artifact: ' + str(path))
        if path.stat().st_size != row['size_bytes'] or sha256(path) != row['sha256']:
            raise ValueError('Artifact integrity failure: ' + str(path))

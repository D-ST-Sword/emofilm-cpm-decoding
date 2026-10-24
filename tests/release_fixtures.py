"""Small input packs registered only inside mocked test release registries."""
import json
from pathlib import Path

from emofilm_cpm.artifacts import digest


def publish_fixture(root, group):
    root = Path(root)
    rows = [dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=digest(p))
            for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'artifacts.json']
    path = root / 'artifacts.json'
    path.write_text(json.dumps(dict(version=1, group=group, files=rows)))
    return {group: dict(files=len(rows), uncompressed_bytes=sum(r['bytes'] for r in rows),
                        manifest_sha256=digest(path))}

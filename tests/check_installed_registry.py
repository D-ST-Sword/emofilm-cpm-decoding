"""Check an isolated wheel install without importing the source checkout."""
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile


def main():
    target, documented = (Path(value).resolve() for value in sys.argv[1:])
    sys.path.insert(0, str(target))
    from emofilm_cpm import __version__, artifacts, prepared_bundle, upstream
    from emofilm_cpm.current420 import SEEDS
    from emofilm_cpm.current420.run import task_grid

    assert Path(artifacts.__file__).resolve().is_relative_to(target)
    assert __version__ == importlib.metadata.version('emofilm-cpm-decoding')
    assert artifacts.published_groups() == json.loads(documented.read_text())['groups']
    assert Path(upstream.__file__).resolve().is_relative_to(target)
    assert Path(prepared_bundle.__file__).resolve().is_relative_to(target)
    assert len(upstream.registry()['runs']) == 399
    assert SEEDS == (0, 1, 2, 3, 4, 5, 42, 123, 456, 789)
    assert len(task_grid()) == 420
    resources = target / 'emofilm_cpm/current420'
    for name in ('approved_columns.json', 'matched_protocol.json', 'source_provenance.json'):
        assert json.loads((resources / name).read_text())
    assert json.loads((resources / 'matched_protocol.json').read_text())['source_seeds'] == list(SEEDS)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'x').write_text('synthetic')
        manifest = root / 'artifacts.json'
        manifest.write_text(json.dumps(dict(version=1, group='main', files=[
            dict(path='x', bytes=9, sha256=artifacts.digest(root / 'x'))])))
        try:
            artifacts.verify_tree(root, manifest_sha256=artifacts.digest(manifest))
        except ValueError:
            pass
        else:
            raise AssertionError('Installed package accepted an unregistered manifest')
    resource = target / 'emofilm_cpm/input_packs.json'
    content = resource.read_bytes()
    resource.unlink()
    try:
        try:
            artifacts.published_groups()
        except ValueError:
            pass
        else:
            raise AssertionError('Missing installed registry did not stop validation')
    finally:
        resource.write_bytes(content)
    print('PASS: installed 420-run task grid, resources, legacy registry and fail-closed validation')


if __name__ == '__main__':
    main()

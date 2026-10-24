import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from emofilm_cpm.artifacts import checked_path, digest, new_output, pack, relative_name, unpack, verify, verify_tree
from emofilm_cpm.cpu_analyses import compare_json
from release_fixtures import publish_fixture


class ArtifactTests(unittest.TestCase):
    def test_paths(self):
        for name in ['', '.', '../a', '/a', 'a/../b', 'a//b', 'a\\b']:
            with self.assertRaises(ValueError):
                relative_name(name)
        self.assertEqual(str(relative_name('data/a.npy')), 'data/a.npy')

    def test_output_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / 'source'
            source.mkdir()
            for target in [source, source / 'new', base]:
                with self.assertRaises((FileExistsError, ValueError)):
                    new_output(target, source)

    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / 'root'
            root.mkdir()
            (root / 'link').symlink_to(base)
            with self.assertRaises(ValueError):
                checked_path(root, 'link/outside')

    def test_manifest_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'data.txt'
            path.write_text('verified')
            row = dict(path=path.name, bytes=path.stat().st_size, sha256=digest(path))
            self.assertEqual(verify(root, [row]), 1)
            with self.assertRaises(ValueError):
                verify(root, [row, row])
            path.write_text('modified')
            with self.assertRaises(ValueError):
                verify(root, [row])

    def test_trusted_manifest_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'x').write_text('one')
            manifest = root / 'artifacts.json'
            row = dict(path='x', bytes=3, sha256=digest(root / 'x'))
            manifest.write_text(json.dumps(dict(version=1, group='test', files=[row])))
            trusted = digest(manifest)
            registry = {'test': dict(files=1, uncompressed_bytes=3, manifest_sha256=trusted)}
            with patch('emofilm_cpm.artifacts.published_groups', return_value=registry):
                verify_tree(root, manifest_sha256=trusted)
                (root / 'x').write_text('two')
                row['sha256'] = digest(root / 'x')
                manifest.write_text(json.dumps(dict(version=1, group='test', files=[row])))
                with self.assertRaises(ValueError):
                    verify_tree(root, manifest_sha256=trusted)
                with self.assertRaises(ValueError):
                    verify_tree(root, manifest_sha256=digest(manifest))

    def test_pack_extract_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source.csv'
            source.write_text('x,y\n1,2\n')
            inventory = root / 'inventory.json'
            inventory.write_text(json.dumps(dict(files=[dict(source=str(source), path='nested/data.csv',
                bytes=source.stat().st_size, sha256=digest(source))])))
            report = pack(inventory, root / 'archives', 'test')
            target = root / 'extracted'
            target.mkdir()
            unpack(root / 'archives' / report['assets'][0]['name'], target)
            registry = {'test': {k: report[k] for k in ('files', 'uncompressed_bytes', 'manifest_sha256')}}
            with patch('emofilm_cpm.artifacts.published_groups', return_value=registry):
                verify_tree(target / 'test', manifest_sha256=report['manifest_sha256'])
            self.assertEqual(digest(target / 'test/artifacts.json'), report['manifest_sha256'])
            with self.assertRaises(FileExistsError):
                pack(inventory, root / 'archives', 'test')
            with self.assertRaises(FileExistsError):
                unpack(root / 'archives' / report['assets'][0]['name'], target)

    def test_reject_tar_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / 'bad.tar.gz'
            with tarfile.open(archive, 'w:gz') as out:
                item = tarfile.TarInfo('escape')
                item.type, item.linkname = tarfile.SYMTYPE, '../outside'
                out.addfile(item)
            with self.assertRaises(ValueError):
                unpack(archive, root / 'output')

    def test_json_comparison(self):
        self.assertTrue(compare_json({'r': [0.3]}, {'r': [0.3 + 1e-12]}))
        self.assertFalse(compare_json({'r': [0.3]}, {'r': [0.4]}))
        self.assertFalse(compare_json({'r': [0.3]}, {'x': [0.3]}))


if __name__ == '__main__':
    unittest.main()

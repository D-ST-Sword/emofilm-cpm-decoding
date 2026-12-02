import hashlib
import io
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from emofilm_cpm import release_check
from emofilm_cpm.release_check import inspect, main


class ReleaseTests(unittest.TestCase):
    def fixture(self, root, text='safe text'):
        (root / 'provenance').mkdir()
        (root / 'fixture.txt').write_text(text)
        record = dict(path='fixture.txt', sha256=hashlib.sha256(text.encode()).hexdigest())
        (root / 'provenance/sources.json').write_text(json.dumps({'files': [record]}))
        (root / 'src/emofilm_cpm').mkdir(parents=True)
        registry = json.dumps({'version': 1, 'groups': {}})
        (root / 'provenance/input_packs.json').write_text(registry)
        (root / 'src/emofilm_cpm/input_packs.json').write_text(registry)
        index = {}

        def git(command, **kwargs):
            self.assertEqual(command[:3], ['git', '-C', str(root.resolve())])
            self.assertEqual(kwargs, dict(check=True, capture_output=True))
            if command[3:] == ['ls-files', '--stage', '-z']:
                records = [f'{mode} {oid} {stage}\t{name}\0'.encode()
                           for name, (mode, oid, stage) in sorted(index.items())]
            else:
                self.assertEqual(command[3:],
                                 ['ls-files', '--cached', '--others', '--exclude-standard', '-z'])
                files = {p.relative_to(root).as_posix() for p in root.rglob('*')
                         if p.is_file() or p.is_symlink()}
                records = [(name + '\0').encode() for name in sorted(files | set(index))]
            return subprocess.CompletedProcess(command, 0, stdout=b''.join(records))

        mock = patch.object(release_check.subprocess, 'run', side_effect=git)
        mock.start()
        self.addCleanup(mock.stop)
        return index

    def snapshot_index(self, root, index, algorithm='sha1'):
        for path in root.rglob('*'):
            if path.is_file():
                data = path.read_bytes()
                blob = b'blob ' + str(len(data)).encode() + b'\0' + data
                mode = '100755' if path.stat().st_mode & stat.S_IXUSR else '100644'
                index[path.relative_to(root).as_posix()] = (
                    mode, hashlib.new(algorithm, blob).hexdigest(), '0')

    def cli(self, root, *args):
        with patch.object(sys, 'argv', ['release_check', '--root', str(root), *args]), \
                patch('sys.stdout', new_callable=io.StringIO) as output:
            main()
        return json.loads(output.getvalue())

    def test_frozen_source_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            self.assertEqual(len(inspect(root)), 4)
            (root / 'fixture.txt').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                inspect(root)

    def test_private_path_rejected_without_echoing_content(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            value = '/' + 'Users' + '/' + 'private/path'
            self.fixture(root, value)
            with self.assertRaisesRegex(ValueError, 'Potential private content') as raised:
                inspect(root)
            self.assertNotIn(value, str(raised.exception))

    def test_large_file_exception_requires_exact_size_hash_and_path(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            data = b'x' * 5_000_001
            path = root / 'reviewed.csv'
            path.write_bytes(data)
            reviewed = {'reviewed.csv': (len(data), hashlib.sha256(data).hexdigest())}
            with self.assertRaisesRegex(ValueError, 'Large file'):
                inspect(root)
            with patch.object(release_check, 'REVIEWED_LARGE_FILES', reviewed):
                self.assertEqual(len(inspect(root)), 5)
                path.write_bytes(b'y' + data[1:])
                with self.assertRaisesRegex(ValueError, 'Large file'):
                    inspect(root)
                path.write_bytes(data + b'x')
                with self.assertRaisesRegex(ValueError, 'Large file'):
                    inspect(root)
                path.unlink()
                (root / 'unreviewed.csv').write_bytes(data)
                with self.assertRaisesRegex(ValueError, 'Large file'):
                    inspect(root)

    def test_binary_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            (root / 'unsafe.bin').write_bytes(b'123')
            with self.assertRaisesRegex(ValueError, 'Unexpected file type'):
                inspect(root)
            (root / 'unsafe.bin').unlink()
            (root / 'link.txt').symlink_to(root / 'fixture.txt')
            with self.assertRaisesRegex(ValueError, 'linked'):
                inspect(root)

    def test_pre_stage_seal_then_staged_verification(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = self.fixture(root)
            self.assertFalse(self.cli(root, '--write-manifest')['staged'])
            self.assertEqual(self.cli(root)['status'], 'PASS')
            with self.assertRaisesRegex(ValueError, 'Untracked release payload'):
                inspect(root, staged=True)
            self.snapshot_index(root, index)
            before = (root / release_check.MANIFEST).read_bytes()
            result = self.cli(root, '--staged')
            self.assertTrue(result['staged'])
            self.assertEqual(result['status'], 'PASS')
            self.assertEqual((root / release_check.MANIFEST).read_bytes(), before)

    def test_staged_cannot_write_or_refresh_seal(self):
        for flag in ('--write-manifest', '--refresh'):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                with patch.object(sys, 'argv', ['release_check', '--root', str(root),
                                               '--staged', flag]), \
                        patch('sys.stderr', new_callable=io.StringIO), \
                        self.assertRaises(SystemExit) as raised:
                    main()
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(list(root.iterdir()), [])

    def test_staged_secret_cannot_hide_behind_sanitized_worktree(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            value = 'api' + '_key = "' + 'synthetic-only-value' + '"'
            index = self.fixture(root, value)
            self.snapshot_index(root, index)
            (root / 'fixture.txt').write_text('safe text')
            record = dict(path='fixture.txt', sha256=hashlib.sha256(b'safe text').hexdigest())
            (root / 'provenance/sources.json').write_text(json.dumps({'files': [record]}))
            self.assertEqual(len(inspect(root)), 4)
            with self.assertRaisesRegex(ValueError, 'Index/worktree content mismatch') as raised:
                inspect(root, staged=True)
            self.assertNotIn(value, str(raised.exception))

    def test_untracked_payload_rejected_only_when_staged(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = self.fixture(root)
            self.snapshot_index(root, index)
            (root / 'new.txt').write_text('review me')
            self.assertEqual(len(inspect(root)), 5)
            with self.assertRaisesRegex(ValueError, 'Untracked release payload'):
                inspect(root, staged=True)

    def test_missing_indexed_file_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = self.fixture(root)
            self.snapshot_index(root, index)
            (root / 'fixture.txt').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing, linked, or escaping'):
                inspect(root, staged=True)

    def test_unsafe_index_modes_rejected_even_if_worktree_is_regular(self):
        for mode in ('120000', '160000'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                index = self.fixture(root)
                self.snapshot_index(root, index)
                _, oid, stage = index['fixture.txt']
                index['fixture.txt'] = (mode, oid, stage)
                for staged in (False, True):
                    with self.assertRaisesRegex(ValueError, 'Unsupported Git index mode'):
                        inspect(root, staged=staged)

    def test_unmerged_index_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = self.fixture(root)
            self.snapshot_index(root, index)
            mode, oid, _ = index['fixture.txt']
            index['fixture.txt'] = (mode, oid, '1')
            with self.assertRaisesRegex(ValueError, 'Unmerged index entry'):
                inspect(root, staged=True)

    def test_index_executable_mode_must_match(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = self.fixture(root)
            self.snapshot_index(root, index)
            path = root / 'fixture.txt'
            path.chmod(path.stat().st_mode ^ stat.S_IXUSR)
            with self.assertRaisesRegex(ValueError, 'Index/worktree mode mismatch'):
                inspect(root, staged=True)
            self.snapshot_index(root, index)
            self.assertEqual(len(inspect(root, staged=True)), 4)

    def test_both_git_object_formats_supported(self):
        for algorithm in ('sha1', 'sha256'):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                index = self.fixture(root)
                self.snapshot_index(root, index, algorithm)
                self.assertEqual(len(inspect(root, staged=True)), 4)

    def test_packaged_registry_must_match_documented_registry(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            (root / 'src/emofilm_cpm/input_packs.json').write_text(
                json.dumps({'version': 2, 'groups': {}}))
            with self.assertRaisesRegex(ValueError, 'registry'):
                inspect(root)

    def test_missing_packaged_registry_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            (root / 'src/emofilm_cpm/input_packs.json').unlink()
            with self.assertRaises(FileNotFoundError):
                inspect(root)

    def test_staged_private_bytes_rejected_when_worktree_matches(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            value = 'contact' + '@' + 'example.invalid'
            index = self.fixture(root, value)
            self.snapshot_index(root, index)
            with self.assertRaisesRegex(ValueError, 'Potential private content') as raised:
                inspect(root, staged=True)
            self.assertNotIn(value, str(raised.exception))

    def test_common_disclosures_rejected_without_echo(self):
        examples = {
            'email': 'contact' + '@' + 'example.invalid',
            'mount': '/' + 'mnt' + '/' + 'private/example.csv',
            'file_uri': 'file' + '://' + '/' + 'mnt' + '/' + 'example.csv',
            'windows': 'C' + ':' + '\\' + 'private' + '\\' + 'example.csv',
            'windows_forward': 'C' + ':' + '/' + 'private/example.csv',
            'windows_json': 'C' + ':' + '\\' * 2 + 'private' + '\\' * 2 + 'example.csv',
            'unc': '\\' * 2 + 'example.invalid' + '\\' + 'share' + '\\' + 'example.csv',
            'short_quoted': 'pass' + 'word = "' + 'fake' + '"',
            'json_key': json.dumps({'api' + '_key': 'synthetic-only-value'}),
            'prefixed_key': 'OPENAI_' + 'API_KEY = "' + 'synthetic-only-value' + '"',
            'yaml_key': 'client' + '_secret: ' + 'synthetic-only-value',
            'environment': 'export AWS_' + 'SECRET_ACCESS_KEY=' + 'synthetic-only-value',
            'bearer': 'Authorization' + ': Bearer ' + 'synthetic-only-value',
            'basic': 'Authorization' + ': Basic ' + 'synthetic-only-value',
            'url': 'https' + '://' + 'example-user' + ':' + 'fake-value' + '@localhost/',
            'github': 'gh' + 'p_' + 'X' * 36,
            'github_pat': 'github' + '_pat_' + 'X' * 40,
            'aws_temporary': 'AS' + 'IA' + 'X' * 16,
            'openai': 'sk' + '-proj-' + 'X' * 40,
            'anthropic': 'sk' + '-ant-api03-' + 'X' * 40,
            'slack': 'xox' + 'b-' + 'X' * 24,
            'stripe': 'sk' + '_live_' + 'X' * 24,
            'encrypted_key': '-----BEGIN ' + 'ENCRYPTED ' + 'PRIVATE KEY-----',
        }
        for label, value in examples.items():
            with self.subTest(kind=label), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                self.fixture(root, value)
                with self.assertRaisesRegex(ValueError, 'Potential private content') as raised:
                    inspect(root)
                self.assertNotIn(value, str(raised.exception))

    def test_scanner_and_tests_do_not_trigger_their_own_patterns(self):
        for path in (Path(release_check.__file__), Path(__file__)):
            content = path.read_text()
            for pattern in release_check.SECRET_PATTERNS:
                with self.subTest(file=path.name, pattern=pattern):
                    self.assertIsNone(re.search(pattern, content))

    def test_relative_paths_and_dynamic_credentials_are_not_literals(self):
        examples = [
            'cloud_bundle/' + 'data/windows/example.csv',
            'https' + '://example.invalid/' + 'mnt/example.csv',
            'api' + '_key = os.environ["EXAMPLE_KEY"]',
        ]
        for value in examples:
            self.assertFalse(any(re.search(pattern, value)
                                 for pattern in release_check.SECRET_PATTERNS))


if __name__ == '__main__':
    unittest.main()

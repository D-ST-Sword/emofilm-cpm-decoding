"""Published input binding, including failure before any scientific computation."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from emofilm_cpm import artifacts, cpu_analyses, physiology_analysis, replay_main
from release_fixtures import publish_fixture

ROOT = Path(__file__).resolve().parents[1]


class PublishedInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / 'input'
        self.inputs.mkdir()
        (self.inputs / 'weights.pt').write_bytes(b'synthetic weights')
        self.registry = publish_fixture(self.inputs, 'main')

    def test_packaged_registry_matches_documented_registry(self):
        documented = json.loads((ROOT / 'provenance/input_packs.json').read_text())
        self.assertEqual(artifacts.published_groups(), documented['groups'])

    def test_missing_and_malformed_registry_fail_closed(self):
        with patch('emofilm_cpm.artifacts.resource_files') as resource:
            reader = resource.return_value.joinpath.return_value.read_text
            reader.side_effect = FileNotFoundError()
            with self.assertRaisesRegex(ValueError, 'registry'):
                artifacts.verify_tree(self.inputs)
            reader.side_effect = None
            for raw in ('not json', '{}', '[]', '{"version": 1, "groups": {}}',
                        '{"version": 1, "groups": {"main": {}}}'):
                reader.return_value = raw
                with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, 'registry'):
                    artifacts.verify_tree(self.inputs)

    def test_unknown_group_cannot_be_authorized_by_caller(self):
        publish_fixture(self.inputs, 'unregistered')
        with self.assertRaisesRegex(ValueError, 'Unknown published'):
            artifacts.verify_tree(self.inputs, manifest_sha256=artifacts.digest(self.inputs / 'artifacts.json'))

    def test_missing_manifest_rejected(self):
        (self.inputs / 'artifacts.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing published'):
            artifacts.verify_tree(self.inputs)

    def test_moved_pack_and_renamed_manifest_are_supported(self):
        moved = self.root / 'moved'
        shutil.copytree(self.inputs, moved)
        custom = self.root / 'published-copy.json'
        shutil.copyfile(moved / 'artifacts.json', custom)
        with patch('emofilm_cpm.artifacts.published_groups', return_value=self.registry):
            artifacts.verify_tree(moved, group='main')
            pack = replay_main.ArtifactPack(moved, custom, stage='main')
            self.assertIn('weights.pt', pack.data['files'])
            with self.assertRaisesRegex(ValueError, 'group'):
                replay_main.ArtifactPack(moved, custom, stage='routes')

    def test_self_authored_inventory_cannot_replace_published_manifest(self):
        custom = self.root / 'custom.json'
        with patch('emofilm_cpm.artifacts.published_groups', return_value=self.registry):
            (self.inputs / 'weights.pt').write_bytes(b'other weights')
            publish_fixture(self.inputs, 'main')
            shutil.copyfile(self.inputs / 'artifacts.json', custom)
            with self.assertRaisesRegex(ValueError, 'published release'):
                replay_main.ArtifactPack(self.inputs, custom, stage='main')
            with self.assertRaisesRegex(ValueError, 'Conflicting published'):
                replay_main.ArtifactPack(self.inputs, custom, artifacts.digest(custom), stage='main')

    def test_dictionary_inventory_not_accepted_as_a_release(self):
        custom = self.root / 'inventory.json'
        custom.write_text(json.dumps(dict(schema_version=1, stage='main', files={})))
        with self.assertRaisesRegex(ValueError, 'published version-1'):
            replay_main.ArtifactPack(self.inputs, custom, artifacts.digest(custom), stage='main')

    def test_changed_or_missing_weights_fail_before_loading(self):
        with patch('emofilm_cpm.artifacts.published_groups', return_value=self.registry), \
                patch('emofilm_cpm.models.load_checkpoint') as loader:
            (self.inputs / 'weights.pt').write_bytes(b'changed weights')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                replay_main.ArtifactPack(self.inputs, stage='main')
            (self.inputs / 'weights.pt').unlink()
            with self.assertRaisesRegex(ValueError, 'checksum'):
                replay_main.ArtifactPack(self.inputs, stage='main')
            loader.assert_not_called()

    def test_duplicate_and_escaping_entries_rejected(self):
        for name in ('duplicate', 'escape'):
            record = dict(version=1, group='main', files=[dict(path='../outside', bytes=1, sha256='a'*64)])
            if name == 'duplicate':
                (self.inputs / 'x').write_text('x')
                entry = dict(path='x', bytes=1, sha256=artifacts.digest(self.inputs / 'x'))
                record['files'] = [entry, entry]
            manifest = self.inputs / 'artifacts.json'
            manifest.write_text(json.dumps(record))
            registry = {'main': dict(files=len(record['files']), uncompressed_bytes=len(record['files']),
                                    manifest_sha256=artifacts.digest(manifest))}
            with patch('emofilm_cpm.artifacts.published_groups', return_value=registry):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    artifacts.verify_tree(self.inputs)

    def test_cpu_rejects_missing_release_before_analysis_or_output(self):
        output = self.root / 'output'
        (self.inputs / 'artifacts.json').unlink()
        with patch('emofilm_cpm._cpu_kernel.main') as compute:
            with self.assertRaisesRegex(ValueError, 'Missing published'):
                cpu_analyses.run(self.inputs, output)
            compute.assert_not_called()
        self.assertFalse(output.exists())

    def test_decoder_bundle_requires_published_prepared_group(self):
        with patch('emofilm_cpm.artifacts.published_groups', return_value=self.registry), \
                patch('numpy.load') as load:
            with self.assertRaisesRegex(ValueError, 'group'):
                replay_main.bundle_context(self.inputs)
            load.assert_not_called()

    def test_physiology_checks_both_groups_before_arrays_or_output(self):
        physiology = self.root / 'physiology'
        physiology.mkdir()
        (physiology / 'x').write_text('x')
        registry = publish_fixture(self.inputs, 'prepared')
        registry.update(publish_fixture(physiology, 'physiology'))
        output = self.root / 'output'
        with patch('emofilm_cpm.artifacts.published_groups', return_value=registry), \
                patch('numpy.load') as load, patch.object(physiology_analysis, 'execute') as compute:
            for invalid in (self.inputs, physiology):
                manifest = invalid / 'artifacts.json'
                original = manifest.read_bytes()
                manifest.unlink()
                with self.subTest(group=invalid.name), self.assertRaisesRegex(ValueError, 'Missing published'):
                    physiology_analysis.preflight(self.inputs, physiology, output)
                manifest.write_bytes(original)
            load.assert_not_called()
            compute.assert_not_called()
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()

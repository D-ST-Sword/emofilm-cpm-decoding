"""Downstream bindings exercised through the real regenerated-pack verifier."""
import json
from types import SimpleNamespace
import unittest

import numpy as np

from emofilm_cpm import _reconstruction_io as io
from emofilm_cpm import prepared_bundle as bridge
from emofilm_cpm import reconstruction_encoders as encoders
from emofilm_cpm import replay_matched as matched
from test_prepared_bundle import PreparedFixture, read_run, resign, save_run, write_windows


class DownstreamPreparedTests(PreparedFixture):
    def cache_inventory(self, root):
        sources = io.Sources({'bundle': root})
        release = sources.read('bundle', bridge.RELEASE)
        hashes = {name + '.npy': release['data/windows/' + name + '.npy']['sha256']
                  for name in ('fmri421', 'targets', 'run_index', 'start_tr')}
        for name, expected in hashes.items():
            sources.add('bundle', 'data/windows/' + name, expected)
        return sources, hashes

    def test_reconstruction_uses_authenticated_current_files_and_original_training_release(self):
        self.rebuild()
        self.assemble()
        sources, current = self.cache_inventory(self.output)
        original = json.loads((self.prepared / bridge.RELEASE).read_text())
        self.assertEqual(bridge.training_release(*sources.verified_manifests['bundle']), original)
        historical = {name: original['data/windows/' + name]['sha256'] for name in current}
        self.assertNotEqual(current['fmri421.npy'], historical['fmri421.npy'])
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            sources.add('bundle', 'data/windows/fmri421.npy', historical['fmri421.npy'])
        plan = SimpleNamespace(pre={'input_cache_sha256': historical}, input_cache_sha256=current)
        encoders.validate_pilot_inventory(sources.inventory(), sources, plan, [])
        self.assertEqual(sources.changed(), [])

    def test_frozen_pilot_inventory_cannot_be_reused_for_regenerated_input(self):
        old, historical = self.cache_inventory(self.prepared)
        inventory = old.inventory()
        self.rebuild()
        self.assemble()
        sources, current = self.cache_inventory(self.output)
        plan = SimpleNamespace(pre={'input_cache_sha256': historical}, input_cache_sha256=current)
        with self.assertRaisesRegex(ValueError, 'Pilot source hash differs'):
            encoders.validate_pilot_inventory(inventory, sources, plan, [])

    def test_reconstruction_rejects_self_resigned_stale_window_values(self):
        self.rebuild()
        self.assemble()
        name = 'data/windows/fmri421.npy'
        (self.output / name).write_bytes((self.prepared / name).read_bytes())
        resign(self.output)
        with self.assertRaisesRegex(ValueError, 'Window/run mismatch'):
            io.Sources({'bundle': self.output})

    def test_matched_returns_regenerated_subcortical_windows_after_verification(self):
        fields = read_run(self.upstream, self.run_name)
        fields['fmri'][6, 400] += np.float32(5e-6)
        save_run(self.upstream, self.run_name, fields)
        write_windows(self.upstream, self.spec)
        self.assemble()
        sources, current = self.cache_inventory(self.output)
        arrays = {name: np.load(sources.add('bundle', 'data/windows/' + name + '.npy',
                                          current[name + '.npy']), allow_pickle=False)
                  for name in ('fmri421', 'targets')}
        ids = np.arange(self.n_windows)
        cached = dict(window_ids=ids, y=arrays['targets'][:, :, 25:32],
                      S=np.load(self.prepared / 'data/windows/fmri421.npy')[:, :, 400:421])
        with self.assertRaisesRegex(ValueError, 'Cached features/labels/IDs mismatch'):
            matched.current_subcortical(cached, arrays, ids)
        s = matched.current_subcortical(cached, arrays, ids,
                                        regenerated=sources.verified_manifests['bundle'][1]['version'] == 2)
        np.testing.assert_array_equal(s, arrays['fmri421'][:, :, 400:421])
        self.assertNotEqual(s[0, 0, 0], cached['S'][0, 0, 0])


if __name__ == '__main__':
    unittest.main()

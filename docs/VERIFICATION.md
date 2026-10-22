# Verification record

First code batch, 22 October 2026. This record covers the released numerical
core and frozen score-table verification, not a repeat of GPU training or raw
MRI preprocessing.

## Executed checks

- 74 tests passed locally with Python 3.9, NumPy 1.26.2, SciPy 1.13.1 and
  PyTorch 2.8.0. The CI workflow installs the separately pinned verification
  dependencies under Python 3.11 on Linux.
- Forward/backward execution covers 16 model conditions, both ROI input sizes,
  and both recorded activation revisions, using synthetic inputs.
- Checkpoint round trips cover both revisions. Negative tests cover target
  permutations, source fingerprints, protocol hashes, contradictory revision
  metadata, activation policy and replacement locations.
- Training-wrapper tests check empty batches/loaders, invalid settings, and
  exact equality with the preserved inner loop under the same random state.
- Timing tests cover delay direction, movie-end bounds, missing annotation
  support and gaps. Scoring tests distinguish window-flattened correlations
  from averaging window correlations and from unique-timepoint correlations.
- Residual tests compare FFT-based surrogate curves against explicit
  shift-and-project calculations and require the design to retain an intercept.
- Frozen-reference checks reproduce 6,300 main-fold aggregates and 44 paired
  comparisons; 2,880 route-fold aggregates, route tests and Holm families; and
  720 matched-temporal score rows with the saved paired tests and bootstrap CIs.
- Residual summary means are checked against per-film and per-seed tables.
  Their time-shift p values and film-bootstrap CIs are not regenerated from
  these small tables.

## Independent review and provenance

Separate review agents checked source equivalence, data/split/metric contracts,
checkpoint handling, release content and provenance. A separate post-change
review checked the resulting guards. The five extracted definition modules
retain all 29 selected declarations without changes to their bodies.

The release manifest seals every included file except itself. The staged gate
also compares inspected bytes and file modes with the Git index. CI repeats
the tests, manifest checks and statistical reaggregation on each push.

These checks do not establish raw-input correctness, authenticate checkpoint
bytes, or regenerate predictions from historical weights. Those checks belong
to subsequent pipeline and artifact releases, with their own input manifests.

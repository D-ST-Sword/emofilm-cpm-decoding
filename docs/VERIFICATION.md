# Verification record

23 October 2026. This record separates checkpoint inference, saved-output
analysis, and score-table aggregation. No neural networks were retrained.

## Executed analysis checks

| Stage | Executed coverage | Result |
| --- | --- | --- |
| Main checkpoints, archived full replay | 6,300 folds, 21 conditions, ten seeds | Passed CPU inference comparisons |
| New portable main entry point | 42 representative folds covering both recorded activation revisions | Passed |
| Main aggregation through new portable code | All 6,300 previously replayed folds; 44 paired comparisons | Passed |
| Other-component routes, archived full replay | 1,920 folds, seeds 4/5/42/456 | Passed |
| New portable route entry point | 32 folds across both ROI inputs, four targets and skip/no-skip | Passed |
| Matched-temporal checkpoint replay | Archived full 120-fold replay; new portable one-fold encoder-to-C/S/CS pilot | Passed |
| Matched-temporal aggregation through new portable code | All 120 previously replayed folds; 15 tables including bootstrap intervals and Holm-adjusted contrasts | Passed |
| Component mean-ablation | Archived full 480-fold replay; new portable four-fold pilot | Passed |
| Target-excluded encoders | Archived full 600-fold replay; portable five-target pilot | Passed |
| Portable reconstruction analysis | 600 saved prediction sets; full and four-input readouts | Passed reference-table comparisons |
| Portable component-pool analysis | 600 saved prediction sets plus matched annotations | Passed reference-table comparisons |
| Portable spatial/behavioral analysis | 399 runs, 30 participants, 14 films; 150 Ridge fits | All 82 expected outputs passed |
| Portable strict residual inference | 300 prediction files; 10,000 bootstrap draws and 9,999 temporal surrogates | Reproduced the frozen results |
| Portable physiology | 381 feature archives; 389 outputs and 2,410 checks | Passed at the accepted numerical tolerance |

The full checkpoint replays preceded the portable packaging pass. Their
weights and input identities were verified. Packaging did not repeat every
network inference: it retained the numerical definitions and exercised
representative portable paths. The new main aggregation was additionally run
on all previously replayed fold scores.

The reconstruction and pool checks apply frozen coefficients, rather than
refitting historical readouts. CPU spatial/behavioral and physiology checks
were also rerun from the isolated, locally packaged inputs, not just the
original research directory.

## Numerical conventions

The reproduction environment is Python 3.11 with the versions in
`requirements-reproduction.txt`. Neural replay uses CPU float32 and compares
against saved CUDA/autocast results. Mean-correlation differences are checked
against 1e-4, per-item differences against 5e-4, and prediction RMSE against
0.005 of the saved prediction standard deviation. Labels, test IDs, array
coordinates, target order and participant assignments must match exactly.

The maximum cardiac Ridge correlation difference was about 2.736e-5 across
numerical environments. Physiology replay uses the accepted absolute tolerance
2.74e-5 with zero relative tolerance; masks, identities and counts remain exact.
No result was changed or neural network retrained to eliminate that difference.

## Tests and independent review

The automated suite passed 152 tests. It covers model execution, checkpoint round trips, activation
revisions, target exclusion, coordinate alignment, scoring, residual projection,
reference aggregation, input manifests, output coverage and failure cases.
Run it with the command in [REPRODUCE.md](REPRODUCE.md).

Independent agents reviewed the source and data contracts before changes and
reviewed the new implementation afterward. Source-equivalence records identify
the retained upstream definitions. Regression tests also cover pilot reuse and
the distinction between generated results and independently verified results.

## Release scope

Git contains code, documentation, checksums and derived score tables. Data,
prediction arrays and weights remain outside Git and GitHub releases.
`provenance/input_packs.json` binds separately supplied inputs to their trusted
manifests. No raw MRI preprocessing, ROI extraction, neural training, manuscript
editing or figure generation is claimed by these checks.

The release-file seal covers the complete reviewed source payload. The staged
release check compares working-tree bytes and file modes with the Git index;
CI repeats tests, content checks and frozen-reference reaggregation on pushes.

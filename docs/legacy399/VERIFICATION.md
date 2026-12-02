# Reproducibility checks

The inference and analysis checks below were completed on 23 October 2026.
They compare inference
from pretrained weights, analyses of saved predictions, and summary statistics
with the reference results.

## Coverage

| Analysis | Checks performed | Outcome |
| --- | --- | --- |
| Main model inference | Full checkpoint replay: 6,300 folds, 21 conditions, ten seeds | Matched reference results within numerical tolerance |
| Main inference entry point | 42 representative folds covering both activation variants | Matched reference results |
| Main summary statistics | All 6,300 replayed folds and 44 paired comparisons | Matched reference tables |
| Other-component route inference | Full checkpoint replay: 1,920 folds, seeds 4, 5, 42, and 456 | Matched reference results |
| Route inference entry point | 32 folds across both ROI inputs, four targets, and skip/no-skip | Matched reference results |
| Matched-temporal inference | Full 120-fold checkpoint replay; one-fold test of the packaged encoder-to-C/S/CS workflow | Matched reference results |
| Matched-temporal summary statistics | All 120 replayed folds; 15 tables, including bootstrap intervals and Holm-adjusted comparisons | Matched reference tables |
| Component mean-ablation | Full 480-fold replay; four-fold test of the packaged workflow | Matched reference results |
| Target-excluded encoders | Full 600-fold replay; five-target test of the packaged workflow | Matched reference results |
| Cross-component reconstruction | 600 saved prediction sets; full and four-input readouts | Matched reference tables |
| Component-pool comparisons | 600 saved prediction sets and matched annotations | Matched reference tables |
| Spatial and behavioral analyses | 399 runs, 30 participants, 14 films; 150 Ridge fits | Matched all 82 reference outputs |
| Feeling residual analysis | 300 prediction files; 10,000 bootstrap draws and 9,999 temporal surrogates | Matched reference results |
| Physiology analyses | 381 feature archives; 389 outputs and 2,410 comparisons | Matched reference results within numerical tolerance |

The full checkpoint replays were completed before the workflows were packaged
for this repository, using verified weights and inputs. The packaged inference
entry points were then tested on the representative subsets listed above.
Summary statistics were recomputed from all previously replayed main and
matched-temporal fold scores.

Reconstruction and component-pool analyses use the saved readout coefficients.
The spatial, behavioral, and physiology workflows were also run from the
separately packaged input files. These checks use existing neural weights;
they do not require neural retraining.

## Numerical precision

The reproduction environment uses Python 3.11 and the versions listed in
`requirements-reproduction.txt`. CPU float32 inference is compared with the
saved CUDA/autocast results using tolerances of 1e-4 for mean correlations,
5e-4 for per-item correlations, and 0.005 of the saved prediction standard
deviation for prediction RMSE. Labels, test IDs, array coordinates, target
order, and participant assignments match exactly.

Across numerical environments, the maximum cardiac Ridge correlation
difference was approximately 2.736e-5. The physiology workflow uses an absolute
tolerance of 2.74e-5 and zero relative tolerance, with exact checks of masks,
identities, and counts.

## Automated tests

The suite contains 186 tests covering model execution, checkpoint loading,
activation variants, target exclusion, coordinate alignment, scoring, residual
projection, reference aggregation, input manifests, and output coverage.
Additional tests check reuse of previously evaluated pilot folds and handling
of incomplete or inconsistent inputs. The test command is given in
[the reproduction guide](REPRODUCE.md). All 186 tests passed on 27 October 2026.

Source and workflow changes were independently reviewed before and after
implementation. Source-version records identify the model definitions and
analysis functions retained from the experiments. Continuous integration
runs the tests, file-integrity checks, and reference-table aggregation on
each push.

On 24 October 2026, all eight input collections (32,457 files) passed full
SHA256 verification against the published manifests. Isolated wheel and
source-distribution installs were also checked: both include the release
registry and reject unregistered inputs or a missing registry. Analysis entry
points require the published input group, manifest, and file checksums before
loading arrays or weights.

## Files needed to repeat these checks

Code tests and aggregation of the included score tables can be run from the
repository alone. The inference and array-level analysis checks require the
corresponding weights and inputs, which are not currently hosted here.
`provenance/input_packs.json` identifies the required input collections and
their manifests. See [data and model access](DATA_AND_ACCESS.md) for details.

These checks begin with prepared analysis inputs. They do not cover raw MRI
preprocessing, ROI extraction, or figure generation.

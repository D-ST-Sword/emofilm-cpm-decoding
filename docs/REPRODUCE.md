# Reproducing the analyses

This guide describes how to run the analyses on the 399 participant-film runs
used in the study. The workflows start from prepared 421-ROI time series and
aligned ratings, or from saved model outputs. Neural predictions are generated
from pretrained weights; statistical models are refitted where specified.
The [upstream workflow](UPSTREAM.md) covers ROI extraction and input preparation
from the dataset's preprocessed MNI BOLD derivatives.

The pretrained weights have not yet been uploaded because of their size.
Prepared data and prediction arrays are also stored separately. Sections 1 and 3
can be run using the repository alone. The other sections describe workflows
for users who have the required analysis inputs.

## 1. Install

Use Python 3.11 and run these commands from the repository checkout:

```bash
python3.11 -m venv .venv-reproduction
source .venv-reproduction/bin/activate
python -m pip install -r requirements-reproduction.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
```

Set numerical thread counts before starting analyses:

```bash
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
```

Run without Python's `-O` option so that input and numerical consistency checks
remain enabled.

## 2. Configure analysis inputs

The original datasets and the current availability of prepared inputs are
described in [Data and model access](DATA_AND_ACCESS.md). There is currently no
download link for the prepared data, predictions, or weights.

`provenance/input_packs.json` records file counts and manifest SHA256 checksums
for each input group. If you have these files, arrange them under `replay-inputs/`:

```text
replay-inputs/
  prepared/        # aligned ROI windows, ratings, splits and CPU references
  main/            # main decoder weights, predictions and completion records
  routes/          # other-component skip/no-skip models
  matched/         # matched-temporal encoder, scalers and readouts
  ablation/        # mean-ablation references; weights reused from main/
  reconstruction/  # source/, pool/ and weights/ subdirectories
  residual/        # frozen predictions for strict residual inference
  physiology/      # prepared physiological features and references
```

For example, validate prepared inputs with:

```bash
python -m emofilm_cpm.artifacts verify --root replay-inputs/prepared
```

Each group contains `artifacts.json` with relative paths and per-file hashes.
The verification command compares the manifest with the recorded checksum and
then checks each file. All input locations are configured through directory
arguments; the commands use local files without automatic downloads.

Each workflow requires the published manifest for its input group, including
prepared arrays and model weights. Missing manifests, a different group, or
nonmatching checksums stop execution before analysis. The release registry is
included in the installed package and matches `provenance/input_packs.json`.
Moving an intact input group is supported. A custom manifest path must contain
an unchanged copy of a published manifest; supplying a checksum does not
register a new input version. These checks also apply to pilot and partial runs.

Regenerated upstream arrays enter these same workflows through the
[input assembly step](UPSTREAM.md#assemble-inputs-for-inference-and-analysis).
Its version-2 prepared pack contains the new arrays and authenticated release
references; the verifier checks their numerical equivalence and exact window
and split identities before use. Use that assembled directory as `--bundle`.
The weight packs and their release checks remain unchanged.

The examples write results to the sibling directory `../emofilm-runs`, keeping
inputs and outputs separate. Each analysis requires a new output directory and
preserves existing results. Input groups contain model parameters and derived
numerical arrays rather than raw MRI scans or film clips.

## 3. Check the included result tables

This command recomputes summary statistics from the fold-level scores included
in the repository. It requires no additional inputs or neural inference:

```bash
python -m emofilm_cpm.reference --reference-dir reference
```

It checks the main ten-seed results, four-seed route comparisons, matched
C/S/C+S results, and residual summary means. Regenerating predictions, spatial
results, and residual inference requires the analysis inputs and the commands
below.

## 4. Spatial profiles, clustering and behavioral reconstruction

```bash
python -m emofilm_cpm.cpu_analyses \
  --bundle replay-inputs/prepared \
  --output ../emofilm-runs/spatial_behavior \
  --refit-ridge
```

This computes feature-ROI associations, component profiles, top-ranked regions,
within-component percentiles, feature-emotion correlations, hierarchical
clustering and the five-component behavioral reconstruction. `--refit-ridge`
explicitly recomputes the 150 statistical Ridge regressions; omitting it runs
the spatial and correlation analyses without fitting those regressions.

Tables and arrays are written to
`../emofilm-runs/spatial_behavior/work/results/cpu`. The accompanying
`verification.json` compares the outputs with the reference results. The primary
clustering metric is `ward_euclidean_normalized_profiles`; additional distance
diagnostics are identified separately and use the same inputs.

## 5. Main decoder and architecture comparisons

```bash
python -m emofilm_cpm.replay_main \
  --bundle replay-inputs/prepared \
  --source replay-inputs/main \
  --output ../emofilm-runs/main
```

This loads the recorded activation variant and pretrained weights for all 6,300
folds: 21 ROI/condition combinations, ten seeds and 30 participants. It checks
the held-out IDs and labels, regenerates predictions, then aggregates across
seeds within participants for the paired comparisons. It does not change the
training split or refit the decoder.

To test inference on one fold, use a separate output directory and
`--max-folds 1`. Omit this option to run all folds.

## 6. Other-component route comparisons

```bash
python -m emofilm_cpm.replay_routes \
  --bundle replay-inputs/prepared \
  --source replay-inputs/routes \
  --main-replay ../emofilm-runs/main \
  --output ../emofilm-runs/routes
```

This runs inference for the 1,920 other-component folds using seeds 4, 5, 42,
and 456. The main inference results supply the corresponding Feeling
comparators. Together, they produce the 2,880-row route table, participant and
seed summaries, and Holm-adjusted route and skip-gain comparisons. Seed 123 is
excluded from this analysis because its other-component results are incomplete.
For a short inference check, add `--coverage` and omit `--main-replay`. This
selects one fold per ROI, target, skip route and recorded training-policy
variant; it does not produce the full participant-level summary tables.

## 7. Matched-temporal cortical/subcortical readouts

```bash
python -m emofilm_cpm.replay_matched \
  --bundle replay-inputs/prepared \
  --source replay-inputs/matched \
  --output ../emofilm-runs/matched
```

This runs inference for 120 cortical encoders and their C, S, and C+S readouts,
using the scalers and temporal heads fitted during training. It computes results
both from newly inferred cortical features and from the saved features, keeping
the scalers and heads fixed in both cases. Each mode writes seed means,
participant means, overall summaries, and CS-minus-C paired tests. Intervals
use the original 20,000 participant-bootstrap draws; Holm correction covers the
Feeling-4 and Feeling-7 contrasts together.

## 8. Component mean-ablation

```bash
python -m emofilm_cpm.replay_ablation \
  --bundle replay-inputs/prepared \
  --source replay-inputs/ablation \
  --main-source replay-inputs/main \
  --output ../emofilm-runs/mean_ablation
```

This reuses the main no-skip weights for seeds 0, 1, 2, and 3, two Feeling
definitions and two ROI inputs: 480 folds. Each component block is replaced by
its mean over the test windows before the trained Feeling head. The head is not
refitted. This is distinct from the refitted-omission readouts in Section 9.

## 9. Target-excluded reconstruction and component pools

The shared argument array below is Bash/Zsh syntax:

```bash
common=(--bundle replay-inputs/prepared \
  --source replay-inputs/reconstruction/source \
  --pool replay-inputs/reconstruction/pool \
  --weights replay-inputs/reconstruction/weights)

python -B -m emofilm_cpm.reconstruction "${common[@]}" \
  --stage run --mode all --precision historical-float64 \
  --reference reference/reconstruction \
  --output ../emofilm-runs/reconstruction

python -B -m emofilm_cpm.component_pool "${common[@]}" \
  --stage run --mode all --reference reference/component_pool \
  --output ../emofilm-runs/component_pool
```

These commands apply saved readout coefficients to all 600 target-excluded
prediction sets. Reconstruction reports the full pool and four-input control.
Pool analysis reports each single-component, full-pool, and leave-one-component-out
readout, together with the matched annotation analysis and paired comparisons.
The coefficients remain fixed during this step.

To regenerate the encoder predictions from pretrained weights, first run the
five-target pilot, then reuse those five folds when running the full analysis:

```bash
python -B -m emofilm_cpm.reconstruction_encoders "${common[@]}" \
  --stage run --mode pilot --threads 2 \
  --output ../emofilm-runs/reconstruction_encoder_pilot

python -B -m emofilm_cpm.reconstruction_encoders "${common[@]}" \
  --stage run --mode all --threads 2 \
  --pilot-report ../emofilm-runs/reconstruction_encoder_pilot/replay_status.json \
  --output ../emofilm-runs/reconstruction_encoders
```

The second command verifies and reuses the five pilot folds and runs inference
for the remaining 595. Keep the same code, inputs, and environment between these
two commands. This evaluates encoder inference separately from the readout
analyses of saved predictions above.

## 10. Strict Feeling residual analysis

```bash
python -m emofilm_cpm.residual_inference \
  --source replay-inputs/residual \
  --output ../emofilm-runs/residual
```

This uses all 300 saved participant-seed prediction files. It residualizes both
the observed Feeling ratings and neural predictions against the 30 non-Feeling
ratings within each run. It regenerates item, participant, seed and film scores,
the 10,000-draw film bootstrap, and the 9,999 synchronized temporal surrogates.
This is the strict partial-correlation analysis, not the separate cross-fitted
residual-decoder analysis. No new neural model is fitted.

## 11. Peripheral physiology

```bash
python -m emofilm_cpm.physiology_analysis \
  --bundle replay-inputs/prepared \
  --source replay-inputs/physiology \
  --output ../emofilm-runs/physiology \
  --execute --atol 2.74e-5 --rtol 0
```

This uses 381 physiological feature archives, rebuilds their aligned
inputs, recomputes the statistical Ridge analyses and fusion scalers, and
compares 389 output files. The numerical tolerance accommodates CPU-library
differences in cardiac prediction; identities, masks, and counts are checked
exactly. The inputs are previously extracted physiological features, and model
fitting in this workflow uses Ridge regression rather than neural networks.

## Comparing outputs with reference results

Neural inference uses CPU float32 and is compared with saved CUDA autocast
outputs. Metric tolerances account for numerical backend differences, while
coordinates, labels, and participant assignments are matched exactly. Output
reports list the folds analyzed and input checksums, including whether a run
used a pilot subset or the full dataset. See [Analysis definitions](ANALYSES.md)
for seed sets and scoring details, and [Reproducibility checks](VERIFICATION.md)
for the comparisons already performed.

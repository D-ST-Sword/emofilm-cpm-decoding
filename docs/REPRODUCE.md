# Reproduce the corrected analyses

The release uses the corrected 399 participant-film runs. It starts from the
prepared 421-ROI time series and aligned ratings, or from the saved model outputs
where stated below. The commands do not train neural networks. Raw MRI
preprocessing and ROI extraction are upstream of this release.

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

Run without Python's `-O` option. The preserved numerical kernels include
assertions about coordinates, target identities and numerical invariants.

## 2. Configure separately supplied inputs

Data, predictions and checkpoints are not included in Git or GitHub release
attachments. Obtain the prepared inputs and frozen weights separately from the
authors. The public source datasets are linked in [DATA_AND_ACCESS.md](DATA_AND_ACCESS.md);
this release begins after MRI preprocessing and ROI extraction.

`provenance/input_packs.json` records the expected file count and trusted manifest
SHA256 for each input group. Place the supplied groups under `replay-inputs/`:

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
Verification checks that manifest against the repository's trusted digest and
then checks every file. No private machine path is needed. The source code has
no automatic data upload or download step.

Keep the supplied inputs unchanged. The examples write results to the sibling
directory `../emofilm-runs`, outside the checkout and input packs. Every analysis
requires a new output directory and refuses to overwrite an existing result. Large packs contain
frozen weights and numerical arrays; they are not additional source-code
dependencies. They contain no film clips or raw MRI scans.

## 3. Check the supplied result tables

This lightweight command requires no input pack. It recomputes statistics from
the supplied fold-level scores, rather than running neural inference:

```bash
python -m emofilm_cpm.reference --reference-dir reference
```

It checks the main ten-seed results, the four-seed route comparisons, matched
C/S/C+S results and the residual summary means. Use the full analysis commands
below to regenerate predictions, spatial results or residual inference.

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

Tables and arrays are in `../emofilm-runs/spatial_behavior/work/results/cpu`.
`verification.json` compares the complete expected output set with the frozen
reference results. The primary clustering metric is
`ward_euclidean_normalized_profiles`; separately named distance diagnostics are
computed from the same corrected inputs and are not older experimental data.

## 5. Main decoder and architecture comparisons

```bash
python -m emofilm_cpm.replay_main \
  --bundle replay-inputs/prepared \
  --source replay-inputs/main \
  --output ../emofilm-runs/main
```

This loads the recorded activation revision and frozen weights for all 6,300
folds: 21 ROI/condition combinations, ten seeds and 30 participants. It checks
the held-out IDs and labels, regenerates predictions, then aggregates across
seeds within participants for the paired comparisons. It does not change the
training split or refit the decoder.

For an installation check, use a distinct output directory and `--max-folds 1`.
Such a pilot is explicitly incomplete and is not a paper-level result.

## 6. Other-component route comparisons

```bash
python -m emofilm_cpm.replay_routes \
  --bundle replay-inputs/prepared \
  --source replay-inputs/routes \
  --main-replay ../emofilm-runs/main \
  --output ../emofilm-runs/routes
```

This loads the 1,920 other-component folds for seeds 4, 5, 42 and 456.
The complete main replay supplies the corresponding Feeling comparators.
Their combination regenerates the 2,880-row route table, participant and seed
summaries, and the original Holm-adjusted route and skip-gain comparisons.
Historical seed 123 is not merged into this route profile.

## 7. Matched-temporal cortical/subcortical readouts

```bash
python -m emofilm_cpm.replay_matched \
  --bundle replay-inputs/prepared \
  --source replay-inputs/matched \
  --output ../emofilm-runs/matched
```

This replays 120 cortical encoders and their C, S and C+S readouts. The original
training-fitted scalers and frozen temporal heads are loaded unchanged. The
output distinguishes predictions based on freshly inferred cortical features
from the check using the saved features. Neither branch refits a scaler or head.
Each complete mode writes seed means, participant means, overall summaries and
CS-minus-C paired tests. Intervals use the original 20,000 participant-bootstrap
draws; Holm correction covers the Feeling-4 and Feeling-7 contrasts together.

## 8. Component mean-ablation

```bash
python -m emofilm_cpm.replay_ablation \
  --bundle replay-inputs/prepared \
  --source replay-inputs/ablation \
  --main-source replay-inputs/main \
  --output ../emofilm-runs/mean_ablation
```

This reuses the main no-skip weights for the initial four seeds, two Feeling
definitions and two ROI inputs: 480 folds. Each component block is replaced by
its mean over the test windows before the frozen Feeling head. The head is not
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
Pool analysis reports each single component, full pool and leave-one-component-out
readout, with the matched annotation analysis and paired comparisons. Historical
readout fitting is not rerun.

To regenerate the encoder predictions themselves from frozen weights, run the
five-target pilot and then reuse those five verified folds in the full replay:

```bash
python -B -m emofilm_cpm.reconstruction_encoders "${common[@]}" \
  --stage run --mode pilot --threads 2 \
  --output ../emofilm-runs/reconstruction_encoder_pilot

python -B -m emofilm_cpm.reconstruction_encoders "${common[@]}" \
  --stage run --mode all --threads 2 \
  --pilot-report ../emofilm-runs/reconstruction_encoder_pilot/replay_status.json \
  --output ../emofilm-runs/reconstruction_encoders
```

The second command verifies and reuses the five pilot folds and infers the
remaining 595. Keep the same code, inputs and environment between these two
commands. This checks encoder inference separately from applying the historical
readouts to the supplied predictions.

## 10. Strict Feeling residual analysis

```bash
python -m emofilm_cpm.residual_inference \
  --source replay-inputs/residual \
  --output ../emofilm-runs/residual
```

This uses all 300 frozen participant-seed prediction files. It residualizes both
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

This uses 381 existing physiological feature archives, rebuilds their aligned
inputs, recomputes the statistical Ridge analyses and fusion scalers, and
compares 389 output files. The numerical tolerance accommodates the observed
CPU-library difference in cardiac prediction; identities, masks and counts are
checked exactly. This command does not extract raw physiological recordings or
train a neural fusion model.

## Reading verification results

Neural replay compares CPU float32 inference with the original saved CUDA
autocast outputs. The supplied metric tolerances allow numerical backend
differences; coordinates, labels and participant assignments must match exactly.
Each command records its actual coverage and input checksums. Do not substitute
a pilot receipt for a complete analysis, or merge the seed lists of different
experiments. See [ANALYSES.md](ANALYSES.md) for the analysis-specific definitions.

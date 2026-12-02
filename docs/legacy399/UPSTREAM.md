# Preparing ROI time series and aligned inputs

This workflow starts from the **preprocessed MNI BOLD derivatives** in
[Emo-FilM ds004892](https://openneuro.org/datasets/ds004892), together with the
ratings in [ds004872](https://openneuro.org/datasets/ds004872). It reproduces the
ROI extraction, annotation alignment and window construction used for the
399 participant-film runs. It does not rerun the dataset authors' MRI
preprocessing from raw images.

## Inputs

The installed `upstream_inputs.json` inventory identifies the exact files,
checksums, run order, sessions and ROI order. The ds004892 snapshot is commit
`cdf68fe448ad180a476fa2371473a1a6ed063774`. Required local inputs are:

- ds004892 `derivatives/preprocessing/` MNI `desc-ppres` BOLD files, official
  `events.tsv` files, and the 16 raw physiology recordings listed in the inventory.
- ds004872 `derivatives/Annot_*_stim.tsv.gz` ratings and their JSON sidecars.
- Four atlas files in one atlas directory, with the filenames and checksums in
  the inventory: Schaefer-400/17-network labels, Harvard-Oxford subcortical-15
  labels, bilateral VTA probability maps and seven ATAG probability maps.

The VTA and ATAG files are the study's fixed MNI 2-mm resampled maps. Atlas
licenses remain with their respective providers; these files are supplied
separately. The ROI order is 400 cortical parcels, 12 selected Harvard-Oxford
regions, left/right VTA, and left/right SN, STN and red nucleus plus PAG.

## Install and extract

Use Python 3.11 and the upstream dependencies:

```bash
python -m pip install -r requirements-upstream.txt
python -m pip install --no-deps -e .
python -m emofilm_cpm.upstream extract \
  --bids /path/to/ds004892 \
  --atlases /path/to/atlases \
  --output ../emofilm-runs/roi-extraction
```

For a single-run check, add `--run-id sub-S01_AfterTheRain`. A partial extraction
cannot be used as the full study input. All commands require a new output
directory and leave source files unchanged.

Schaefer and Harvard-Oxford signals are extracted independently. Label atlases
are resampled to the BOLD grid using nearest-neighbor interpolation when their
coordinate grids differ. VTA and ATAG probability maps must already share the
BOLD grid; each atlas is fitted separately by spatial least squares. Signals
are detrended, filtered at 0.01-0.10 Hz and standardized within each run using
population standard deviations. TR is 1.3 s. BOLD volume counts, atlas identities,
coordinates, label order and finite values are checked before output is written.

## Align ratings and build windows

```bash
python -m emofilm_cpm.upstream prepare \
  --bids /path/to/ds004892 \
  --annotations /path/to/ds004872 \
  --roi-dir ../emofilm-runs/roi-extraction \
  --output ../emofilm-runs/aligned-inputs
```

Official event tables provide 395 movie clocks. For the other four runs,
movie-start/end codes and scanner synchronization pulses in the raw physiology
recordings determine onset and duration. Each film has three reference runs
with official event tables. The workflow rechecks all 16 recordings, including
source checksums, marker uniqueness, pulse counts, scanner timing and agreement
with the reference event tables. All 399 runs are required.

Ratings are interpolated only within their measured time range. Movie and
rating support determine the valid samples. Decoder targets use unconvolved
ratings with a fixed four-TR (5.2 s) BOLD delay. Spatial analyses use a canonical
SPM HRF sampled at 0.1 s over 32 s; the sampled regressors undergo the same
detrending and 0.01-0.10 Hz temporal filtering as the ROI signals, without
standardization. Spatial samples additionally require 32 s of rating history.
The HRF regressors are not decoder targets.

Windows contain 20 TRs at a stride of five, starting at the first valid point of
each contiguous segment. They never cross run boundaries or invalid intervals.
For each of the 30 LOSO folds, one subject is held out for testing, the last
sorted remaining subject is used for validation and the other 28 for training.

Outputs include run-wise arrays and masks, memory-mapped windows, fold indices,
column identities and a preparation report. The shared 421-ROI arrays provide
the 400-ROI input through their first 400 columns.

## Check against the analysis inputs

When the frozen prepared pack is available, its ROI arrays can be reused while
rebuilding every annotation, HRF regressor, mask, window and fold:

```bash
python -m emofilm_cpm.upstream regress \
  --bids /path/to/ds004892 \
  --annotations /path/to/ds004872 \
  --prepared replay-inputs/prepared \
  --output ../emofilm-runs/upstream-check
```

This verifies the prepared pack against the release manifest before reading
its ROI arrays. It checks exact equality of ratings, timing, masks, windows and
fold indices; HRF arrays have an absolute numerical tolerance of `1e-6`.
No neural model is trained or evaluated. For this check, BOLD files and atlas
files are unnecessary; the official event, rating and physiology sources are
still required and verified.

## Assemble inputs for inference and analysis

Combine the regenerated arrays with the release's task definitions, training
configuration, rating sources and reference results:

```bash
python -m emofilm_cpm.prepared_bundle \
  --upstream ../emofilm-runs/aligned-inputs \
  --prepared replay-inputs/prepared \
  --output ../emofilm-runs/prepared-regenerated
python -m emofilm_cpm.replay_main \
  --bundle ../emofilm-runs/prepared-regenerated \
  --source replay-inputs/main \
  --coverage \
  --output ../emofilm-runs/checkpoint-check
```

The assembled directory can replace `replay-inputs/prepared` in the inference
and analysis commands in [REPRODUCE.md](REPRODUCE.md). `--coverage` evaluates
one held-out fold per ROI/condition/activation variant; omit it to replay the
full main-model grid. Neither command trains neural models.

Assembly retains the regenerated run arrays and fMRI windows. The original
prepared pack supplies the unchanged supporting files and authenticated
run-wise reference arrays. Every downstream entry rechecks the release
manifest, support files, rebuilt arrays and their run-to-window correspondence.
ROI signals permit an absolute numerical difference of `1e-5`; HRF arrays
permit `1e-6`, with zero relative tolerance. Labels, time coordinates, masks,
column order and participant splits must match exactly. Each window must be
an exact slice of its regenerated run. Checkpoint checksums and prediction
regression thresholds remain unchanged.

The assembled pack includes its reference arrays and can be relocated as one
directory. Keep its contents together; do not replace files in the original
prepared pack. Inputs outside these reproduction tolerances are rejected.

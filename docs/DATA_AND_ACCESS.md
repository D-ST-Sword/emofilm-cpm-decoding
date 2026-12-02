# Data and model access

## Source datasets

The original Emo-FilM datasets are available on OpenNeuro:

- [Emotion annotations (ds004872)](https://openneuro.org/datasets/ds004872)
- [Neuroimaging and physiology (ds004892)](https://openneuro.org/datasets/ds004892)

The analyses in this repository use derived ROI time series and ratings aligned
to the film timings for 399 participant-film runs. Downloading the original
datasets is the starting point for data preparation; the analysis commands
expect the prepared inputs described below.

## Included results

The CSV files in `reference/` contain model scores and statistical summaries.
Participant-level tables retain the public dataset's pseudonymous identifiers
to support matched comparisons. These tables can be used to recompute the
summary statistics without downloading time series or model weights.

## Inputs for full analysis

Pretrained weights have not yet been uploaded because of their size. Prepared
ROI time series, aligned ratings, physiological features, prediction arrays,
and fitted readout coefficients are also stored separately from the repository.
There is currently no download link for these analysis inputs or weights.

The [reproduction guide](REPRODUCE.md) specifies the directory layout for users
who already have the required files. `provenance/input_packs.json` records the
expected file counts, sizes, and manifest checksums for each input group.
Each group's `artifacts.json` lists individual SHA256 checksums so that inputs
can be matched to the analysis version. These manifests describe the files;
they do not contain the data or weights themselves.

The installed package includes the same input registry. Workflows require
matching published manifests and file checksums before reading analysis arrays
or loading weights, including when input directories have been moved.

The prepared inputs contain derived numerical data and model parameters, not
raw MRI scans or film clips. Paths recorded in checkpoint metadata document the
original experiments; the workflows use the directories specified at runtime.

## Repository access and licensing

The repository is publicly available and is licensed under the
[GNU General Public License version 3 only](../LICENSE.txt) (`GPL-3.0-only`).
External datasets and atlases retain their
original licenses. The repository license does not change the terms for
separately distributed datasets or other third-party materials.

## File integrity

Source and reference-file checksums are recorded in `provenance/`. The
`release_check` command verifies this inventory. Git preserves the original
line endings of reference tables so that their checksums remain consistent
across operating systems. Large data files, weights, and local analysis outputs
are excluded from version control.

# Analysis definitions

This page describes the datasets, model variants, evaluation metrics, and
statistical comparisons used in the analyses. The identifiers below correspond
to workflows in the reproduction guide, rather than manuscript table numbers.

| ID | Data represented | Seeds | Statistical units |
| --- | --- | --- | --- |
| `main` | 21 ROI/condition combinations, 6,300 folds | 0, 1, 2, 3, 4, 5, 42, 123, 456, 789 | 30 participants, after averaging within participant across seeds |
| `routes` | Six targets, two ROI sets, skip/no-skip; 2,880 folds | 4, 5, 42, 456 | 30 participants, after seed averaging |
| `matched_temporal` | C, S, C+S for Feeling-4 and Feeling-7; 720 score rows | 0, 1, 2, 3 | 30 participants, after seed averaging |
| `residual` | Within-run linear partial correlations | All ten main seeds | 14 films for the reported film bootstrap and synchronized time-shift reference |
| `reconstruction` | Target-excluded encoders; full and four-input readouts | 4, 5, 42, 123 | Participants and films, as identified in each output table |
| `component_pool` | Full pool, each single component, each component removed | 4, 5, 42, 123 | Same target-excluded predictions and matched annotation inputs |
| `mean_ablation` | Fixed no-skip Feeling readout, four component blocks | 0, 1, 2, 3 | 30 participants, after seed averaging |

The route comparisons include Feeling-4/7 alongside the other four components.
Seed 123 was incomplete for this analysis and is excluded from its summaries;
it is included in the main and residual analyses, where its results are complete.

## Timing and evaluation

- The inputs contain 399 participant-film runs from 30 participants and
  14 films, yielding 40,253 analysis windows.
- Movie time is scan time minus the recovered or recorded movie onset. Decoder
  targets are unconvolved ratings evaluated another 4 TRs (5.2 seconds) earlier.
  Interpolation outside rating support returns missing values. `decoder_targets`
  also requires the movie duration and excludes scans before onset and at or
  after movie end. Windows do not span runs or gaps in the validity mask.
- The sequence length is 20 TRs and stride is 5 TRs. Cortical comparisons use
  the first 400 columns of the same 421-ROI array.
- LOSO holds out a participant; the last sorted remaining participant is the
  validation subject, with the others used for training. Films are shared
  across participants. These splits assess cross-subject, known-film decoding.
- fMRI preprocessing uses run-wise normalization. The bidirectional LSTM and
  unmasked attention process whole windows. This is offline decoding.
- Primary `mean_r` flattens test windows before computing each target's Pearson
  correlation, then averages target correlations. Thus, overlapping TRs are
  represented in each window in which they occur.
- Secondary `unique_r` first averages predictions by `(run, TR)` and verifies
  identical labels at duplicated coordinates. Both metrics pool the available
  runs within a held-out participant. Participant-level scores are the units
  used in the paired statistical comparisons.

## Spatial association inputs

For spatial associations, ratings are interpolated on a 0.1-second film-time
grid and convolved with the canonical SPM HRF using 32 seconds of kernel
support. The convolved signals are sampled at the movie-relative scan times
(TR = 1.3 seconds), then detrended and band-pass filtered at 0.01-0.1 Hz to
match the temporal filtering of the ROI time series. This step uses
`nilearn.signal.clean` with `standardize=False`. Filtering is performed on the
full sampled run before applying the analysis mask; zeros outside convolution
support represent baseline, not observed ratings.

Spatial correlations use time points within the movie and rating support,
with at least 32 seconds of preceding rating history. The primary spatial
input is `hrf_filtered` with `spatial_valid`; `event_only` and `hrf_unfiltered`
are separately identified diagnostics. Behavioral reconstruction uses
unconvolved ratings with `annotation_valid`. Decoder targets are also
unconvolved and use the 4-TR delay described above, not the HRF-convolved
spatial design. These arrays and masks are supplied in the versioned prepared
input pack rather than regenerated during checkpoint replay.

## Model implementation

`_model_definitions.py` and `_factory.py` contain the model definitions used in
the experiments, with the original layers, state-dict keys, losses, dropout,
and skip connections. Data loading and execution are handled by the workflow
entry points. `provenance/sources.json` records the source versions and hashes.

The model factory takes the target order and activation variant as explicit
arguments. Control-7 features are selected by name, corresponding to indices
`[9, 1, 12, 14, 19, 18, 33]`. `Attention` is the stored column displayed as
`Attend` in the manuscript. Action `Tackle` and the emotion category `Regard`
are distinct.

The main experiment contains 2,163 `original_relu` folds and 4,137
`leaky_relu_v2_20261015` folds. The latter replace existing ReLU modules with
LeakyReLU(0.01). The inference workflow uses the activation variant recorded
for each fold.

`load_checkpoint` takes a fold directory and the corresponding protocol and
column files. It verifies the protocol hash, activation revision, replacement
locations, and state-dict compatibility, together with the model and factory
source hashes. Earlier checkpoint formats are supported through their recorded
metadata. Separate manifests identify the checkpoint and input-array files.
Checkpoint loading should be restricted to files from trusted sources.

The training implementation uses AdamW, minimum validation MSE model selection,
ReduceLROnPlateau, gradient clipping, and the original AMP policy.
The `training.fit` wrapper validates settings and batch loaders. A small CPU
test checks the training loop; the reproduction workflows use existing weights.

## Paired comparisons

Main comparisons average scores across seeds within each participant before
paired t tests. Control-7's specified Table 1 comparator is Feeling-only, not
Full CPM. Seed SD and participant SD are reported separately.

The route analyses apply Holm correction across 12 route comparisons per metric
and 16 skip-gain comparisons per metric. These full comparison families are
used for the adjusted p values, including when a table displays only a subset.

Matched-temporal C is the cortical non-Feeling component-output readout, S the
matched-temporal subcortical readout, and CS their combination. All three use
matched participants and the same scoring protocol. C uses component outputs
as its predictors, whereas the main Full CPM model is an end-to-end decoder.

## Feeling residual analysis

Both observed Feeling ratings and held-out neural predictions are projected
off the same 30 observed non-Feeling ratings plus an intercept within each run.
Partial correlations are averaged across items, runs, seeds, and participants
using the original hierarchy, and finally equally across films.

The confidence interval resamples 14 complete films 10,000 times, conditional
on the observed cohort and predictions. The temporal reference uses 9,999
synchronized within-film circular shifts, separated from zero by at least
60 seconds, followed by reprojection against the unchanged covariates. This
provides an approximate temporal-surrogate reference. The two p values receive
Holm correction.

`residual.py` implements projection and all-shift numerical kernels, tested
against explicit shift-and-project calculations. The intercept is retained
in the projected design. Recomputing the bootstrap intervals and surrogate
p values requires the full prediction arrays; the included summary tables
support comparison with the reference results.

The reported statistic is a partial correlation between residualized ratings
and predictions, rather than cross-validated residual-decoder R-squared or
a percentage of explained variance.

## Reconstruction and component pools

The target-excluded encoders are trained without supervision for the component
being reconstructed. Independently fitted readouts are applied to their
held-out outputs. The reconstruction workflow reports the complete feature
pool and the four-input control (one first principal component per input
component).

The earlier pooled two-PC comparison is excluded from the reported
reconstruction outputs. Its contribution to the original Holm correction is
retained when computing adjusted p values.

Component-pool comparisons use separately fitted readouts for the full pool,
each input component alone, and each leave-one-component-out pool. This differs
from post-training mean-ablation, which keeps the original readout unchanged.
The workflow loads the fitted coefficients to regenerate predictions and
statistics, and also checks the matched annotation analysis. Reproduction
therefore starts from these coefficients rather than repeating their original
fitting procedure.

## Workflow coverage

MRI preprocessing is provided by the dataset authors. The
[upstream workflow](UPSTREAM.md) extracts ROI signals from those derivatives,
recovers movie timing where needed and assembles verified analysis inputs.
The reproduction workflows
cover neural inference from existing weights, spatial association and clustering,
behavioral Ridge regression, reconstruction, component-pool comparisons,
residual analysis, and physiology analyses.

Neural retraining, training-job scheduling, and publication figure generation
are not part of these workflows. See [the reproduction guide](REPRODUCE.md)
for the commands and input files required by each analysis.

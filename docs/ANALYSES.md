# Analysis contract

This repository preserves the corrected October 2026 analysis definitions. It
does not merge earlier alignment experiments with corrected-input results.
Analysis IDs below are stable identifiers, not manuscript table numbers.

| ID | Data represented | Seeds | Statistical units |
| --- | --- | --- | --- |
| `main` | 21 ROI/condition combinations, 6,300 completed folds | 0, 1, 2, 3, 4, 5, 42, 123, 456, 789 | 30 participants, after averaging within participant across seeds |
| `routes` | Six targets, two ROI sets, skip/no-skip; 2,880 completed folds | 4, 5, 42, 456 | 30 participants, after seed averaging |
| `matched_temporal` | C, S, C+S for Feeling-4 and Feeling-7; 720 score rows | 0, 1, 2, 3 | 30 participants, after seed averaging |
| `residual` | Strict within-run linear partial correlations | All ten main seeds | 14 films for the reported film bootstrap and synchronized time-shift reference |
| `reconstruction` | Target-excluded encoders; full and four-input readouts | 4, 5, 42, 123 | Participants and films, as identified in each output table |
| `component_pool` | Full pool, each single component, each component removed | 4, 5, 42, 123 | Same target-excluded predictions and matched annotation inputs |
| `mean_ablation` | Frozen no-skip Feeling readout, four component blocks | 0, 1, 2, 3 | 30 participants, after seed averaging |

The routes profile includes Feeling-4/7 comparators alongside the other four
components. Its incomplete seed 123 is not included. Seed 123 remains valid in
the main and residual profiles: exclusion is analysis-specific.

## Timing and evaluation

- Corrected inputs contain 399 participant-film runs from 30 participants and
  14 films. The frozen window build contains 40,253 windows.
- Movie time is scan time minus the recovered/recorded movie onset. Decoder
  targets are unconvolved ratings evaluated another 4 TRs (5.2 seconds) earlier.
  Interpolation outside rating support returns missing values, not endpoint
  repeats. `decoder_targets` also requires the movie duration and excludes
  scans before onset and at or after movie end. Windows never span runs or
  gaps in the validity mask.
- The sequence length is 20 TRs and stride is 5 TRs. Cortical comparisons use
  the first 400 columns of the same 421-ROI array.
- LOSO holds out a participant; the last sorted remaining participant is the
  validation subject, with the others used for training. Films are shared
  across participants. These splits assess cross-subject, known-film decoding.
- fMRI preprocessing uses run-wise normalization. The bidirectional LSTM and
  unmasked attention process whole windows. This is offline decoding.
- Primary `mean_r` flattens test windows before computing each target's Pearson
  correlation, then averages target correlations. It is not an average of
  per-window correlations. Overlapping TRs therefore occur repeatedly.
- Secondary `unique_r` first averages predictions by `(run, TR)` and verifies
  identical labels at duplicated coordinates. Both metrics pool the available
  runs within a held-out participant. Neither treats TRs as independent subjects.

## Model definitions and source equivalence

`_model_definitions.py` and `_factory.py` contain declarations extracted from the
executed model implementation. Bodies, layer sizes, state-dict keys, losses,
dropout, and skip equations are unchanged. The extraction removes old data
loaders, machine paths, process startup, global warning suppression and CPU
affinity changes. `provenance/sources.json` records source hashes and selected
declarations. Names in these internal modules are retained for traceability.

The public model factory requires the frozen target order and an explicit
activation revision. Control-7 is resolved by names to indices
`[9, 1, 12, 14, 19, 18, 33]`, rather than the obsolete index constant in the older
standalone runner. `Attention` is the stored column displayed as `Attend` in
the manuscript. Action `Tackle` and the emotion category `Regard` are distinct.

The completed main experiment contains 2,163 `original_relu` folds and 4,137
`leaky_relu_v2_20261015` folds. The latter replace existing ReLU modules with
LeakyReLU(0.01). Every fold's revision is preserved. Do not recast all ten seeds
as identical-activation repetitions or load every checkpoint with one revision.

`load_checkpoint` accepts an explicit completed-fold directory and the original
protocol and column files. It verifies the protocol hash, revision, replacement
locations, and strict state-dict compatibility; it does not search server paths.
It checks the original model/factory source fingerprints and rejects missing
revision fields unless they match the inspected legacy record schemas.
Checkpoint bytes and historical input arrays require their separate artifact
manifests. Only load trusted checkpoint files, even with `weights_only=True`.

The extracted training inner loop retains AdamW, minimum validation MSE model
selection, ReduceLROnPlateau, gradient clipping, and the original AMP policy.
The `training.fit` wrapper validates settings and rejects empty batch loaders
without modifying the preserved inner loop.
The tiny CPU training test checks execution, not reproduction of a GPU result.

## Paired comparisons

Main comparisons average scores across seeds within each participant before
paired t tests; model-seed rows are not independent sample units. Control-7's
specified Table 1 comparator is Feeling-only, not Full CPM. Seed SD and
participant SD are separate quantities.

The complete route profile preserves Holm families of 12 route comparisons
per metric and 16 skip-gain comparisons per metric. Filtering a displayed table
does not justify recomputing smaller multiplicity families.

Matched-temporal C is the cortical non-Feeling component-output readout, S the
matched-temporal subcortical readout, and CS their combination. All three use
matched participants and the stored scoring protocol; C is not the main
end-to-end full-CPM decoder.

## Residual check

Both observed Feeling ratings and frozen held-out predictions are projected
off the same 30 true non-Feeling ratings plus an intercept within each run.
Partial correlations are averaged across items, runs, seeds and participants
using the original hierarchy, and finally equally across films.

The reported CI resamples 14 complete films 10,000 times, conditional on the
observed cohort and frozen predictions. The temporal reference uses 9,999
synchronized within-film circular shifts, separated from zero by at least
60 seconds, followed by reprojection against the unchanged covariates. It is an
approximate temporal-surrogate reference. Two p values receive Holm correction.

`residual.py` implements projection and all-shift numerical kernels, tested
against explicit shift-and-project calculations. The intercept must remain in
the projected design; a cutoff that removes it is rejected. The small released summary
tables do not contain the full time-shift arrays: the result verifier must not
claim to reproduce surrogate p values or bootstrap intervals from those tables.
These partial correlations are not cross-validated residual-decoder R-squared
and do not measure a percentage of explained variance.

## Reconstruction and component pools

The target-excluded encoders have no supervision for the component being
reconstructed. Frozen independent readouts are applied to their held-out
outputs. The reconstruction workflow reports the complete feature pool and
the four-input control (one first principal component per input component).
The retired pooled two-PC comparison is not a scientific output. Its original
test-family membership is retained internally where necessary to reproduce
the already reported Holm adjustment, rather than silently reducing the family.

Component-pool comparisons apply the saved coefficients for the full pool,
each input component alone, and each leave-one-component-out pool. These are
separately fitted readouts, not post-training mean-ablation. The supplied
workflow regenerates their predictions and statistics without refitting those
coefficients. It also checks the matched annotation analysis. The source record
distinguishes the preserved scoring implementation from historical fitting
code; frozen-coefficient replay does not imply historical refit equivalence.

## Upstream and excluded stages

Raw MRI preprocessing/ROI extraction, execution of hardware-trigger recovery,
production training dispatch/resume, neural retraining and publication figure
generation are outside this release. Prepared-input spatial/clustering analysis,
behavioral Ridge, target-excluded reconstruction, component-pool scoring and
physiology analysis have runnable entry points in [REPRODUCE.md](REPRODUCE.md).

No current executable command reruns scans, launches a server, or changes a
manuscript. The residual profile is an additional completed analysis, not a
claim that it has been inserted into the manuscript.

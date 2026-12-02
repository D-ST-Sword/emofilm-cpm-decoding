# Reproducing the 420-run analysis

## 1. Install and check the saved results

From the checkout, use Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
python -m pip install --no-deps -e .
python -m emofilm_cpm.current420.verify --root .
python -m unittest discover -s tests -v
```

MRI extraction dependencies are in `requirements-upstream.txt`. PyTorch 2.8.0 is
required for model tests; production training used CUDA with float16 AMP. Install
a PyTorch build appropriate for the GPU. CPU tests do not establish cross-device
numerical parity.

The current snapshot is `reference/420/`. The manifest records file SHA256s and
source lineage. Verification checks identities, coverage and saved arithmetic
without rerunning training, Ridge fits or bootstrap draws.

## 2. Native training

This requires the prepared full420 input bundle, which is **not included**.
Place it at `WORK/inputs/`, retaining the original sealed structure. `WORK` is
an isolated experiment directory, not the source checkout.

```bash
python -m emofilm_cpm.current420.run --list-tasks
python -m emofilm_cpm.current420.run --root WORK \
  --task-id roi400_full_cpm_seed0 --subject sub-S01 --validate-only
python -m emofilm_cpm.current420.run --root WORK \
  --task-id roi400_full_cpm_seed0 --subject sub-S01 --gpu 0
```

The runner checks the full420 SHA seal, 42,539 windows, target ordering and LOSO
partitions. It uses the original training engine, LeakyReLU(0.01), fixed training
parameters, two data-loader workers and one BLAS/PyTorch thread. Each fold holds
out one test participant and the last sorted remaining participant for validation.
All ten seeds use the same participant folds.

Outputs go to `WORK/results/FAMILY/TASK/SUBJECT/`. Complete folds are verified and
skipped; incomplete attempts are retained and not retried silently. A local lock
admits one runner at a time, with at least 12 GiB free disk and 8 GiB available RAM.
This direct-to-disk runner does not operate the historical remote queue or backup
service and does not contact a compute server.

There are 210 main, 160 other-component route and 50 target-excluded tasks, each
with 30 folds. Feeling route outputs are shared with main, not trained twice.

## 3. Summarize complete score tables

Use the SHA256 values in `provenance/submission420.json` for saved tables, or the
verified identities of independently produced tables. The output must be new:

```bash
python -m emofilm_cpm.current420.summarize --family main \
  --scores reference/420/main/fold_metrics.csv --sha256 SCORE_SHA256 \
  --contrasts reference/420/main/paired_comparisons.csv \
  --contrasts-sha256 CONTRAST_SHA256 --output WORK/main_summary
```

Use `--family routes` with route files, or `--family matched` with
`matched/seed_subject_scores.csv` and no contrast file. These commands generate
statistics, including the original bootstrap for matched analysis; they are not
needed for the saved-result check. Never mix 399-run or partial-seed inputs here.

## 4. Downstream functions

These are source-preserving library interfaces, not a turnkey raw-to-paper pipeline:

| Module under `emofilm_cpm.current420` | Operation |
| --- | --- |
| `mean_ablation` | Fixed no-skip model, verified windows and saved predictions; four component-mean replacements and all10 summary |
| `temporal` | Overlap-averaged within-run prediction reconstruction and correlations at the five sampling intervals |
| `matched_fit` / `scientific.matched` | Standardized C/S/CS temporal readouts on calibration features and film blocks |
| `matched_statistics` | 1,800 complete score rows; original bootstrap and Holm2 |
| `readout_fit` / `pool_fit` | Fourteen film annotation matrices; nested LOFO full/four-input and component-pool Ridge |
| `readout_stats` / `pool_stats` | Item-to-seed-to-participant-to-film aggregation |
| `scientific.spatial` | Prepared ROI/annotation/HRF arrays; spatial profiles, clustering and behavioral Ridge |
| `scientific.physiology_ridge` | Matched peripheral/annotation tables; held-participant Ridge |
| `physiology_isc` | Film-aligned peripheral arrays; ISC, direct correlations and window/delay checks |
| `scientific.residual` | Projection and temporal-shift numerical kernels |

Full downstream execution needs the saved prediction/feature arrays and fitted
maps specified by each function. Those large artifacts and publication-layout
scripts are not distributed here. Figure source tables are in
`reference/420/figure_data/` and `figure5_data/`.

For 399-run reproduction only, see `docs/legacy399/`. Top-level `replay_*`,
`prepared_bundle` and upstream registries still describe that historical
release; they are not alternate 420-run entry points.

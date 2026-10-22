# emofilm-cpm-decoding
Code for CPM-guided fMRI decoding, cross-component Feeling reconstruction, and cortical and subcortical analyses using the Emo-FilM dataset.

## Private incremental release: verified numerical core

This first batch contains the main decoder family's model definitions, activation-aware
checkpoint loading, timing/window helpers, scoring and residual kernels, and
reaggregation of frozen reference score tables. It is not yet a complete
raw-MRI-to-manuscript pipeline. No server jobs or downloads run on import.

## Install and verify

From a checkout, with Python 3.11 recommended:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verification.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
python -m emofilm_cpm.release_check --root .
python -m emofilm_cpm.reference --reference-dir reference
```

Tests use synthetic data for model execution, gradients, checkpoint round trips,
timing, overlapping windows and residualization. The reference command checks
the saved subject-level scores and recomputes supported aggregates and paired
statistics; it does not retrain networks or regenerate their predictions.

| Location | Contents |
| --- | --- |
| `src/emofilm_cpm/` | Portable numerical modules and reference verifier |
| `tests/` | Synthetic regression tests, malformed-input checks and reference checks |
| `reference/main/` | Corrected 399-run, ten-seed main results; 6,300 fold scores |
| `reference/routes/` | Complete four-seed skip/no-skip comparisons, including Feeling comparators |
| `reference/matched_temporal/` | Four-seed cortical/subcortical/combined readout scores |
| `reference/residual/` | Additional strict partial-correlation summaries, distinct from cross-fitted residual R-squared |
| `provenance/` | Allowlisted source derivations and checksums |

See [analysis definitions](docs/ANALYSES.md) for exact seed sets, units of
analysis, metric definitions and activation revisions, and
[data/access policy](docs/DATA_AND_ACCESS.md) for repository contents and the
separate public-release decision. The [verification record](docs/VERIFICATION.md)
lists the checks actually performed and their scope. Source filenames and historical table labels
are not a guarantee of the current manuscript's numbering.

## Model usage

```python
import json
from pathlib import Path
from emofilm_cpm.models import make_model

columns = json.loads(Path("reference/columns.json").read_text())
config = dict(hidden_dim=256, n_layers=2, n_heads=8, dropout=0.3)
model, loss, output_key, target_indices = make_model(
    "feeling4_noskip", 400, config, columns,
    revision="leaky_relu_v2_20261015",
)
```

For a historical checkpoint, use its recorded revision, not the example's
revision. The main experiment contains both ReLU and LeakyReLU folds and the
reference tables retain that distinction. Control-7 is selected by confirmed
column names. Unsupported annotation times remain missing rather than repeating
the final observed rating.

## Remaining release stages

The upstream data/atlas acquisition and ROI extraction, production training
launcher, generalized component-route and matched-temporal training workflows,
target-excluded reconstruction and component-pool refit pipeline,
spatial/clustering analysis, and R figure generation will be packaged separately
after their dependency and source-version checks. No placeholder command claims
those stages already run from this checkout. No manuscript or collaborative
document is changed by this repository.

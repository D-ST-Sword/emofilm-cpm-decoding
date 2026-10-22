# emofilm-cpm-decoding
Code for CPM-guided fMRI decoding, cross-component Feeling reconstruction, and cortical and subcortical analyses using the Emo-FilM dataset.

## Reproduce the corrected analyses

This private release provides executable analysis workflows, frozen result tables,
and input schemas and checksums. Data and checkpoints are not hosted in this
repository; authorized collaborators obtain them separately. It uses the
corrected 399-run dataset. Existing weights are loaded without neural retraining;
statistical Ridge refitting is explicit where needed.

Start with [the reproduction guide](docs/REPRODUCE.md). It covers installation,
input configuration, inference, analysis, and comparison with the
reference results. Raw MRI preprocessing and ROI extraction precede the prepared
inputs used by these workflows. Publication figure generation is not part of this release.
No server jobs, downloads or analysis runs start on import.

## Install and verify

From a checkout, with Python 3.11 recommended:

```bash
python3.11 -m venv .venv-reproduction
source .venv-reproduction/bin/activate
python -m pip install -r requirements-reproduction.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
python -m emofilm_cpm.release_check --root .
python -m emofilm_cpm.reference --reference-dir reference
```

The commands above check the code and supplied score tables without downloading
large inputs. The [full workflows](docs/REPRODUCE.md) regenerate predictions and
analyses when the corresponding versioned inputs are supplied. Tests include synthetic model
execution, checkpoint loading, timing, scoring, residualization, and malformed
input rejection.

| Location | Contents |
| --- | --- |
| `src/emofilm_cpm/` | Executable replay and analysis workflows |
| `tests/` | Synthetic regression tests, malformed-input checks and reference checks |
| `reference/main/` | Corrected 399-run, ten-seed main results; 6,300 fold scores |
| `reference/routes/` | Complete four-seed skip/no-skip comparisons, including Feeling comparators |
| `reference/matched_temporal/` | Four-seed cortical/subcortical/combined readout scores |
| `reference/residual/` | Additional strict partial-correlation summaries, distinct from cross-fitted residual R-squared |
| `reference/reconstruction/` | Target-excluded reconstruction, full and four-input readouts |
| `reference/component_pool/` | Full-pool, single-component and leave-one-component-out comparisons |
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

## Scope

The workflows cover frozen decoder inference, architectural and route
comparisons, matched-temporal C/S/C+S readouts, component mean-ablation,
target-excluded reconstruction, component-pool comparisons, spatial profiles,
clustering, behavioral reconstruction, residual inference and peripheral
physiology. Each workflow has its own seed set and input manifest; these are not
interchangeable. Analysis IDs do not depend on manuscript table numbering.

This is a prepared-input reproduction release, not a raw-MRI processing or GPU
training-dispatch release. No manuscript or collaborative document is changed.

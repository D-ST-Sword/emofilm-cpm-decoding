# emofilm-cpm-decoding
Code and reference results for CPM-guided fMRI decoding and cross-component
Feeling reconstruction using the Emo-FilM dataset.

## Overview

The analyses examine Feeling's relationship to the other components of the
Component Process Model (CPM). They include comparisons of decoding architectures,
reconstruction from other component outputs, cortical and subcortical association
profiles, and statistical evaluation.

The workflows start from prepared ROI time series and annotations, or saved
predictions, and use pretrained weights for neural inference. They cover the
399 participant-film runs used in the analyses.

Pretrained weights have not yet been uploaded because of their size. Prepared
data and prediction arrays are also not included. The code tests and checks of
the included result tables can be run from this repository alone; full inference
and analysis require the corresponding input files.

## Getting started

See the [reproduction guide](docs/REPRODUCE.md) for installation, input
configuration, and commands for each analysis. From a repository checkout,
using Python 3.11:

```bash
python3.11 -m venv .venv-reproduction
source .venv-reproduction/bin/activate
python -m pip install -r requirements-reproduction.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
python -m emofilm_cpm.release_check --root .
python -m emofilm_cpm.reference --reference-dir reference
```

These commands run the automated tests, check file integrity, and recompute
summary statistics from the included score tables. The tests cover model
execution, checkpoint loading, timing, scoring, and residualization using small
test inputs.

## Repository contents

| Location | Contents |
| --- | --- |
| `src/emofilm_cpm/` | Models, inference workflows, and statistical analyses |
| `tests/` | Tests of models, analysis functions, inputs, and reference results |
| `reference/main/` | Ten-seed main results from 399 runs; 6,300 fold scores |
| `reference/routes/` | Four-seed skip/no-skip comparisons, including Feeling comparators |
| `reference/matched_temporal/` | Four-seed cortical/subcortical/combined readout scores |
| `reference/residual/` | Additional Feeling partial-correlation analyses |
| `reference/reconstruction/` | Target-excluded reconstruction, full and four-input readouts |
| `reference/component_pool/` | Full-pool, single-component and leave-one-component-out comparisons |
| `provenance/` | Source records, input descriptions, and file checksums |

The [analysis definitions](docs/ANALYSES.md) describe the seed sets, evaluation
metrics, statistical comparisons, and model variants. The
[reproducibility checks](docs/VERIFICATION.md) summarize tests against the
original results. See [data and model access](docs/DATA_AND_ACCESS.md) for source
datasets, required inputs, and licensing status.

## Model usage

The model factory constructs an architecture with the specified target columns
and activation function. For example:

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

This example constructs a model; it does not load pretrained weights. For
inference from a checkpoint, use the corresponding workflow in the reproduction
guide. Each checkpoint records its activation variant, including ReLU or
LeakyReLU, which the inference workflow uses when constructing the model.

## Analysis inputs

The workflows cover decoder inference, architectural and route comparisons,
matched-temporal cortical/subcortical readouts, component mean-ablation,
target-excluded reconstruction, component-pool comparisons, spatial profiles,
clustering, behavioral reconstruction, residual analysis, and peripheral
physiology. Each analysis has a specified seed set and input manifest.

The [upstream preparation workflow](docs/UPSTREAM.md) extracts ROI signals from
the dataset's preprocessed MNI BOLD derivatives and constructs aligned inputs.
MRI preprocessing from raw images is provided by the dataset authors. Neural inference
uses existing model weights; the behavioral and physiology workflows also fit
the statistical Ridge models described in the guide. Figure-generation scripts
are not included at present.

## License

Copyright (c) 2026 Jiahao Qin and contributors.

This project is licensed under the [GNU General Public License version 3
only](LICENSE.txt) (`GPL-3.0-only`). External datasets and atlases retain their
original licenses. See
[data and model access](docs/DATA_AND_ACCESS.md) for information about inputs
and pretrained weights, which are distributed separately.

# Data and model access

## Source datasets

- fMRI and peripheral physiology: [OpenNeuro ds004892](https://openneuro.org/datasets/ds004892).
- Independent annotations: [OpenNeuro ds004872](https://openneuro.org/datasets/ds004872).
- [Dataset description](https://doi.org/10.1038/s41597-025-04803-5).

This study reanalyses released data, starting from official preprocessed BOLD.
Dataset and atlas access/licensing terms remain those of their providers.

## Included

Current model/training definitions, downstream numerical functions, result
tables, cohort identities, figure source tables, synthetic tests and SHA256
manifests. The current snapshot is `reference/420/`; older results are explicitly
separated under `reference/legacy399/`.

## Not included

Prepared ROI/window arrays, complete predictions, neural checkpoints, fitted
readout maps and publication-layout scripts are not hosted here. There is no
public download endpoint for these prepared artifacts yet. OpenNeuro source data
alone are not the sealed input bundle required by `current420.run`. Repository
checks do not establish full end-to-end reproduction from source MRI.

The current input identity and SHA seal are pinned in `current420/policy.py`;
cohort dimensions are in `reference/420/cohort/`. Do not use the 399-run input
registry for the current manuscript. See [preparation scope](UPSTREAM.md).

## License

Code is GPL-3.0-only. This does not change the licenses of Emo-FilM, MRI atlases
or other third-party materials.

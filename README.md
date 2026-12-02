# Emo-FilM CPM decoding

Code and reference results for CPM-guided fMRI decoding and cross-component
Feeling reconstruction. The current manuscript uses **420 participant-film runs**
(30 participants, 14 films) and **10 neural initializations**:
`0, 1, 2, 3, 4, 5, 42, 123, 456, 789`.

## Quick check

Use Python 3.11 from a repository checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[models,analyses,upstream]'
python -m emofilm_cpm.current420.verify --root .
python -m unittest discover -s tests -v
```

Verification checks the included file identities, complete seed/subject grids
and saved-score summaries. It does not train models or regenerate inference.
Pinned analysis dependencies are in `requirements-reproduction.txt`.

## Reproduction

- [Commands and inputs](docs/REPRODUCE.md)
- [Analysis definitions and results](docs/ANALYSES.md)
- [Data and model access](docs/DATA_AND_ACCESS.md)

Current code: `src/emofilm_cpm/current420/`; results: `reference/420/`;
source/file identities: `provenance/submission420.json`. The snapshot includes
the final seed-4 source replacements. Earlier 399-run results and guides remain
in `reference/legacy399/` and `docs/legacy399/`, not as current results.

Prepared MRI inputs, prediction arrays and pretrained weights are not included.
Full model reproduction requires them; the reference-table checks and synthetic
tests can run without them.

## License

[GPL-3.0-only](LICENSE.txt). External datasets and atlases retain their own licenses.

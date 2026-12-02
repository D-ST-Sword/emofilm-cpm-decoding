# Verification scope

```bash
python -m emofilm_cpm.current420.verify --root .
python -m unittest discover -s tests -v
python -m emofilm_cpm.release_check --root .
```

The current verifier checks SHA256 identities for 95 saved tables/cohort files
and recorded source modules. It checks the cohort, exact main/route/matched grids,
mean-ablation coverage, seed/participant aggregation, means, SDs, t-based CIs,
paired tests and applicable Holm corrections. Saved bootstrap intervals are not
redrawn.

Scientific modules record their original source hashes and whether function/class
ASTs were retained. Adaptations include package-relative imports, the accepted
ten-seed axis and replacement of machine-specific entry points. Scientific
formulas and saved results are not retuned during packaging.

Synthetic tests cover model execution and failure cases. They do not retrain
manuscript models, establish new cross-hardware parity or constitute independent
scientific review. Large-input/checkpoint access and raw-to-final reproduction
are distinct from these checks.

Archived 399-run regression checks remain available:

```bash
python -m emofilm_cpm.reference --reference-dir reference/legacy399
```

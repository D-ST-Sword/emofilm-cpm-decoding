# Data and access

This is a private development repository. No public release, DOI, manuscript
acceptance, open-source license, or permission to redistribute upstream data
is implied by its existence.

The `reference/` CSVs contain frozen derived model scores. Some include the
public dataset's pseudonymous subject identifiers so that participant matching
and paired tests can be checked. They do not contain names, contact details,
raw MRI, peripheral recordings, rating time series, model weights, or full
neural prediction arrays. Seeds and film-level summaries are analysis records.

Before changing the repository to public, the authors should confirm the code
license, attribution, dataset and atlas redistribution terms, and the exact
reference tables approved for public distribution. No LICENSE file is supplied
until a license is selected. Do not copy a license from an unrelated project.

Large inputs are not uploaded to this repository or its GitHub releases.
Authorized collaborators can obtain the versioned inputs separately from the
authors, following the layout in [REPRODUCE.md](REPRODUCE.md). The input manifest
records file counts and trusted per-pack manifest checksums. Each pack lists
per-file SHA256 checksums. These separate inputs contain derived ROI time series, aligned
ratings, physiological features, held-out predictions, readout coefficients and
frozen checkpoints. They do not include raw scans, film clips, personal contact
details or server credentials. Historical path strings in original checkpoint
metadata are provenance only, never required runtime paths.

The public Emo-FilM repositories are
[annotations (ds004872)](https://openneuro.org/datasets/ds004872) and
[imaging and physiology (ds004892)](https://openneuro.org/datasets/ds004892).
Use the prepared release inputs for the exact corrected analysis reproduced
here; acquiring a new dataset snapshot is not equivalent to those frozen inputs.

The repository ignores checkpoints, arrays, medical image formats, environment
files, private keys, local outputs and virtual environments from Git. Ignore rules are
supplemented by an explicit content scan and staged-file review before pushes;
they are not a substitute for inspecting new files.

The release gate is `python -m emofilm_cpm.release_check --root . --staged`.
It requires the complete indexed payload to match the inspected working-tree
bytes and file modes, and verifies the sealed file inventory. Update the seal
only after reviewing intentional changes; do not refresh it merely to bypass a
failed check. The scanner checks a defined set of common patterns, not every
possible credential format.

Reference files retain their original bytes, including CSV line endings.
Git attributes disable newline conversion for these files so their recorded
source checksums remain valid across operating systems.

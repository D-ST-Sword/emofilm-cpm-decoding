# Input preparation scope

The 420-run analysis starts from official preprocessed MNI-space BOLD and
released consensus annotations. It adds ROI extraction, within-run detrending,
filtering and standardization, and film-time alignment. Decoding and HRF spatial
analyses use different temporal supports, as described in the manuscript.

`reference/420/cohort/` records run IDs, target ordering, fold partitions and
window layout. `current420.release.Release` verifies the original full420 seal
before loading data. The bundle contains per-run inputs and window arrays
`fmri421`, `targets`, `run_index`, `start_tr` and `subject_code`.

Expected shapes are `(42539,20,421)` for fMRI and `(42539,20,50)` for targets
(37 component items and 13 emotions).

Top-level `upstream`, `upstream_clocks`, `upstream_roi` and `upstream_prepare`
retain their historical 399-run input identities. They are not a complete
420-run preparation pipeline. A portable full420 raw-to-bundle export and public
large-artifact download are not included in this release. Raw MRI, film files
and private operational material are not redistributed here.

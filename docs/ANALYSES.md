# Current analysis definitions

The cohort is 30 participants x 14 films = 420 runs. Decoding uses 42,539
within-run 20-TR windows, stride 5 TRs and a 4-TR (5.2-s) annotation offset.
Spatial maps instead use HRF-convolved annotations. Inputs have 400 cortical
ROIs or 421 ROIs including 21 subcortical/upper-midbrain regions.

Neural seeds are `0,1,2,3,4,5,42,123,456,789`. Initializations are not independent
participants. Main paired tests use seed-averaged participant scores (n=30);
reconstruction uses the declared equal-film hierarchy (n=14).

| Folder in `reference/420/` | Scope |
| --- | --- |
| `main` | 21 configurations x 10 seeds x 30 participants = 6,300 folds |
| `routes` | 24 configurations x 10 x 30 = 7,200 folds; 2,400 shared with main |
| `feeling_features` | 13,200 feature-fold scores |
| `temporal` | 15,000 fold/sampling scores; native, 5-, 10-, 20- and 40-TR sampling |
| `mean_ablation` | 1,200 model folds x four replacements = 4,800 reliance rows |
| `matched` | 300 source folds, 620 unique heads; 1,800 C/S/CS scores across two Feeling definitions |
| `reconstruction` / `component_pool` | Ten-seed target-excluded neural outputs and annotation comparisons |
| `spatial_behavior` | HRF spatial maps, feature/emotion associations, clustering and behavioral Ridge |
| `physiology_ridge` | S7 CPU Ridge, 402 matched runs; not the separate 900 neural physiology fits |
| `physiology_isc` | Peripheral ISC, direct correlations and window/delay summaries |
| `route_inference` | Saved S9 route/ROI contrasts and participant-level inference |
| `figure_data` / `figure5_data` | NC composite-figure source tables |

## Final source replacements

The snapshot includes 120 seed-4 Feeling no-skip replacements and 30 seed-4
without-Feeling replacements. Main, route, Feeling and temporal results use the
affected final summaries. Matched uses all 300 accepted folds, including the
final 30 without-Feeling sources. File/source identities are in
`provenance/submission420.json`.

## Inference families

- Main/architecture: two-sided paired tests, unadjusted p values.
- Routes: Holm12 per metric; target-minus-Feeling gains: separate Holm16.
- Mean-ablation: bootstrap 20,000, RNG 20261015; Friedman omnibus and Holm3
  Physiology-versus-other contrasts per ROI/Feeling definition.
- Matched C versus CS: bootstrap 20,000, RNG 20261020; Holm2 across Feeling
  definitions. S heads are shared only within a seed and calibration participant.
- Target-excluded asymmetry: four comparisons per source/method, not the
  historical five-comparison family. Pool tests retain separate 5/20/20/4
  families and paired-t/exact-signflip results.
- Peripheral direct correlations: temporal-shift null, Holm20 and pointwise
  participant-bootstrap intervals. Spatial/clustering summaries are descriptive.

Version-specific results are not statistical tests between 399 and 420 runs.
Unchanged rankings or nonsignificance are not evidence of equivalence.

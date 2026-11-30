# CRUW Public-Sequence Transfer Evidence

This directory contains only the paper-facing 12-sequence fit / 4-sequence
Development protocol. Vehicles and cyclists remain in the input as distractors, and
the official CRUW test input is never read.

The current protected results are:

| Expert anchor | Expert AP@0.30 | Protected RVFusion AP@0.30 | Gain |
| --- | ---: | ---: | ---: |
| PB-MHBR | 0.7168 | 0.7319 | +1.51 pp |
| GG-SRRE | 0.7172 | 0.7316 | +1.43 pp |

`protected/` contains the protected causal-guard replays. For the bearing-aligned
RC-ROSNet, CRN, and RCBEVDet comparisons, use `cruw_bearing_aligned.runs` in
the [result contract](../../../contracts/paper_result_contract.json). It identifies
all six independently reloaded checkpoints on the shared Development split.
`public_baselines/` preserves the earlier adaptations for provenance. Those JSON
files are not the bearing-aligned comparator runs used in this release.

The coordinate field called `y` in the implementation is the Radar-H forward
coordinate. The public evidence supports transfer under this contract; it is not an
official CRUW leaderboard result or a multi-target localization claim.

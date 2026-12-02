# DREAM-BEV

Code for **DREAM-BEV: Condition-Routed Radar-Vision Fusion for Human Localization** (IEEE TCSVT submission).

DREAM expands to **Deep Radar Experts for Adaptive Multimodal BEV Localization**;
BEV denotes bird's-eye view.

DREAM-BEV separates radar echo recovery from bounded visual update acceptance:
a lightweight convolutional selector (`MobileNetV3-Small`) routes one of five
specialized radar recovery experts at a delayed segment cadence and withholds
visual admission in dark segments; `RV-BearingNet` outputs calibrated pedestrian
bearing and angular spread from consecutive RGB frames; `RVFusion` scores
bounded lateral offsets against local polar and BEV radar support while holding
the radar-estimated forward coordinate fixed; and a causal consistency gate
restores the active radar expert under sustained cross-modal conflict.

This repository contains the paper's radar, expert, person-encoder, bearing,
CNN policy, fusion, and evaluation code, plus CRUW and CARRADA adaptation entry
points. Raw participant data, checkpoints, cached tensors, and development-search
launchers are excluded. Private frame-level annotations and prediction traces
are supplied on request; their hashes remain in the contracts, and the public
repository does not publish full human-position labels.

This version distributes code, numerical records, and reproduction instructions.
It does not contain the manuscript or supplement, their LaTeX sources, tables,
or rendered figures. The [submission snapshot](https://github.com/Heute2004/DREAM_BEV/tree/tcsvt-submission-20261202)
identifies the 14-page manuscript and 10-page supplement by their SHA-256 hashes
in [the version record](contracts/paper_binding.json). The code and numerical
evidence are unchanged from `v2.6-tcsvt-20261130`.

## Quick start

```bash
python -m pip install -e '.[development]'
python scripts/verify_release.py
python -m pytest tests -q
python scripts/export_paper_results.py --output-dir outputs/paper_results
```

The first check uses only the Python standard library. Exporting archived metrics
does not run a model or read raw Locked Test data. These checks do not reproduce
training from scratch. Three data-dependent tests skip when the on-request
frame manifest is absent; verification reports that missing asset explicitly.

For main Fig. 6 (visual-conflict perturbation sweeps):

```bash
python -m pip install -e '.[figures]'
python scripts/plot_visual_conflict_curves.py
```

Use Linux/CUDA with the `mamba` extra for the archived Mamba-based radar
backbone training configuration. The CPU test suite checks contracts and
components, not published GPU speed. Public-model dependencies are in the
`public` extra. (The active IEEE TCSVT manuscript uses the standalone CNN
selector; earlier third-party notes remain under `third_party/` only
for provenance.)

## Reproduction paths

| Purpose | Entry |
| --- | --- |
| Private-data pipeline | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| Paper-to-code & table/figure mapping | [docs/PAPER_ALIGNMENT.md](docs/PAPER_ALIGNMENT.md) |
| Data and pretrained assets | [docs/DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md) |
| Public-data adaptations | [external/README.md](external/README.md) |
| Public source identities | [THIRD_PARTY.md](THIRD_PARTY.md) |
| Evidence index | [docs/EVIDENCE_INDEX.md](docs/EVIDENCE_INDEX.md) |
| Training selection and stopping | [docs/TRAINING_STOPPING.md](docs/TRAINING_STOPPING.md) |
| Two Development replay records | [docs/DEVELOPMENT_REPLAYS.md](docs/DEVELOPMENT_REPLAYS.md) |

The private synchronized corpus spans **38,700 frames across 129 complete
300-frame sequences**: 26,100 Train frames (87 sequences), 10,200 Development
frames (34 sequences; 9,969 scored after validity filtering), and 2,400 unseen
Locked Test frames (eight sequences), covering sequence-level natural
low-light/nighttime (29 seqs, 8,700 frames), rain/wet (34 seqs, 10,200 frames),
and partial-occlusion scenes (46 seqs, 13,800 frames). Radar input is causal
16-frame RA/RA-MTI; visual evidence uses an eight-frame causal history. Policy
captures are 30 radar frames apart, with a 32-frame availability delay and
identity initialization. Public adaptation protocols are documented separately.

## Availability

Synchronized radar, RGB, and depth recordings will be made available upon
reasonable request, subject to participant privacy requirements. Contact
**scutlab407@163.com** or corresponding author **fengke@scut.edu.cn**. Obtain
public CRUW/CARRADA datasets from their original distributors.

Repository: <https://github.com/Heute2004/DREAM_BEV>. Code and aggregate results
are public; private data and frame-level annotations remain request-based.
See [RIGHTS.md](RIGHTS.md) before redistribution.

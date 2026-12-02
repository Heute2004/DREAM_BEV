# Paper alignment (IEEE TCSVT submission)

The [submission binding](../contracts/paper_binding.json) gives the SHA-256 digests
of the 14-page manuscript and 10-page supplement uploaded to IEEE TCSVT.
The PDFs are private. This metadata update does not change code, checkpoints or results.

## Module-to-code mapping

| Component | Implementation |
| --- | --- |
| Shared causal radar backbone | `src/radar_bev/models/backbones.py`, `scripts/train_radar.py` |
| Five recovery experts (MoE-RN) | `src/radar_bev/models/`, `scripts/train_experts.py` |
| Frozen person proposal encoder | `src/rv_evidence_net/`, `scripts/train_person_encoder.py` |
| Monotonic residual bearing (RV-BearingNet) | `src/rv_bearing_net/monotonic_residual.py`, `scripts/train_bearing.py` |
| Bearing supervision cache | `scripts/build_training_teacher_cache.py` |
| CNN condition selector (MobileNetV3-Small) | `src/condition_policy/`, `scripts/train_rgb_control.py`, `scripts/train_condition_policy.sh` |
| Candidate-local fusion & losses (RVFusion) | `src/rvfusion/lattice_fusion.py`, `src/rvfusion/lattice_losses.py` |
| Delayed segment admission | `src/rvfusion/policy_contract.py`, `src/rvfusion/causal_guard_replay.py` |
| Causal consistency retraction | `src/rvfusion/cross_modal_consistency.py` |
| Locked test evidence | `evidence/causal_consistency_protection/final_tau05/` |
| Operator, routing & occlusion studies | `evidence/active_development_contract/`, `evidence/route_closure_20260819/canonical/` |
| Public dataset transfer | `external/CRUW_PedestrianFusion/`, `external/CARRADA_DREAM_BEV/` |

## Main manuscript (14 pages)

Pages below are numbered within the author-supplied PDFs, not the portal preview.
This index identifies the experiments; it does not redistribute the figures or tables.

| Item | Page | Subject |
| --- | ---: | --- |
| Fig. 1 | 2 | Two-rate localization and a comparison with joint feature fusion on an indoor example. |
| Fig. 2 | 4 | MoE-RN: shared causal radar backbone and five routed recovery experts. |
| Fig. 3 | 5 | RV-BearingNet: monocular bearing and its estimated spread. |
| Fig. 4 | 7 | RVFusion: 41 lateral candidates at fixed forward coordinate, followed by a causal check. |
| Fig. 5 | 10 | Private Development AP@0.30 changes relative to expert radar, by condition and radial range. |
| Fig. 6 | 10 | Development bearing-bias, lag and dropout sweeps; see the [sweep script](../scripts/plot_visual_conflict_curves.py). |
| Fig. 7 | 11 | Private Development examples of radar recovery and accepted lateral updates across five regimes. |
| Fig. 8 | 12 | CRUW Development examples with the PB-MHBR and GG-SRRE radar anchors. |
| Fig. 9 | 12 | Private Development examples of withheld or retracted visual updates and radar fallback. |
| Table I | 4 | Radar recovery operators for the five propagation regimes. |
| Table II | 7 | Overall and condition-specific localization on eight held-out sequences (2,400 frames) with a shared radar anchor. |
| Table III | 8 | CRUW adaptation: 12 fitting sequences, four Development sequences and 1,074 scored frames. The six public-core runs are under `cruw_bearing_aligned.runs` in the [result contract](../contracts/paper_result_contract.json). |
| Table IV | 9 | Route-specific radar recovery on Development. |
| Table V | 9 | Development fusion-operator comparison, including posterior vs. residual under the same anchor and guard. |
| Table VI | 10 | Sequences tagged for partial occlusion: 1,500 Test and 3,600 Development frames. |

## Supplement (10 pages)

| Item | Page | Subject |
| --- | ---: | --- |
| Fig. S1 | 3 | Sensor observations and reviewed tracks for five private Development regimes. |
| Fig. S2 | 5 | Development AP@0.30 across radial ranges and conditions; curves and cell-level comparisons. |
| Fig. S3 | 7 | Test localization-error CDFs, per-sequence update and radar-identity fractions, and paired AP@0.30 changes. |
| Fig. S4 | 8 | Six-frame Development trace showing visual updates and fallback to radar. |
| Fig. S5 | 10 | Private-component training histories and Development checkpoint selection. |
| Fig. S6 | 10 | Adaptation histories of public fusion cores on the private CNN pipeline and two CRUW radar anchors. |
| Table S1 | 2 | Private corpus splits, counted by sequences and frames. |
| Table S2 | 2 | Two-layer localization reference: provenance and coverage. |
| Table S3 | 3 | Development screening of causal radar backbones. |
| Table S4 | 4 | Counterfactual radar expert assignments across routes. |
| Table S5 | 4 | Routing, expert capacity and constructed transitions without a state reset. |
| Table S6 | 5 | Bearing-aligned public fusion cores on the private CNN Development pipeline. |
| Table S7 | 6 | CARRADA single-pedestrian radar-only transfer; not a multimodal fusion test. |
| Table S8 | 6 | Monocular metric-depth coordinate control on private Test sequences. |
| Table S9 | 7 | Test localization by propagation regime. |
| Table S10 | 7 | Test routing, rejections, accepted visual updates and radar fallback. |
| Table S11 | 7 | Frozen CNN pipeline with posterior-mean decoding on Development and Test. |
| Table S12 | 8 | Convolutional condition selectors compared with downstream components fixed. |
| Table S13 | 8 | RV-BearingNet causal input-window comparison on Development. |
| Table S14 | 8 | Selected operating points from Development visual-conflict replay. |
| Table S15 | 9 | Development acceptance rules: instantaneous vs. signed moving-average checks. |
| Table S16 | 9 | Development checkpoint selection and training stopping epochs. |

## Key frozen contract numbers

- Locked 2,400-frame Test AP@0.30: **0.7992** (`0.7992337413`) for condition-routed
  expert radar vs. **0.8359** (`0.8359054290`) for complete protected DREAM-BEV
  (`+3.67` pp; 10,000-draw sequence bootstrap 95% CI `[+0.59, +7.38]` pp;
  P90 error `0.3228 m -> 0.3081 m`).
- Relative to bearing-aligned public fusion adaptations on the same radar anchor
  (without segment gating or causal fallback), the complete protected system
  leads the strongest comparator (RCBEVDet, `0.8032`) by `+3.27` pp at AP@0.30
  while RCBEVDet attains higher coarse AP@0.50 (`0.9925` vs. `0.9881`).
- Across the five test sequences containing partial occlusion (1,500 frames),
  AP@0.30 improves from `0.8181` to `0.8558` with `1/1,500` (`0.07%`) all-frame
  and `1/580` (`0.17%`) accepted-frame $>5$-cm harm; on the two low-light test
  sequences (600 frames), DREAM-BEV holds exact `0.8617` radar accuracy.
- Controlled RV-BearingNet causal-window ablation on Development
  ($T_{\mathrm{V}}\in\{1,2,4,8,16\}$, Supplement Section S6): single-frame
  $T_{\mathrm{V}}=1$ attains `1.506°` MAE / `3.253°` P90 / `0.469 m` lateral P90
  (vs. `3.264°` MAE from the monotonic prior alone), while $T_{\mathrm{V}}=8$
  attains the lowest overall angular P90 (`3.212°`; `3.475°` vs. `3.629°` across
  common-valid frames in partial-occlusion Development sequences), tightens
  lateral P90 to `0.452 m` (`0.441 m` at $T_{\mathrm{V}}=16$), and bridges eight
  transient missed-detection frames (`5,226 -> 5,234` valid frames).
- Private guard uses $\alpha=0.10, \tau=0.50$; CRUW uses its separately
  calibrated threshold $\tau=0.80$. Do not substitute guard or decoder settings
  across datasets.

The common-input discrete-operator study (`0.7742` clean AP@0.30), controlled
conflict replay (`0.7752`), and complete end-to-end CNN pipeline (`0.7738`) are
distinct frozen Development protocols detailed in [DEVELOPMENT_REPLAYS.md](DEVELOPMENT_REPLAYS.md).
Updated checkpoint selection and stopping histories—including all 71 formal
epochs of the bearing-aligned patience-5 public fusion runs, the RV-BearingNet
$T_{\mathrm{V}}\in\{1,2,4,8,16\}$ sweep, and the RVFusion Development selection
metric $J_{\mathrm{O}}$—are documented in [TRAINING_STOPPING.md](TRAINING_STOPPING.md).

DREAM denotes Deep Radar Experts for Adaptive Multimodal BEV Localization;
BEV denotes bird's-eye view. Exact manuscript and supplement SHA-256 bindings
are stored in `contracts/paper_binding.json`.

# Paper alignment (IEEE TCSVT submission)

The source release is bound to the 14-page IEEE TCSVT manuscript and 9-page
supplementary material identified in `contracts/paper_binding.json`. Packaging
does not select a different checkpoint or change locked predictions.
The SHA-256 values identify private documents; no manuscript files are distributed.

## Module-to-code mapping

| Component | Implementation |
| --- | --- |
| Shared causal radar backbone | `src/radar_bev/models/backbones.py`, `scripts/train_radar.py` |
| Five recovery experts (MoE-RN) | `src/radar_bev/models/`, `scripts/train_experts.py` |
| Frozen person proposal encoder | `src/rv_evidence_net/`, `scripts/train_person_encoder.py` |
| Monotonic residual bearing (RV-BearingNet) | `src/rv_bearing_net/monotonic_residual.py`, `scripts/train_bearing.py` |
| Bearing supervision cache | `scripts/build_training_teacher_cache.py` |
| CNN condition selector (MobileNetV3-Small) | `src/condition_policy/`, `train_rgb_control.py`, `train_condition_policy.sh` |
| Candidate-local fusion & losses (RVFusion) | `src/rvfusion/lattice_fusion.py`, `src/rvfusion/lattice_losses.py` |
| Delayed segment admission | `policy_contract.py`, `causal_guard_replay.py` |
| Causal consistency retraction | `src/rvfusion/cross_modal_consistency.py` |
| Locked test evidence | `evidence/causal_consistency_protection/final_tau05/` |
| Operator, routing & occlusion studies | `evidence/active_development_contract/`, `evidence/route_closure_20260819/canonical/` |
| Public dataset transfer | `external/CRUW_PedestrianFusion/`, `external/CARRADA_DREAM_BEV/` |

## Main manuscript figure and table map (14 pages)

| Manuscript Item | Description / Scope |
| --- | --- |
| Fig. 1 | Overview comparing adapted joint feature-level 2D fusion (schematic) vs. DREAM-BEV two-rate retractable pipeline on real indoor-clutter frames |
| Fig. 2 | Condition-routed five-expert radar recovery architecture (MoE-RN) |
| Fig. 3 | Bearing-oriented visual module architecture (RV-BearingNet) |
| Fig. 4 | Candidate-local lateral fusion architecture (RVFusion) |
| Fig. 5 | Visual-conflict sweeps (bearing bias, lag, dropout) via `scripts/plot_visual_conflict_curves.py` |
| Fig. 6 | Qualitative recovery and refinement across all five propagation regimes |
| Fig. 7 | Qualitative withheld updates and operational boundaries |
| Table I | Five specialized radar recovery operators across propagation regimes |
| Table II | Private 38,700-frame corpus (129 300-frame sequences) and split protocol |
| Table III | Locked 2,400-frame Test localization (Panel A overall; Panel B stratified by real sequence-level low-light, rain, partial occlusion, and clear tags) |
| Table IV | CRUW bearing-aligned adaptation (12 fitting and four development sequences; PB-MHBR and GG-SRRE). The six public-head results and checkpoint hashes are under `cruw_bearing_aligned.runs` in the [result contract](../contracts/paper_result_contract.json). |
| Table V | Per-regime expert radar recovery gains on Development |
| Table VI | Cross-route counterfactual expert ablation |
| Table VII | Conditioned allocation vs. fixed/random/uniform routing and universal capacity controls |
| Table VIII | Fusion operator and gating-role ablation (posterior vs. compact residual head under identical anchors and guard) |
| Table IX | Multi-metric fusion comparison across sequences containing partial occlusion on Test (5 seqs, 1,500 frames) and Development (12 seqs, 3,600 frames) |
| Table X | Sensitivity comparison of signed EMA guard vs. instantaneous gating rules |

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

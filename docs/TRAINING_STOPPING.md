# Training selection and stopping (aligned with Supplement Sections S6 & S8)

Checkpoint selection across all trained stages follows early stopping on the
Development split: each validation improvement resets the patience counter,
training stops after $n$ consecutive non-improving epochs, and the highest-scoring
checkpoint is retained and verified by reload + SHA-256 checksum.

## A. Frozen DREAM-BEV stages and universal capacity controls (private)

| Component | Development selection criterion | Patience ($n$) | Best / stop epoch |
| --- | --- | ---: | ---: |
| Shared causal radar backbone | AP@0.50, maximize | 3 | 3 / 6 |
| CLOR / TECS / LTGE-CEN / GG-SRRE | Route AP@0.30, maximize | 4 | 6/3/1/3 / 10/7/5/7 |
| RV-BearingNet ($T_{\mathrm{V}}=8$) | $\mathrm{MAE}_x + 0.01\,\mathrm{P90}_\theta$, minimize | 4 | 7 / 11 |
| RVFusion candidate stage | Label-assisted candidate score $J_{\mathrm{O}}$, maximize | 3 | 1 / 4 |
| Universal active / bank controls | AP@0.30, maximize | 4 | 5 / 9 and 7 / 11 |
| CNN selector (MobileNetV3-Small) | Mean four-task macro-F1, maximize | -- | 16 (retained) |

PB-MHBR operates as a non-parametric causal coordinate-hypothesis reranker
without gradient optimization epochs.

### RVFusion Development selection metric ($J_{\mathrm{O}}$)

During candidate-stage training, RVFusion ranks Development checkpoints using
the label-assisted candidate-proposal score (Supplement Section S8):

$$
J_{\mathrm{O}} = \mathrm{AP}_{0.30}(\hat{\mathbf{p}}^{\mathrm{O}})
  - 0.10\,\mathrm{Mean}(\hat{\mathbf{p}}^{\mathrm{O}})
  - 0.05\,\mathrm{P90}(\hat{\mathbf{p}}^{\mathrm{O}}),
$$

where $\hat{\mathbf{p}}_t^{\mathrm{O}}$ selects the highest-scoring non-reference
candidate when its Euclidean error improves over the radar anchor by more than
$10^{-6}\text{ m}$ and retains the radar anchor otherwise. $J_{\mathrm{O}}$ is
used solely to select the frozen RVFusion candidate checkpoint on Development
(epoch 1 of the 4-epoch trajectory, $n=3$); online deployment and Test evaluation
execute the fixed causal readout, selector eligibility, and sensor-driven guard
with zero reference-label feedback.

## B. RV-BearingNet causal-window ablation on Development (Supplement Section S6)

All five windows train under identical frozen proposals, monotonic prior, seed
`20260730`, and two-stage training (Train/Development only; zero Locked Test
reads), with $T_{\mathrm{V}}=1$ resetting hidden state at every frame and
$T_{\mathrm{V}}=8$ reproducing the archived frozen metrics (`1.5075° / 3.2115°`,
best/stop `7/11`) identically:

| Window | Valid frames ($n_{\mathrm{val}}$) | MAE$_\theta$ | P90$_\theta$ | MAE$_x$ (m) | P90$_x$ (m) | Occl. P90$_\theta$ ($n=1,800$) | Best / stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior only | 5,226 | 3.264° | 6.297° | 0.440 | 1.013 | -- | -- |
| $T_{\mathrm{V}}=1$ | 5,226 | 1.506° | 3.253° | 0.209 | 0.469 | 3.629° | 7 / 11 |
| $T_{\mathrm{V}}=2$ | 5,230 | 1.520° | 3.252° | 0.211 | 0.483 | 3.658° | 5 / 9 |
| $T_{\mathrm{V}}=4$ | 5,234 | 1.515° | 3.252° | 0.211 | 0.472 | 3.587° | 7 / 11 |
| $T_{\mathrm{V}}=8$ (ours) | 5,234 | 1.507° | **3.212°** | 0.209 | 0.452 | **3.475°** | 7 / 11 |
| $T_{\mathrm{V}}=16$ | 5,234 | 1.511° | 3.236° | 0.210 | **0.441** | 3.502° | 7 / 11 |

## C. Bearing-aligned public fusion adaptations (main Tables II and III; supplementary Table S6 and Fig. S6)

All three adapted public fusion cores (`RC-ROSNet`, `CRN`, `RCBEVDet`) consume
identical bearing-aligned `RV-BearingNet` inputs in metric BEV coordinates and
optimize with AdamW (`lr=3e-4`, weight decay `1e-4`, batch size `2`, cosine
decay, **maximum 20 epochs**, **patience $n=5$** on actual decoded Development
AP@0.30 without any acceptance oracle), totaling **71 formal training epochs**
across all nine runs:

| Group & Method | Development selection criterion | Patience ($n$) | Best / stop epoch | Dev AP@0.30 |
| --- | --- | ---: | ---: | ---: |
| **Private CNN** — RC-ROSNet adapted | Decoded AP@0.30, maximize | 5 | 1 / 6 | 0.7604 |
| **Private CNN** — CRN adapted | Decoded AP@0.30, maximize | 5 | 4 / 9 | 0.7576 |
| **Private CNN** — RCBEVDet adapted | Decoded AP@0.30, maximize | 5 | 9 / 14 | 0.7513 |
| **CRUW PB-MHBR** — RC-ROSNet adapted | Decoded AP@0.30, maximize | 5 | 1 / 6 | 0.7167 |
| **CRUW PB-MHBR** — CRN adapted | Decoded AP@0.30, maximize | 5 | 3 / 8 | 0.7186 |
| **CRUW PB-MHBR** — RCBEVDet adapted | Decoded AP@0.30, maximize | 5 | 3 / 8 | 0.7298 |
| **CRUW GG-SRRE** — RC-ROSNet adapted | Decoded AP@0.30, maximize | 5 | 1 / 6 | 0.7201 |
| **CRUW GG-SRRE** — CRN adapted | Decoded AP@0.30, maximize | 5 | 2 / 7 | 0.7173 |
| **CRUW GG-SRRE** — RCBEVDet adapted | Decoded AP@0.30, maximize | 5 | 2 / 7 | 0.7133 |

The [result contract](../contracts/paper_result_contract.json) records each CRUW
head's full-precision AP@0.30 on independent reload, best and final epochs, and
the SHA-256 of its checkpoint and training report. For GG-SRRE / RC-ROSNet,
the bearing-aligned run selected epoch 1 (AP@0.30 = 0.7201242128771457).
The epoch-5 record in `evidence/public_sequence_transfer/cruw/public_baselines/`
comes from the earlier adaptation; it is not the run reported here.

The three Private CNN best checkpoints (`ep1`, `ep4`, `ep9`) are evaluated once
in read-only forward mode on the 2,400 unseen Locked Test frames reported in
main Table II. Frozen protected RVFusion is reported as the fixed reference
without claiming identical historical optimization schedules.

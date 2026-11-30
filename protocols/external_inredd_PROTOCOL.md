# Frozen protocol: external test on InReDD-Dataset-PAN924

**Version 1.0, fixed on 6 November 2026, before any access to the data.**
Data access was requested on PhysioNet on 6 November 2026 (status: pending). Nothing below may change after the data
arrive. Any deviation is reported in the paper as a deviation, with the reason.

## 1. Purpose

A confirmatory test, on a site and country never used in development, of:
- the gap-aware alignment;
- the risk-controlled automatic filling;
- the post-hoc YOLO26m-evidence extension.

The data are used once, for testing only: no training, fitting, threshold choice or model selection.

## 2. Data

- **Dataset:** InReDD-Dataset-PAN924 v1.0.0 (PhysioNet, doi:10.13026/r5nt-we67), 924 panoramic radiographs.
- **Site:** School of Dentistry of Ribeirão Preto (FORP-USP), Brazil.
- **Reference:** FDI-numbered tooth boxes and condition labels, by forced consensus of three dentomaxillofacial radiologists.
- **Access terms:** used under the PhysioNet Contributor Review Health DUA 1.5.0. The data are not redistributed.
- **Exclusion:** none of the 213 reader-study images is involved (they are a different cohort).

## 3. Reference conversion (`scripts/convert_inredd.py`, sha256 `79982bbe…b873`)

**FDI codes**
- Codes 11–48 are permanent teeth.
- Codes 51–85 are deciduous teeth; images containing any are **excluded and counted**.
- Any other code is an unnumbered structure.

**Occupancy of each FDI box**
- Taken from condition boxes matched by IoU ≥ 0.5.
- **Im** → implant; **P** → pontic; **Rr** → residual root.
- All other condition labels → natural tooth.
- Precedence: implant > pontic > residual root > natural.

**Unmatched condition boxes**
- An unmatched Im, P or Rr box becomes an unnumbered structure.

**Absence and full referencing**
- In a fully referenced image, a position without an FDI box is **absent**.
- Fully referenced means every structure is numbered and no FDI number is duplicated. The evaluator decides this exactly as for the other test sets; non-fully-referenced images enter only position-level endpoints.

**Unrecognised labels**
- The converter stops on any label name not listed above. Such a case is resolved by adding the label to this protocol as a dated deviation, before any model output is seen.

**Image decoding**
- 16-bit images are min–max scaled to 8 bits; otherwise images are converted with PIL to RGB, as in development.

## 4. Near-duplicate check (`scripts/near_duplicate_check.py`, sha256 `44e84959…246b`)

- **Method:** a 64-bit DCT perceptual hash of every external image against every development image (unified COCO v0.1.0, Karachi, both dentist batches).
- **Candidates:** pairs with Hamming distance ≤ 8 are inspected visually.
- **Exclusion:** confirmed duplicates are excluded before scoring and reported.

## 5. Frozen models and values

| Item | Value | sha256 |
|---|---|---|
| Slot chart model | `slot_chart_v1_heldout_cached_hash/latest.pt` | `2415af6a…d349` |
| Tooth-appearance classifier | `contextual_fdi_v1_heldout/latest.pt` | `8b9dc59c…56f0` |
| Frozen encoder (DINOv2 ViT-S/14) | `anatomical_graph_v1_heldout/.../latest.pt` | `f43e602c…3b67` |
| Gap-aware alignment C (11 weights) | `gap_alignment_params.pt` | `2cca8dd5…2d91` |
| No-gap alignment B | `ablations.json` → `B_learned_no_gap` | `9df18530…8845` |
| Structure detector | `b4_maskrcnn_r50_structure_heldout_exhaustive/epoch_030.pt` | `576714ea…f912` |
| YOLO26m (32 FDI classes) | `fdi32_yolo26m/weights/best.pt` | `ecb78ff8…e110` |
| Fusion | β = 1.5, γ = 8 | — |
| YOLO26m evidence | β = 4 | — |
| Score thresholds (end to end) | C 0.8; fusion 0.6; C + YOLO 0.6; YOLO26m 0.3 | — |
| Detector protocol | class-agnostic NMS 0.7, matching IoU 0.5, minimum score 0.05 | — |
| Risk-controlled thresholds λ̂ (internal calibration half) | CRC position α = 0.02: 0.906; α = 0.05: 0.506; LTT FDP α = 0.05 (δ = 0.1): 0.948; chart CRC α = 0.05: 0.988; α = 0.10: 0.948 | — |

Evaluation code (`ana/evaluate_external.py`, sha256 `89156035…0c42`) uses:

| File | sha256 |
|---|---|
| `lib.py` | `63690727…7587` |
| `yolo_evidence.py` | `34581806…e1d7` |
| `risk_revision_lib.py` | `446d38c2…6e3f` |
| `evaluate_detector_charts.py` | `5fd3210d…94c6` |
| `gap_alignment.py` | `0f32a79c…1c57` |
| `detect_chart_sets.py` | `993075c6…ba70` |
| `detect_chart_sets_fullscores.py` | `87c1a0ca…24ff` |

**Dry run:** on the dentist set (already analysed), the script reproduced every published number exactly:
- reference boxes, fully correct charts: C 70.1%, fusion 49.4%;
- end to end, fully correct / per-tooth: C 45.5%; C + YOLO 41.6% / 92.0%; YOLO26m 35.1% / 92.4%;
- risk control at α = 0.05: 5.3% error per assessable position;
- site recalibration with k = 40: 2.8%.

## 6. Endpoints and analyses

**Primary endpoint:** fully correct charts among fully referenced radiographs, with reference boxes, for the gap-aware alignment C.

**Primary hypotheses** (two-sided exact McNemar tests on discordant radiographs; Holm correction over the two; α = 0.05):
- **H1:** C differs from appearance fusion.
- **H2:** C differs from the same alignment without the gap term (B).

**Secondary analyses** (95% paired-bootstrap intervals, 5,000 resamples, seed 20261103; exact McNemar tests reported without correction):

| | Comparison | Measure |
|---|---|---|
| S1 | End to end: C (structure-detector boxes) vs YOLO26m's own chart | Slot accuracy and fully correct charts |
| S2 | End to end: C + YOLO26m evidence vs YOLO26m | Non-inferiority of slot accuracy, margin −1.0 percentage point (lower bound of the paired 95% CI > −0.01), and fully correct charts |
| S3 | Reference boxes: C + YOLO26m evidence vs C | Slot accuracy and fully correct charts |
| S4 | End to end: C vs fusion | Slot accuracy and fully correct charts |
| S5 | Risk control with the frozen thresholds above (C, reference boxes) | Error per assessable position, error among filled positions, charts with any automatic error, coverage |
| S6 | Site recalibration: k ∈ {40, 80} local radiographs, 500 random draws, seed 20261106, CRC position α ∈ {0.02, 0.05} | Mean realised error, share of draws above the target, coverage |
| S7 | Occupancy: per-state sensitivity and specificity of C (reference boxes), for each state with support ≥ 10 positions | Implants, pontics and residual roots are the states not validated so far |

**Descriptive:** the per-image error counts of the main paper (false absent, false present, wrong number or state, ordering violations).

## 7. Execution

1. Download the data. Run `scripts/run_external_inredd.ps1` on the GPU PC (convert, duplicate check, two detectors; inference only).
2. Mark confirmed duplicates in `near_duplicates.csv`.
3. Run `ana/evaluate_external.py` once. It refuses to overwrite `results.json`.
4. Report every endpoint above, whatever the result.

## 8. Timestamp

Record the sha256 of this file in the project log, and register it publicly (for example on OSF Registries, or as a
tagged commit in the public code repository) before the data are downloaded.

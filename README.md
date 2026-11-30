# Gap-aware alignment decoding for whole-chart FDI charting

Code accompanying the manuscript *Gap-Aware Alignment Decoding for Whole-Chart FDI Charting of Panoramic Radiographs*. This repository contains code, configurations, frozen alignment weights and the analysis scripts behind
every reported number. It contains **no images, annotations or model checkpoints** from the third-party datasets.

## Contents

| Path | What it is |
|---|---|
| `src/opg_radchart/` | Only the modules this paper uses: dataset adapters and the canonical COCO export (`data/`, `datasets/`), slot-query chart model and decoders (`models/anatomy_decoder/`, including `gap_alignment.py`), structure/FDI Mask R-CNN builder (`models/segmenter/`), conformal risk control and Learn-then-Test (`calibration/`), chart metrics and paired statistics (`evaluation/`) |
| `scripts/` | Data conversion, audits and splits; training of the slot model, appearance classifier, structure detector and 32-class FDI baselines; detection and end-to-end evaluation; risk control; figure scripts for Figures 1-8 and S1-S2 (`scripts/figures/`) |
| `configs/` | The configurations used in the paper (listed below) |
| `tests/` | Unit tests for the included modules (`python -m pytest -q`) |
| `analysis/` | Scripts behind the reported analyses (ablations, gap vs no gap, sensitivity, subgroups, denominators, risk quantities and repeated splits, site recalibration, decoding of 32-class detectors, YOLO26m boxes and evidence, external-test evaluation, the tempered hand-tuned rule (`temp_rule.py`), risk control calibrated on validation (`risk_valcal.py`), wider threshold grids (`grid_ext.py`, `yolo_t01_paired.py`), the alignment's fitting flow (`fit_flow.py`), the detection-aware alignment check (`det_align_selection.py`); `analysis/reference_audit/` builds and scores the blinded reference audit); `analysis/fusion/` chooses the fusion comparator's beta and gamma on validation |
| `frozen/gap_alignment_params.pt` | The selected alignment (variant C): 11 weights, fitted on the validation partition |
| `frozen/ablations.json` | Fitted weights of every ablation variant, including B (no gap term) |
| `protocols/external_inredd_PROTOCOL.md` | Frozen protocol of the external test on InReDD-PAN924, fixed before data access |
| `protocols/external_inredd_DEVIATIONS.md` | Deviations recorded after download and before any model was run |

## Gap-aware alignment in brief

For one jaw with `m` teeth sorted left to right, the alignment matches teeth to the 16 FDI positions with strictly
increasing positions. A skipped position is absent, and an unmatched tooth is left out. The score adds:
- slot-model, classifier and occupancy evidence for matches;
- absence evidence for skipped positions;
- an insertion penalty and an end-absence term;
- the gap term: a squared mismatch between the space between consecutive matched teeth, in median tooth widths, and
  the learned widths of the skipped tooth types.

The best chart, `log Z` and the exact marginals are computed by dynamic programming in `O(m^2 * 16^2)`, and the weights
are learned by conditional-random-field likelihood. See `decode`, `nll_batch` and `fit_batch` in `gap_alignment.py`.

## Data

The datasets are third-party and must be obtained from their owners under their licences:
- DENTEX;
- HITL tooth segmentation;
- the dual-labelled dataset (Zhou et al.);
- AKUDENTAL (Akdeniz University);
- Karachi-OPG250 (Adnan & Umer, Zenodo 10.5281/zenodo.10538750, CC BY 4.0);
- OralXrays-9;
- InReDD-PAN924 (PhysioNet, credentialed access under its data use agreement; never redistribute it). Run `scripts/run_external_inredd.ps1`, then `analysis/evaluate_external.py` once.

`scripts/convert_public_datasets.py`, `scripts/convert_niihhaa.py` and `scripts/convert_inredd.py` convert them to the
canonical COCO release used by every script. Burned-in patient text in Karachi-OPG250 must be masked, as
`convert_niihhaa.py` does. The endodontic-expert reference set and the reader-study list are not released.

## Reproducing the main results

1. Convert the datasets and build the unified release (`scripts/export_unified_coco.py`,
   `scripts/finalize_unified_coco.py`, `scripts/patch_supervision_states.py`).
2. Train the slot model and the appearance classifier (`scripts/train_slot_chart.py`, `scripts/train_fdi.py`), or use
   your own per-position evidence.
3. Fit the alignment on the validation partition and select the variant (`analysis/ablations.py`), or use
   `frozen/gap_alignment_params.pt`.
4. Score the test sets (`analysis/build_scored.py`); risk control: `scripts/calibrate_chart_risk.py`,
   `analysis/risk_revision.py`.
5. End to end: `scripts/run_detector_and_baselines.ps1` (detectors, threshold selection on the selection set, one scoring).

The analysis scripts were run in the authors' environment. Paths at the top of each script (`U`, `REPO`) point to the
project root and must be adapted.

## Configurations used in the paper

| Component | Config |
|---|---|
| Slot-query chart model | `configs/anatomy/slot_chart_heldout_cached_hash.yaml` |
| Appearance classifier | `configs/anatomy/contextual_fdi_heldout.yaml` |
| Structure detector (first scoring / retrained) | `configs/segmentation/maskrcnn_r50_heldout.yaml` / `maskrcnn_r50_heldout_exhaustive.yaml` |
| 32-class FDI Mask R-CNN baseline | `configs/segmentation/maskrcnn_r50_fdi32_baseline.yaml` |
| End-to-end evaluation (first / retrained detector) | `configs/anatomy/detector_chart_evaluation.yaml` / `detector_chart_evaluation_exhaustive.yaml` |

Pass them explicitly with `--config`; some scripts default to configuration names from earlier development that are
not part of this release.

## Requirements

Python 3.10+. Required: PyTorch, torchvision, timm, NumPy, SciPy, scikit-learn, Pillow, PyYAML, matplotlib.
Optional: Ultralytics 8.4 (YOLO26 baseline).
`pip install torch torchvision timm numpy scipy scikit-learn pillow pyyaml matplotlib`

## Licence and citation

Code licence: MIT (see `LICENSE`). The licence covers the code only, not the third-party datasets. Please cite the paper (details to be added on acceptance).

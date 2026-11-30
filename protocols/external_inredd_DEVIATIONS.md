# Deviations from the frozen protocol (PROTOCOL.md, sha256 d30757c11df48724b486005f1a4b71d3ce9d3bb9941d93654f0bfab548022fea)

All recorded on 25 November 2026, after the data were downloaded and checked (2,063 files match SHA256SUMS.txt) and
**before any model was run on the data**.

- **D0. Order of registration.** The data were downloaded on 25 November 2026 before the protocol was registered publicly
  (protocol section 8). The protocol file itself is unchanged since 6 November 2026 (hash above).
- **D1. Condition labels carry polygons, not boxes.** The 20,957 annotations in mouth_and_teeth_labels.json have a
  4-point polygon and no bbox field. convert_inredd.py now takes each condition box as the enclosing rectangle of its
  polygon; nothing else changed. New converter sha256: bee3fb31c179b44922938fca9a9e9b9786129d782befdd1ac0451736edff014d (frozen version: 79982bbe...b873).
- **D2. FDI numbers exist for 200 of the 924 radiographs.** teeth_fdi_labels.json covers 200 images; the other 724 have
  condition labels only and cannot be charted. The test therefore uses at most these 200 radiographs (before the
  near-duplicate exclusion). This is a property of the released dataset, not a choice.
- **Checked:** every condition and FDI label name is listed in the protocol; the 32 FDI labels are all permanent teeth, so
  no image is excluded as deciduous.
- **Near-duplicate check (protocol section 4):** 0 candidate pairs at Hamming distance <= 8 between the 200 external and
  16,801 development images; no image excluded.
- **Execution note (25 November 2026):** the first run of evaluate_external.py stopped with a file-path error after the
  reference-box stage and before any result was printed or written; it was rerun unchanged with the annotation path given
  as an absolute path. results.json was written once by the second run.
- **Registration:** registered retrospectively on OSF Registries on 25 November 2026, 17:46 KST, after the test had been run: https://osf.io/ur3xd (PROTOCOL.md and this file attached).

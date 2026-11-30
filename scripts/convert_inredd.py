"""Convert InReDD-Dataset-PAN924 (PhysioNet) to the project's COCO format, following the frozen external-test protocol
(outputs/runbooks/external_inredd/PROTOCOL.md, section 3). No model is run; reference labels are only re-expressed.

    python scripts/convert_inredd.py --raw datasets/raw/inredd_pan924/1.0.0 --out datasets/derived/inredd_pan924/v1

Inputs (combined format): teeth_fdi_labels.json (one box per tooth with its FDI number) and
mouth_and_teeth_labels.json (mouth-level Ed/De/Me/Mne boxes and tooth-level condition boxes).

Rules (pre-specified):
  * FDI code: two digits, quadrant 1-4 permanent; 5-8 deciduous; anything else unnumbered.
  * Images with any deciduous tooth are excluded (the chart model has 32 permanent positions) and counted.
  * Occupancy of each FDI box from condition boxes matched by IoU >= 0.5 (best match):
      Im -> implant;  P -> pontic;  Rr -> residual_root;  every other condition (H, R, C, Cp, Te, Ri, Dc, Di, M3i,
      M3f, I, TeM, RiM, CpuM) -> natural tooth. Precedence implant > pontic > residual_root > natural.
  * A condition box of Im/P/Rr with no FDI box becomes an unnumbered structure (the image is then not fully referenced).
  * Unnumbered FDI boxes (code outside 11-48) become unnumbered tooth structures.
  * supervision: tooth_instance/fdi_slot/implant = 'E' for every kept image; whether an image is fully referenced
    (all structures numbered, no duplicate numbers) is decided by the evaluator exactly as for the other test sets.
  * Absence: a position without an FDI box in a fully referenced image is absent (no separate missing-tooth label exists).
The script stops on any category name it does not recognise, so unexpected label content is seen before evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

PERMANENT = {q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)}
DECIDUOUS = {q * 10 + t for q in (5, 6, 7, 8) for t in range(1, 6)}
OCC = {"Im": "implant", "P": "pontic", "Rr": "residual_root"}
NATURAL = {"H", "R", "C", "Cp", "Te", "Ri", "Dc", "Di", "M3i", "M3f", "I", "TeM", "RiM", "CpuM"}
MOUTH = {"Ed", "De", "Me", "Mne"}
RANK = {"implant": 3, "pontic": 2, "residual_root": 1, "tooth_instance": 0}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i) if i > 0 else 0.0


def fdi_code(name: str):
    s = str(name).strip()
    for prefix in ("fdi_", "FDI", "tooth_", "T"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return int(s) if s.isdigit() else None


def tooth_type(fdi: int) -> str:
    t = fdi % 10
    return "incisor" if t <= 2 else "canine" if t == 3 else "premolar" if t <= 5 else "molar"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="folder with the images and the two combined JSON files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image-dir", default=None, help="image sub-folder inside --raw (default: auto-detect)")
    a = ap.parse_args()
    fdi_file = next(a.raw.rglob("teeth_fdi_labels.json"))
    cond_file = next(a.raw.rglob("mouth_and_teeth_labels.json"))
    F, M = json.loads(fdi_file.read_text(encoding="utf-8")), json.loads(cond_file.read_text(encoding="utf-8"))
    fcat = {c["id"]: c["name"] for c in F["categories"]}
    mcat = {c["id"]: c["name"] for c in M["categories"]}
    unknown = sorted({n for n in mcat.values() if n not in OCC and n not in NATURAL and n not in MOUTH})
    unknown_fdi = sorted({n for n in fcat.values() if fdi_code(n) is None})
    if unknown or unknown_fdi:
        raise SystemExit(f"unrecognised categories: conditions {unknown}, tooth labels {unknown_fdi}; "
                         "update the protocol before converting")
    images = {im["id"]: im for im in F["images"]}
    mimg = {im["file_name"]: im["id"] for im in M["images"]}
    by_img = {k: [] for k in images}
    for x in F["annotations"]:
        by_img[x["image_id"]].append(x)
    cond_by_file = {}
    for x in M["annotations"]:
        cond_by_file.setdefault(x["image_id"], []).append(x)
    files = {p.name: p for p in a.raw.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    out_imgs, out_anns, report = [], [], Counter()
    excluded = {"deciduous": [], "missing_image_file": []}
    for iid, im in images.items():
        name = Path(im["file_name"]).name
        if name not in files:
            excluded["missing_image_file"].append(name); continue
        teeth = by_img[iid]
        codes = [fdi_code(fcat[x["category_id"]]) for x in teeth]
        if any(c in DECIDUOUS for c in codes):
            excluded["deciduous"].append(name); continue
        conds = cond_by_file.get(mimg.get(im["file_name"]), [])
        structs = []
        for x, c in zip(teeth, codes):
            structs.append({"bbox": x["bbox"], "segmentation": x.get("segmentation") or [], "fdi": c if c in PERMANENT else None,
                            "label": "tooth_instance"})
            if c not in PERMANENT:
                report["unnumbered_tooth_box"] += 1
        for x in conds:
            n = mcat[x["category_id"]]
            if "bbox" not in x:                # deviation D1 (2026-11-25): condition labels carry polygons only;
                pts = [v for poly in x.get("segmentation") or [] for v in poly]   # use the enclosing rectangle
                xs, ys = pts[0::2], pts[1::2]
                x = {**x, "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]}
            if n in MOUTH:
                report[f"mouth_{n}"] += 1; continue
            best, bj = 0.5, None
            for j, s in enumerate(structs):
                u = iou(x["bbox"], s["bbox"])
                if u >= best:
                    best, bj = u, j
            occ = OCC.get(n, "tooth_instance")
            if bj is None:
                report[f"unmatched_condition_{n}"] += 1
                if occ != "tooth_instance":
                    structs.append({"bbox": x["bbox"], "segmentation": [], "fdi": None, "label": occ})
                continue
            if RANK[occ] > RANK[structs[bj]["label"]]:
                structs[bj]["label"] = occ
        rel = f"images/{name}"
        new_id = len(out_imgs) + 1
        out_imgs.append({"id": new_id, "file_name": rel, "width": im.get("width"), "height": im.get("height"),
                         "dataset_name": "InReDD-PAN924", "source_image_id": iid, "source_image_path": str(files[name]),
                         "original_sha256": sha256(files[name]), "leakage_group_id": f"inredd:{iid}", "patient_id": None,
                         "supervision": {"tooth_instance": "E", "fdi_slot": "E", "implant": "E"}})
        for s in structs:
            report[f"structure_{s['label']}"] += 1
            ann = {"id": len(out_anns) + 1, "image_id": new_id, "category_id": None, "bbox": [float(v) for v in s["bbox"]],
                   "segmentation": s["segmentation"], "area": float(s["bbox"][2] * s["bbox"][3]), "iscrowd": 0,
                   "annotation_role": "primary", "canonical_label": s["label"]}
            if s["fdi"] is not None:
                ann["fdi"] = s["fdi"]; ann["tooth_type"] = tooth_type(s["fdi"])
            out_anns.append(ann)
    cats = [{"id": 1, "name": "tooth_instance"}, {"id": 2, "name": "implant"}, {"id": 3, "name": "pontic"},
            {"id": 4, "name": "residual_root"}]
    cid = {c["name"]: c["id"] for c in cats}
    for x in out_anns:
        x["category_id"] = cid[x["canonical_label"]]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "images").mkdir(exist_ok=True)
    for im in out_imgs:                      # hard links where possible, else copies
        dst = a.out / im["file_name"]
        if not dst.exists():
            src = Path(im["source_image_path"])
            try:
                dst.hardlink_to(src)
            except OSError:
                dst.write_bytes(src.read_bytes())
    info = {"description": "InReDD-Dataset-PAN924 v1.0.0, converted for external testing only",
            "source": "Uehara Martins C. et al. InReDD-Dataset-PAN924 (version 1.0.0). PhysioNet (2025). doi:10.13026/r5nt-we67",
            "licence": "PhysioNet Contributor Review Health Data License 1.5.0 (not redistributable)",
            "inputs_sha256": {fdi_file.name: sha256(fdi_file), cond_file.name: sha256(cond_file)},
            "converter_sha256": sha256(Path(__file__))}
    (a.out / "instances_all.json").write_text(json.dumps({"info": info, "images": out_imgs, "annotations": out_anns,
                                                          "categories": cats}), encoding="utf-8")
    summary = {"kept_images": len(out_imgs), "excluded": {k: len(v) for k, v in excluded.items()},
               "excluded_files": excluded, "counts": dict(report)}
    (a.out / "conversion_report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "excluded_files"}, indent=1))


if __name__ == "__main__":
    main()

"""Convert the AKU OPG teeth segmentation and numbering dataset (Adnan & Umer, Data in Brief 2024;
Zenodo 10.5281/zenodo.10538750, CC BY 4.0; local folder datasets/Niihhaa-Dataset-4ac91db) into the project's
COCO schema, with burned-in patient text masked.

* Every polygon carries its FDI number in LabelMe's group_id; the label is the tooth type
  (molar, premolar, canine, central/lateral incisor) or "implant".
* Masking: everything below a cut line is blacked out. The cut is the lower of 88% of the image
  height and 6% of the height below the lowest annotated tooth, so no annotated structure is touched.
  If burned-in text reaches above that line (bright rows in the outer thirds that touch the cut), the cut
  is raised to 1% of the height above the text (v0.1.1; v0.1.0 missed the top of one label).
  Masked copies are written; the original files are never changed. Residual text elsewhere must be
  checked visually (see --contact-sheets).
* fdi_slot is "E": the dataset numbers every present tooth (and implants by position).

    python scripts/convert_niihhaa.py
"""
import argparse, glob, hashlib, json, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/Niihhaa-Dataset-4ac91db/dataset"
OUT = ROOT / "datasets/derived/aku_opg250/v0.1.1"
VALID = {q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)}
CATEGORIES = [{"id": 1, "name": "tooth_instance"}, {"id": 2, "name": "implant"}]


def find_image(folder, stem):
    for p in os.listdir(folder):
        if os.path.splitext(p)[0] == stem:
            return Path(folder) / p
    raise FileNotFoundError(f"{folder}/{stem}.*")


def text_run_top(im, cut):
    """Top row of a run of text-like rows (outer thirds, many pixels > 200) that touches the cut; None if none."""
    a = np.asarray(im, dtype=np.int16)
    H, W = a.shape
    y0 = int(0.60 * H)
    band = a[y0:cut]
    lat = np.concatenate([band[:, 12:int(0.30 * W)], band[:, int(0.70 * W):-12]], 1)
    cnt = (lat > 200).sum(1)
    flag = cnt > np.median(cnt) + 30
    top, gap = None, 0
    for y in range(len(cnt) - 1, -1, -1):
        if flag[y]:
            top, gap = y, 0
        else:
            gap += 1
            if gap > 6:
                break
    return None if top is None else y0 + top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contact-sheets", action="store_true", help="write low-resolution sheets of the masked images")
    args = ap.parse_args()
    if OUT.exists():
        raise FileExistsError(f"{OUT} exists; releases are immutable")
    (OUT / "images").mkdir(parents=True)
    images, annotations, issues = [], [], []
    aid = 0
    for n, ann_path in enumerate(sorted(glob.glob(str(SRC / "*" / "ann*ations" / "*.json"))), 1):
        folder = Path(ann_path).parent.parent
        stem = Path(ann_path).stem
        d = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        src_img = find_image(folder / "OPGs", stem)
        raw = src_img.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(src_img) as im:
            im = im.convert("L")
            W, H = im.size
            ys = [p[1] for s in d["shapes"] for p in s["points"]]
            cut = int(max(0.88 * H, (max(ys) + 0.06 * H) if ys else 0.88 * H))
            cut = min(cut, H)
            text_top = text_run_top(im, cut)
            if text_top is not None:
                raised = int(text_top - 0.01 * H)
                if ys and raised < max(ys):
                    issues.append({"image": stem, "problem": "text above cut overlaps annotations; cut not raised"})
                else:
                    issues.append({"image": stem, "problem": "cut raised for text", "from": cut, "to": raised})
                    cut = raised
            ImageDraw.Draw(im).rectangle([0, cut, W, H], fill=0)
            name = f"aku_opg250_{folder.name.replace(' ', '')}_{stem}_{sha[:10]}.png"
            im.save(OUT / "images" / name)
        image_id = n
        images.append({"id": image_id, "file_name": f"images/{name}", "width": W, "height": H,
                       "dataset_name": "AKU-OPG250", "source_subset": folder.name, "source_image_path": str(src_img.relative_to(ROOT)),
                       "original_sha256": sha, "leakage_group_id": f"sha256:{sha}", "patient_id": None,
                       "mask": {"rule": "rows >= cut set to 0", "cut_row": cut},
                       "supervision": {"tooth_instance": "E", "fdi_slot": "E", "implant": "E"}})
        seen = {}
        for s in d["shapes"]:
            g = s.get("group_id")
            label = s.get("label", "").lower()
            if g not in VALID:
                issues.append({"image": name, "problem": "group_id outside FDI 11-48", "value": g, "label": label}); continue
            if g in seen:
                issues.append({"image": name, "problem": "FDI number used twice", "value": g})
            seen[g] = True
            xs = [p[0] for p in s["points"]]; ys2 = [p[1] for p in s["points"]]
            x0, y0, x1, y1 = min(xs), min(ys2), max(xs), max(ys2)
            aid += 1
            annotations.append({"id": aid, "image_id": image_id, "category_id": 2 if label == "implant" else 1,
                                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                                "segmentation": [[round(v, 2) for p in s["points"] for v in p]], "area": round((x1 - x0) * (y1 - y0), 1),
                                "iscrowd": 0, "annotation_role": "primary", "fdi": g, "tooth_type": label,
                                "canonical_label": "implant" if label == "implant" else "tooth_instance"})
    coco = {"info": {"description": "AKU OPG teeth segmentation and numbering dataset, converted",
                     "source": "Adnan N, Umer F. Data in Brief 57:111152 (2024). doi:10.1016/j.dib.2024.111152",
                     "data_doi": "10.5281/zenodo.10538750", "licence": "CC BY 4.0",
                     "masking": "burned-in text below the dental area blacked out; originals unchanged"},
            "images": images, "annotations": annotations, "categories": CATEGORIES}
    (OUT / "instances_all.json").write_text(json.dumps(coco), encoding="utf-8")
    (OUT / "conversion_issues.json").write_text(json.dumps(issues, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(images), "annotations": len(annotations), "issues": len(issues)}))
    if args.contact_sheets:
        sheet_dir = OUT / "_contact_sheets"; sheet_dir.mkdir()
        for k in range(0, len(images), 40):
            sheet = Image.new("L", (8 * 300, 5 * 160), 255)
            for j, im in enumerate(images[k:k + 40]):
                with Image.open(OUT / im["file_name"]) as t:
                    sheet.paste(t.resize((300, 155)), ((j % 8) * 300, (j // 8) * 160))
            sheet.save(sheet_dir / f"sheet_{k // 40 + 1:02d}.jpg", quality=70)


if __name__ == "__main__":
    main()

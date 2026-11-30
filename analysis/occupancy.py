"""R7: occupancy-state support, annotation completeness and state-wise sensitivity/specificity."""
import sys, json, pickle; sys.path.insert(0, "ana")
from collections import Counter
import numpy as np, lib
from opg_radchart.models.anatomy_decoder.slot_chart import OCCUPANCY
S = pickle.load(open("ana/scored_all.pkl", "rb"))
ann = {"test265": "/mnt/user-data/uploads/Dental_Charting/datasets/derived/test_sets/v1/instances_test_chart.json",
       "doctor100": str(lib.REPO / "datasets/doctor/instances_doctor.json"),
       "aku250": str(lib.REPO / "datasets/derived/aku_opg250/v0.1.1/instances_all.json")}
out = {}
for name in ("test265", "doctor100", "aku250"):
    p = json.load(open(ann[name])); cats = {c["id"]: c["name"] for c in p["categories"]}
    src = {im["id"]: im.get("dataset_name") for im in p["images"]}
    present = Counter((src[a["image_id"]], cats[a["category_id"]]) for a in p["annotations"])
    by_src = {}
    for (s, c), n in present.items():
        if c in ("tooth_instance", "implant", "pontic", "residual_root", "supernumerary_tooth"):
            by_src.setdefault(s, {})[c] = n
    R = {int(r["item"]["image"]["id"]): r for r in lib.rows(name)}
    res = {"annotated_structures_by_source": by_src, "states": {}}
    for m in ("slot", "fused", "gap"):
        conf = Counter()
        for img in S[name][m]:
            occ_t = R[img["image_id"]]["item"]["targets"]["occupancy"].tolist()
            for j, s in enumerate(img["slots"]):
                if not s["assessable"]: continue
                ref = OCCUPANCY[occ_t[j]]
                pred = s["occupancy"] if s["occupancy"] in OCCUPANCY else "absent"
                conf[(ref, pred)] += 1
        st = {}
        for c in OCCUPANCY:
            tp = conf[(c, c)]; fn = sum(v for (r, p_), v in conf.items() if r == c and p_ != c)
            fp = sum(v for (r, p_), v in conf.items() if r != c and p_ == c); tn = sum(conf.values()) - tp - fn - fp
            st[c] = {"support": tp + fn, "sensitivity": tp / (tp + fn) if tp + fn else None, "specificity": tn / (tn + fp) if tn + fp else None, "predicted": tp + fp}
        st["serious"] = {"present_charted_absent": sum(v for (r, p_), v in conf.items() if r != "absent" and p_ == "absent"),
                         "absent_charted_present": sum(v for (r, p_), v in conf.items() if r == "absent" and p_ != "absent"),
                         "implant_charted_natural": conf[("implant", "natural")], "natural_charted_implant": conf[("natural", "implant")]}
        st["confusion"] = {f"{r}->{p_}": v for (r, p_), v in conf.items()}
        res["states"][m] = st
    out[name] = res
    print(name, "annotated:", by_src)
    for c in OCCUPANCY:
        g = res["states"]["gap"][c]; f = res["states"]["fused"][c]
        print(f"   {c:14s} n={g['support']:5d} gap sens={g['sensitivity'] if g['sensitivity'] is None else round(g['sensitivity'],3)} spec={round(g['specificity'],4)} | fused sens={f['sensitivity'] if f['sensitivity'] is None else round(f['sensitivity'],3)} pred_gap={g['predicted']}")
    print("   serious gap", res["states"]["gap"]["serious"], "fused", res["states"]["fused"]["serious"])
json.dump(out, open("ana/occupancy.json", "w"), indent=1)

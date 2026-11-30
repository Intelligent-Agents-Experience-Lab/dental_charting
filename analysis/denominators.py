"""R1: why images are not fully referenced, and results over all evaluable images."""
import sys, json, pickle; sys.path.insert(0, "ana")
from collections import Counter
import numpy as np, lib
S = pickle.load(open("ana/scored_all.pkl", "rb"))
from opg_radchart.models.anatomy_decoder.slot_chart import STRUCTURE_TO_OCCUPANCY
res = {}
for name in ("test265", "doctor100", "aku250"):
    R = lib.rows(name); byid = {int(r["item"]["image"]["id"]): r for r in R}
    reasons, excl, incl = Counter(), [], []
    for img in S[name]["gap"]:
        it = byid[img["image_id"]]["item"]; n_as = sum(s["assessable"] for s in img["slots"])
        if n_as == 32:
            incl.append(img["image_id"]); continue
        excl.append(img["image_id"])
        st = it["structures"]
        assign = [s for s in st if s["label"] in STRUCTURE_TO_OCCUPANCY]
        unnumbered = Counter(s["label"] for s in assign if s.get("fdi") not in lib.FDI_SLOTS)
        fdis = Counter(s.get("fdi") for s in assign if s.get("fdi") in lib.FDI_SLOTS)
        dup = sum(1 for v in fdis.values() if v > 1)
        r = []
        if it["fdi_state"] != "E": r.append(f"state {it['fdi_state']}")
        for lab, c in unnumbered.items(): r.append(f"unnumbered {lab}")
        if dup: r.append("duplicate FDI number")
        for x in set(r): reasons[x] += 1
        if not r: reasons["other"] += 1
    # difficulty comparison (assessable-slot accuracy per method) and all-evaluable sensitivity
    def acc(ids, m):
        imgs = [x for x in S[name][m] if x["image_id"] in set(ids)]
        a = [s for x in imgs for s in x["slots"] if s["assessable"]]
        return sum(s["correct"] for s in a) / max(len(a), 1), len(a)
    def all_eval(m):
        v = [all(s["correct"] for s in x["slots"] if s["assessable"]) for x in S[name][m] if any(s["assessable"] for s in x["slots"])]
        return float(np.mean(v)), len(v)
    ex_struct = np.mean([len(byid[i]["item"]["structures"]) for i in excl]) if excl else 0
    in_struct = np.mean([len(byid[i]["item"]["structures"]) for i in incl])
    res[name] = {"n_images": len(S[name]["gap"]), "n_complete": len(incl), "n_excluded": len(excl), "reasons": dict(reasons),
                 "excluded_assessable_slots_per_image": float(np.mean([sum(s["assessable"] for s in x["slots"]) for x in S[name]["gap"] if x["image_id"] in set(excl)])) if excl else None,
                 "structures_per_image": {"complete": float(in_struct), "excluded": float(ex_struct)},
                 "slot_acc_complete_vs_excluded": {m: {"complete": acc(incl, m)[0], "excluded": acc(excl, m)[0], "excluded_slots": acc(excl, m)[1]} for m in ("slot", "fused", "gap")},
                 "all_assessable_correct_all_images": {m: all_eval(m) for m in ("classifier", "slot", "fused", "gap")}}
    print(name, json.dumps(res[name], indent=None)[:1500])
json.dump(res, open("ana/denominators.json", "w"), indent=1)

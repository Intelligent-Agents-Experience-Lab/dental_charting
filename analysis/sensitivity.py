"""Sensitivity of the frozen alignment to its gap parameters (no refit; post-hoc)."""
import sys, json; sys.path.insert(0, "ana")
import torch, lib
ga = lib.ga
sets = {n: lib.rows(n) for n in ("validation", "test265", "doctor100", "aku250")}
base = lib.P
def run(P):
    out = {}
    for n, R in sets.items():
        out[n] = lib.point([lib.scored(r, ga.decode(r, P, with_marginals=False)) for r in R])
    return out
res = {}
grid = [("w_gap x0 (no gap term)", {"w_gap": 0.0}), ("w_gap x0.5", {"w_gap": 0.5}), ("w_gap x1 (frozen)", {"w_gap": 1.0}),
        ("w_gap x2", {"w_gap": 2.0}), ("w_gap x4", {"w_gap": 4.0}),
        ("widths x0.8", {"widths": 0.8}), ("widths x1.2", {"widths": 1.2}), ("widths x1.5", {"widths": 1.5}),
        ("all widths = 1 tooth width", {"widths_set": 1.0})]
for name, ch in grid:
    P = {k: v.clone() for k, v in base.items()}
    if "w_gap" in ch: P["w_gap"] = base["w_gap"] * ch["w_gap"]
    for k in ("c_inc", "c_can", "c_pre", "c_mol"):
        if "widths" in ch: P[k] = base[k] * ch["widths"]
        if "widths_set" in ch: P[k] = torch.tensor(ch["widths_set"], dtype=torch.float64)
    res[name] = run(P)
    print(name, {n: (round(v["slot_accuracy"], 4), round(v["all_correct"], 3)) for n, v in res[name].items()}, flush=True)
json.dump(res, open("ana/sensitivity.json", "w"), indent=1)

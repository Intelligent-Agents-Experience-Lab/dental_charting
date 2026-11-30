"""R3: the learned no-gap CRF (B) as the baseline for the gap term itself; paired tests; terminal vs interior gaps."""
import sys, json, pickle; sys.path.insert(0, "ana")
import torch, numpy as np, lib
sys.path.insert(0, str(lib.REPO / "scripts"))
from evaluate_detector_charts import paired
import importlib.util as _u
exec(compile(open("ana/subgroups.py").read().split("res = {}")[0].split("out = {}")[0], "sg", "exec"))
abl = json.load(open("ana/ablations.json"))
PB = {k: torch.tensor(v, dtype=torch.float64) for k, v in abl["B_learned_no_gap"]["params"].items()}
S = pickle.load(open("ana/scored_all.pkl", "rb"))
out = {}
for name in ("test265", "doctor100", "aku250"):
    R = lib.rows(name)
    B = [lib.scored(r, lib.ga.decode(r, PB, with_marginals=False)) for r in R]
    C = S[name]["gap"]; F = S[name]["fused"]
    assert [b["image_id"] for b in B] == [c["image_id"] for c in C]
    pt = {m: lib.point(v) for m, v in (("fused", F), ("no_gap_crf", B), ("gap", C))}
    out[name] = {"point": pt, "gap_vs_nogap": paired(C, B), "nogap_vs_fused": paired(B, F), "gap_vs_fused": paired(C, F)}
    groups = [img_groups(img)[1] for img in C]
    sub = {}
    for g in sorted(set(groups)):
        sel = [x == g for x in groups]
        sub[g] = {m: lib.point([v for v, s in zip(V, sel) if s]) for m, V in (("fused", F), ("no_gap_crf", B), ("gap", C))}
        sub[g]["gap_vs_nogap"] = paired([v for v, s in zip(C, sel) if s], [v for v, s in zip(B, sel) if s])
    out[name]["by_gap_type"] = sub
    print(name, {m: (round(v["all_correct"], 3), round(v["slot_accuracy"], 4)) for m, v in pt.items()},
          "gap-nogap all", [round(x, 3) for x in out[name]["gap_vs_nogap"]["diff_all_correct"]], out[name]["gap_vs_nogap"]["mcnemar_a_only_b_only_p"],
          "slot", [round(x, 4) for x in out[name]["gap_vs_nogap"]["diff_slot_accuracy"]], flush=True)
    for g, v in sub.items():
        print("   ", g, {m: round(v[m]["all_correct"], 3) for m in ("fused", "no_gap_crf", "gap")}, v["gap"]["n_complete"], [round(x, 3) for x in v["gap_vs_nogap"]["diff_all_correct"]], v["gap_vs_nogap"]["mcnemar_a_only_b_only_p"])
pickle.dump(None, open("/dev/null", "wb"))
# pooled
json.dump(out, open("ana/gap_vs_nogap.json", "w"), indent=1)
# pooled over the three test sets
allB, allC, allF = [], [], []
for name in ("test265", "doctor100", "aku250"):
    R = lib.rows(name)
    allB += [lib.scored(r, lib.ga.decode(r, PB, with_marginals=False)) for r in R]; allC += S[name]["gap"]; allF += S[name]["fused"]
out["pooled"] = {"point": {m: lib.point(v) for m, v in (("fused", allF), ("no_gap_crf", allB), ("gap", allC))},
                 "gap_vs_nogap": paired(allC, allB), "nogap_vs_fused": paired(allB, allF)}
print("pooled", {m: round(v["all_correct"], 3) for m, v in out["pooled"]["point"].items()}, [round(x, 3) for x in out["pooled"]["gap_vs_nogap"]["diff_all_correct"]], out["pooled"]["gap_vs_nogap"]["mcnemar_a_only_b_only_p"], [round(x, 3) for x in out["pooled"]["nogap_vs_fused"]["diff_all_correct"]])
json.dump(out, open("ana/gap_vs_nogap.json", "w"), indent=1)

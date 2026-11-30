"""(post-hoc, third review round) Hand-tuned spacing rule in the style of Lin et al. (2010) and Mahdi et al. (2020):
the same alignment and inputs, evidence weights at their initial values (as variant A), every skipped tooth one tooth
width wide, and only the gap weight and the insertion penalty set by hand: grid w_gap in {0.1,0.3,1,3,10} x
w_ins in {-4,-8,-16}, chosen on the validation partition by fully correct charts (then slot accuracy, then the smaller
w_gap). No likelihood fitting. Test sets scored once; paired against the learned model C."""
import sys, json, itertools; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import torch, lib
sys.path.insert(0, str(lib.REPO / "scripts"))
import evaluate_detector_charts as E
ga = lib.ga
def params(wg, wi):
    P = ga.init_params(w_gap=wg); P["w_ins"] = torch.tensor(float(wi), dtype=torch.float64)
    for k in ("c_inc", "c_can", "c_pre", "c_mol"): P[k] = torch.tensor(1.0, dtype=torch.float64)
    return P
val = lib.rows("validation")
grid = {}
for wg, wi in itertools.product([1, 3, 10, 20, 30, 50], [-16, -32, -64, -128, -256, -512]):
    grid[(wg, wi)] = E.point([lib.scored(r, ga.decode(r, params(wg, wi), with_marginals=False)) for r in val])
    print(wg, wi, round(grid[(wg, wi)]["all_slots_correct_image_rate"], 3), round(grid[(wg, wi)]["slot_accuracy"], 4), flush=True)
best = max(grid, key=lambda k: (round(grid[k]["all_slots_correct_image_rate"], 6), round(grid[k]["slot_accuracy"], 6), -k[0]))
print("chosen", best, grid[best], flush=True)
PH = params(*best); PA = ga.init_params(w_gap=0.0)
out = {"protocol": __doc__, "grid": {f"{k[0]},{k[1]}": v for k, v in grid.items()}, "chosen": list(best), "sets": {}}
pool = {"C": [], "heuristic": [], "A": []}
for name in ("test265", "doctor100", "aku250"):
    rr = lib.rows(name)
    sc = {"C": [lib.scored(r, ga.decode(r, lib.P, with_marginals=False)) for r in rr],
          "heuristic": [lib.scored(r, ga.decode(r, PH, with_marginals=False)) for r in rr],
          "A": [lib.scored(r, ga.decode(r, PA, with_marginals=False)) for r in rr]}
    for k in pool: pool[k] += sc[k]
    out["sets"][name] = {**{k: E.point(v) for k, v in sc.items()}, "C_vs_heuristic": E.paired(sc["C"], sc["heuristic"]),
                         "heuristic_vs_A": E.paired(sc["heuristic"], sc["A"])}
    b = out["sets"][name]
    print(name, {k: (round(b[k]["slot_accuracy"], 4), round(b[k]["all_slots_correct_image_rate"], 3)) for k in sc},
          "C-heur", [round(x, 4) for x in b["C_vs_heuristic"]["diff_all_correct"]], b["C_vs_heuristic"]["mcnemar_a_only_b_only_p"], flush=True)
out["pooled"] = {**{k: E.point(v) for k, v in pool.items()}, "C_vs_heuristic": E.paired(pool["C"], pool["heuristic"]),
                 "heuristic_vs_A": E.paired(pool["heuristic"], pool["A"])}
b = out["pooled"]; print("pooled", {k: (round(b[k]["slot_accuracy"], 4), round(b[k]["all_slots_correct_image_rate"], 3)) for k in pool},
      "C-heur", [round(x, 4) for x in b["C_vs_heuristic"]["diff_all_correct"]], b["C_vs_heuristic"]["mcnemar_a_only_b_only_p"],
      "heur-A", [round(x, 4) for x in b["heuristic_vs_A"]["diff_all_correct"]], b["heuristic_vs_A"]["mcnemar_a_only_b_only_p"])
json.dump(out, open("ana/heuristic_gap_extended2.json", "w"), indent=1)

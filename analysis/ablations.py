"""Post-hoc ablations of the gap-aware alignment (added 2026-11-03, after all test scoring; none is used for any choice).
Each variant is fitted exactly like the chosen model C: on validation, 80 Adam steps, lr 0.08, L2 1e-3 to the initial
values; 5-fold cross-fitting by leakage group for the validation estimate, then a refit on all validation images for
the test sets. Variants A, B, C, F reproduce the stored ones."""
import sys, json, pickle, random, time; sys.path.insert(0, "ana")
import torch, lib
ga = lib.ga
LEARN_NO_GAP = ["w_ptr", "w_fdi", "w_occ", "w_abs", "w_ins", "w_end"]
WIDTHS = ["c_inc", "c_can", "c_pre", "c_mol"]
LEARN_ALL = LEARN_NO_GAP + ["w_gap"] + WIDTHS
V = {  # name: (trainable, fixed overrides, init w_gap, tie widths)
 "A_order_only_no_learning": (None, {}, 0.0, False),
 "B_learned_no_gap": (LEARN_NO_GAP, {}, 0.0, False),
 "C_full": (LEARN_ALL, {}, 0.3, False),
 "F_no_slot_model_inputs": (["w_fdi", "w_ins", "w_gap", "w_end"] + WIDTHS, {"w_ptr": 0.0, "w_occ": 0.0, "w_abs": 0.0}, 0.3, False),
 "G_no_classifier_input": ([k for k in LEARN_ALL if k != "w_fdi"], {"w_fdi": 0.0}, 0.3, False),
 "H_one_shared_width": (LEARN_ALL, {}, 0.3, True),
 "I_widths_fixed_at_init": ([k for k in LEARN_ALL if k not in WIDTHS], {}, 0.3, False),
 "J_no_end_term": ([k for k in LEARN_ALL if k != "w_end"], {"w_end": 0.0}, 0.3, False),
}

def fit(name, train):
    trainable, fixed, g0, tie = V[name]
    P0 = ga.init_params(w_gap=g0, **fixed)
    if trainable is None:
        return P0
    batch = ga.prepare_batch(ga.prepare(train))
    if not tie:
        return ga.fit_batch(batch, P0, trainable, steps=80, lr=0.08)
    free = {k: P0[k].clone().requires_grad_(True) for k in trainable if k not in WIDTHS}
    free["c"] = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)   # mean of the four initial widths
    opt = torch.optim.Adam(list(free.values()), lr=0.08)
    def build():
        P = dict(P0); P.update({k: v for k, v in free.items() if k != "c"})
        for k in WIDTHS: P[k] = free["c"]
        return P
    for _ in range(80):
        opt.zero_grad(); ga.nll_batch(batch, build()).backward(); opt.step()
        with torch.no_grad():
            free["w_gap"].clamp_(min=0.0); free["c"].clamp_(0.2, 2.5)
    return {k: v.detach() for k, v in build().items()}

def folds(rows, k=5, seed=20261102):
    groups = sorted({r["item"]["image"].get("leakage_group_id", r["item"]["image"]["id"]) for r in rows}, key=str)
    random.Random(seed).shuffle(groups); gid = {g: n % k for n, g in enumerate(groups)}
    return [gid[r["item"]["image"].get("leakage_group_id", r["item"]["image"]["id"])] for r in rows]

if __name__ == "__main__":
    out_path = lib.W / "ana/ablations.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {"protocol": __doc__}
    val = lib.rows("validation"); f = folds(val)
    tests = {n: lib.rows(n) for n in ("test265", "doctor100", "aku250")}
    for name in V:
        if name in res: print(name, "done"); continue
        t = time.time(); recs = [None] * len(val)
        for k in range(5):
            Pk = fit(name, [r for r, g in zip(val, f) if g != k])
            for n, (r, g) in enumerate(zip(val, f)):
                if g == k: recs[n] = lib.scored(r, ga.decode(r, Pk))
        entry = {"validation_crossfit": lib.point(recs)}
        Pall = fit(name, val); entry["params"] = {k: round(float(v), 4) for k, v in Pall.items()}
        for tn, R in tests.items():
            entry[tn] = lib.point([lib.scored(r, ga.decode(r, Pall)) for r in R])
        res[name] = entry
        print(name, {k: (round(v["all_correct"], 3), round(v["slot_accuracy"], 4)) for k, v in entry.items() if k != "params"}, f"{time.time()-t:.0f}s", flush=True)
        out_path.write_text(json.dumps(res, indent=1))

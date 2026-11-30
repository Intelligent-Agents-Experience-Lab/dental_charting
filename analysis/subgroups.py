import sys, pickle, json; sys.path.insert(0, "ana")
import numpy as np
from lib import FDI_SLOTS
S = pickle.load(open("ana/scored_all.pkl", "rb"))
M = ["classifier", "slot", "fused", "gap"]
TYPE = lambda f: {1: "incisor", 2: "incisor", 3: "canine", 4: "premolar", 5: "premolar"}.get(f % 10, "molar")
JAW = [list(range(16)), list(range(16, 32))]
def img_groups(img):
    a = [s for s in img["slots"] if s["assessable"]]
    nabs = sum(s["reference_absent"] for s in a)
    g = "0" if nabs == 0 else "1-2" if nabs <= 2 else "3-5" if nabs <= 5 else ">=6"
    interior = False
    for J in JAW:
        st = [img["slots"][j] for j in J]
        pres = [k for k, s in enumerate(st) if s["assessable"] and not s["reference_absent"]]
        if pres and any(s["assessable"] and s["reference_absent"] and pres[0] < k < pres[-1] for k, s in enumerate(st)):
            interior = True
    gap = "interior gap" if interior else ("end absences only" if nabs else "no absent tooth")
    return g, gap, len(a) == 32
def rate(imgs_by_m, sel, m):
    ok = n = comp = allok = 0
    for i, img in enumerate(imgs_by_m[m]):
        if not sel[i]: continue
        a = [s for s in img["slots"] if s["assessable"]]
        n += len(a); ok += sum(s["correct"] for s in a)
        if len(a) == 32: comp += 1; allok += all(s["correct"] for s in a)
    return ok / max(n, 1), allok / max(comp, 1), comp
def boot_diff(imgs_by_m, sel, a="gap", b="fused", R=2000, seed=1):
    idx = [i for i in range(len(sel)) if sel[i] and sum(s["assessable"] for s in imgs_by_m[a][i]["slots"]) == 32]
    A = np.array([all(s["correct"] for s in imgs_by_m[a][i]["slots"] if s["assessable"]) for i in idx], float)
    B = np.array([all(s["correct"] for s in imgs_by_m[b][i]["slots"] if s["assessable"]) for i in idx], float)
    rng = np.random.default_rng(seed); d = []
    for _ in range(R):
        k = rng.integers(0, len(idx), len(idx)); d.append(A[k].mean() - B[k].mean())
    return [float(A.mean() - B.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
out = {}
pooled = {m: sum((S[s][m] for s in S), []) for m in M}
for setname, D in list(S.items()) + [("pooled", pooled)]:
    groups = [img_groups(img) for img in D["gap"]]
    res = {}
    for key, idxf in (("missing_teeth", 0), ("gap_type", 1)):
        for val in sorted({g[idxf] for g in groups}):
            sel = [g[idxf] == val for g in groups]
            res[f"{key}={val}"] = {"n_images": sum(sel), **{m: dict(zip(("slot_acc", "all_correct", "n_complete"), rate(D, sel, m))) for m in M},
                                    "gap_minus_fused_all_correct": boot_diff(D, sel)}
    # source
    srcs = sorted({img["group"] for img in D["gap"]})
    for src in srcs:
        sel = [img["group"] == src for img in D["gap"]]
        res[f"source={src}"] = {"n_images": sum(sel), **{m: dict(zip(("slot_acc", "all_correct", "n_complete"), rate(D, sel, m))) for m in M}}
    # per slot: tooth type x reference state
    for m in M:
        for img in D[m]:
            for s in img["slots"]:
                if not s["assessable"]: continue
                k = f"slot:{TYPE(s['fdi'])}:{'absent' if s['reference_absent'] else 'present'}"
                e = res.setdefault(k, {}).setdefault(m, [0, 0]); e[0] += s["correct"]; e[1] += 1
    out[setname] = res
json.dump(out, open("ana/subgroups.json", "w"), indent=1)
P = out["pooled"]
for k, v in P.items():
    if k.startswith("slot:"):
        print(k, {m: f"{a/b:.3f} (n={b})" for m, (a, b) in v.items()})
    else:
        print(k, v["n_images"], {m: f"{v[m]['slot_acc']:.3f}/{v[m]['all_correct']:.3f} ({v[m]['n_complete']})" for m in M}, [round(x, 3) for x in v.get("gap_minus_fused_all_correct", [])])

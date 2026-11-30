import sys, pickle, json; sys.path.insert(0, "ana")
S = pickle.load(open("ana/scored_all.pkl", "rb"))
def kinds(img):
    out = {"false_absent": 0, "false_present": 0, "wrong_tooth_or_state": 0, "block_shift_quadrants": 0}
    wrong_q = {}
    for s in img["slots"]:
        if not s["assessable"] or s["correct"]: continue
        ref_abs = s["reference_absent"]; pred_abs = s["token"] is None or s["occupancy"] in ("absent", "unknown")
        if ref_abs and not pred_abs: k = "false_present"
        elif not ref_abs and pred_abs: k = "false_absent"
        else:
            k = "wrong_tooth_or_state"
        out[k] += 1
        if k == "wrong_tooth_or_state": wrong_q[s["fdi"] // 10] = wrong_q.get(s["fdi"] // 10, 0) + 1
    out["block_shift_quadrants"] = sum(v >= 2 for v in wrong_q.values())
    return out
res = {}
for setname, D in S.items():
    for m in ("slot", "fused", "gap"):
        tot = {}
        for img in D[m]:
            for k, v in kinds(img).items(): tot[k] = tot.get(k, 0) + v
        res.setdefault(setname, {})[m] = {k: round(v / len(D[m]), 3) for k, v in tot.items()}
pooled = {}
for m in ("slot", "fused", "gap"):
    n = sum(len(S[s][m]) for s in S); tot = {}
    for s in S:
        for img in S[s][m]:
            for k, v in kinds(img).items(): tot[k] = tot.get(k, 0) + v
    pooled[m] = {k: round(v / n, 3) for k, v in tot.items()} | {"n_images": n}
res["pooled"] = pooled
json.dump(res, open("ana/failures.json", "w"), indent=1)
for k, v in res.items(): print(k, v)

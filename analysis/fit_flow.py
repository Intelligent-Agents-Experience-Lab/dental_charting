import sys, json, collections; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import lib
ga = lib.ga
C = collections.Counter(); bysrc = collections.defaultdict(collections.Counter)
for row in lib.rows("validation"):
    src = row["item"]["image"].get("dataset_name")
    for J in ga.jaw_inputs(row):
        ptr = row["item"]["targets"]["pointer"]
        vals = [int(ptr[s]) for s in J["slots"]]
        tok = set(J["tokens"])
        if any(v < 0 for v in vals): r = "not fully numbered"
        elif any(v > 0 and v - 1 not in tok for v in vals): r = "jaw split disagrees"
        else:
            a = ga.reference_assignment(J, row["item"]["targets"]); pairs = sorted(a.items())
            r = "not monotone" if any(b[1] <= x[1] for x, b in zip(pairs, pairs[1:])) else "used"
        C[r] += 1; bysrc[src][r] += 1
print(dict(C)); print({k: dict(v) for k, v in bysrc.items()})
json.dump({"total": dict(C), "by_source": {k: dict(v) for k, v in bysrc.items()}}, open("ana/fit_flow.json", "w"), indent=1)

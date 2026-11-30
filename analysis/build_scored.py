import sys, pickle, time; sys.path.insert(0, "ana")
import lib
out = {}
for name in ("test265", "doctor100", "aku250"):
    t = time.time(); R = lib.rows(name); per = {m: [] for m in ("geometry", "classifier", "slot", "fused", "gap")}
    for r in R:
        for m, v in lib.decode_all(r).items(): per[m].append(v)
    out[name] = per
    print(name, len(R), {m: round(lib.point(v)["all_correct"], 3) for m, v in per.items()}, {m: round(lib.point(v)["slot_accuracy"], 4) for m, v in per.items()}, f"{time.time()-t:.0f}s", flush=True)
pickle.dump(out, open("ana/scored_all.pkl", "wb"))

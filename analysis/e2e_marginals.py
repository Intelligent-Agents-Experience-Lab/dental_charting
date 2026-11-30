"""End-to-end charts of C (t=0.8) and C+YOLO26m evidence (beta 4, t=0.6) on structure-detector boxes, recomputed
with exact marginals so their composite confidence scores can be used for risk control."""
import sys, pickle; sys.path.insert(0, "ana"); sys.path.insert(0, ".")
import yolo_evidence as Y, lib
U = Y.U; out = {}
for name in ("test265", "doctor100", "karachi248"):
    Yd = Y.yolo_dets(name); res = {}
    for label, t, b in (("alignment C", 0.8, 0), ("C + YOLO26m evidence", 0.6, Y.BETAS[-1])):
        _, rows = Y.det_rows(name, t, f"{U}/outputs/detector_charts/structure_exhaustive/{name}.json")
        sc = []
        for r in rows:
            L = Y.log_yolo(r["item"]["structures"], Yd[int(r["item"]["image"]["id"])]) if b else None
            rr = Y.with_yolo(r, L, b); sc.append(lib.scored(rr, lib.ga.decode(rr, lib.P)))
        res[label] = sc
    out[name] = res; print(name, "done", flush=True)
pickle.dump(out, open("ana/e2e_marginals.pkl", "wb"))

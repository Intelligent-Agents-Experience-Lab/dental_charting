"""Detection-aware alignment, v2 candidate (developed on the selection set only; the test sets are not touched).

Boxes of the structure detector with score >= t_low instead of the hard 0.8 cut, and two extra weights:
  match:      + w_det  * log s_i               (s_i = detector score, clipped to [1e-4, 1-1e-4])
  leave out:    w_ins + w_dins * log(1 - s_i)   (leaving out a confident box is costly, a doubtful one cheap)
Weights are fitted by CRF likelihood on detector boxes (batched forward algorithm). The gold alignment maps each
reference tooth to the detection matched to it (IoU >= 0.5); an undetected reference tooth is absent in the gold and
unmatched detections are left out. Everything is 5-fold cross-fitted by leakage group on the selection set.
Per threshold three models are compared with the current one (frozen weights at 0.8):
  frozen weights / refit of the 11 weights / detection-aware 13 weights.
Adoption rule (fixed beforehand): adopt only if the cross-fitted detection-aware model beats the current model on
fully correct charts on the selection set.

    python scripts/det_align_selection.py            (about 10-30 minutes; CPU is enough, a GPU is not used for the fit)
Output: outputs/runbooks/det_align/det_align.json and run.log
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import evaluate_detector_charts as E  # noqa: E402
from opg_radchart.models.anatomy_decoder import gap_alignment as ga  # noqa: E402
from opg_radchart.models.anatomy_decoder.rule_based import FDI_SLOTS  # noqa: E402
from opg_radchart.models.anatomy_decoder.slot_chart import ABSENT, OCCUPANCY  # noqa: E402

NEG = ga.NEG
F64 = dict(dtype=torch.float64)


def jaws(row):
    Js = ga.jaw_inputs(row); s = torch.tensor(row["det_score"], dtype=torch.float64).clamp(1e-4, 1 - 1e-4)
    for J in Js:
        t = torch.tensor(J["tokens"], dtype=torch.long)
        J["ls"] = s[t].log() if len(t) else torch.empty(0, dtype=torch.float64)
        J["l1s"] = (1 - s[t]).log() if len(t) else torch.empty(0, dtype=torch.float64)
    return Js

def lattice(J, P, offset=None, semiring="log"):
    m, emit, skip, csum = ga._scores(J, P)
    pos = torch.arange(16)
    cost = P["w_ins"] + P["w_dins"] * J["l1s"]                                  # per-token leave-out score
    cins = torch.cat([torch.zeros(1, dtype=torch.float64), cost.cumsum(0)])
    empty = cins[m] + csum[16] + P["w_end"] * 16
    if m == 0: return empty, None
    emit = emit + P["w_det"] * J["ls"][:, None]
    if offset is not None: emit = emit + offset
    reduce = torch.logsumexp if semiring == "log" else (lambda x, dim: x.max(dim).values)
    c = torch.stack([P["c_inc"], P["c_can"], P["c_pre"], P["c_mol"]])
    expected = (ga.SKIP_COUNTS[1:17, 1:17, J["jaw"]] * c).sum(-1)
    a_pos, b_pos = pos[:, None].expand(16, 16), pos[None, :].expand(16, 16)
    valid = a_pos < b_pos; between = csum[b_pos] - csum[(a_pos + 1).clamp(max=16)]
    alphas, back = [], {}
    for i in range(m):
        cands = [(cins[i] + csum[pos] + P["w_end"] * pos.double())[None, :]]
        if i:
            ip = torch.arange(i); prev = torch.stack(alphas, 0)
            ins = cins[i] - cins[ip + 1]
            gap = -P["w_gap"] * (J["space"][ip, i][:, None, None] - expected[None]) ** 2
            trans = prev[:, :, None] + ins[:, None, None] + between[None] + gap
            cands.append(torch.where(valid[None], trans, torch.full_like(trans, NEG)).reshape(-1, 16))
        allc = torch.cat(cands, 0)
        if semiring == "max": back[i] = allc.argmax(0)
        alphas.append(reduce(allc, 0) + emit[i])
    alpha = torch.stack(alphas, 0)
    finish = alpha + (cins[m] - cins[torch.arange(m) + 1])[:, None] + (csum[16] - csum[pos + 1])[None, :] + (P["w_end"] * (15 - pos).double())[None, :]
    total = torch.cat([finish.reshape(-1), empty.reshape(1)])
    if semiring == "log": return torch.logsumexp(total, 0), None
    best = int(total.argmax()); return total[best], (best, back, m)

def gold(J, P, a):
    m, emit, skip, csum = ga._scores(J, P); pairs = sorted(a.items())
    matched = {i for i, _ in pairs}; used = {p for _, p in pairs}
    s = sum((P["w_ins"] + P["w_dins"] * J["l1s"][i]) for i in range(m) if i not in matched) if len(matched) < m else torch.zeros((), dtype=torch.float64)
    s = s + sum(skip[p] for p in range(16) if p not in used) if len(used) < 16 else s
    for i, p in pairs: s = s + emit[i, p] + P["w_det"] * J["ls"][i]
    for (ia, pa), (ib, pb) in zip(pairs, pairs[1:]): s = s + ga._gap_term(J, P, ia, ib, torch.tensor(pa), torch.tensor(pb))
    return s + P["w_end"] * ((pairs[0][1] + 15 - pairs[-1][1]) if pairs else 16)

def decode(row, P):
    p_occ = row["log_occ"].double().exp(); recs = [None] * 32
    for J in jaws(row):
        m = len(J["tokens"])
        with torch.no_grad(): _, bp = lattice(J, P, semiring="max")
        matched = {}
        if bp is not None:
            best, back, m = bp
            if best < m * 16:
                i, p = divmod(best, 16)
                while True:
                    matched[i] = p; k = int(back[i][p])
                    if k == 0: break
                    i, p = divmod(k - 1, 16)
        marg = torch.zeros(m, 16, dtype=torch.float64)
        if m:
            o = torch.zeros(m, 16, dtype=torch.float64, requires_grad=True)
            (g,) = torch.autograd.grad(lattice(J, P, offset=o)[0], o); marg = g.clamp(0, 1)
        ptk = {p: i for i, p in matched.items()}
        for p, slot in enumerate(J["slots"]):
            if p in ptk:
                i = ptk[p]; occ = p_occ[slot].clone(); occ[ABSENT] = 0.0; st = int(occ.argmax())
                prob = float(marg[i, p]) * float(occ[st] / occ.sum().clamp(min=1e-12)); tok = J["tokens"][i]
            else:
                st, tok = ABSENT, None; prob = float(1 - marg[:, p].sum()) if m else 1.0
            prob = min(max(prob, 1e-12), 1.0)
            recs[slot] = {"fdi": FDI_SLOTS[slot], "token": tok, "occupancy": OCCUPANCY[st], "p_joint": prob, "log_p_joint": math.log(prob), "score": prob}
    return recs


def gold_assignment(J, row):
    """reference pointer remapped to detection tokens; None if a slot is unassessable or the order is not monotone."""
    it = row["item"]; ptr = it["targets"]["pointer"]; inv = {ref: det for det, ref in it["proposal_to_reference"].items()}
    loc = {t: k for k, t in enumerate(J["tokens"])}; a = {}
    for p, slot in enumerate(J["slots"]):
        v = int(ptr[slot])
        if v < 0: return None
        if v > 0 and (v - 1) in inv and inv[v - 1] in loc: a[loc[inv[v - 1]]] = p
    pairs = sorted(a.items())
    return None if any(y[1] <= x[1] for x, y in zip(pairs, pairs[1:])) else a


# ----------------------------------------------------------------------------------- batched likelihood
def make_batch(rows):
    prep = [(J, a) for r in rows for J in jaws(r) for a in [gold_assignment(J, r)] if a is not None]
    B, M = len(prep), max([len(J["tokens"]) for J, _ in prep] + [1])
    b = {"m": torch.zeros(B, dtype=torch.long), "jaw": torch.zeros(B, dtype=torch.long), "M": M,
         "ptr": torch.zeros(B, M, 16, **F64), "fdi": torch.zeros(B, M, 16, **F64), "occ": torch.zeros(B, 16, **F64),
         "absent": torch.zeros(B, 16, **F64), "space": torch.zeros(B, M, M, **F64), "valid": torch.zeros(B, M, dtype=torch.bool),
         "ls": torch.zeros(B, M, **F64), "l1s": torch.zeros(B, M, **F64), "g_match": torch.zeros(B, M, 16, **F64),
         "g_skip": torch.zeros(B, 16, **F64), "g_out": torch.zeros(B, M, **F64), "g_end": torch.zeros(B, **F64)}
    gap_idx = []
    for k, (J, a) in enumerate(prep):
        m = len(J["tokens"]); b["m"][k], b["jaw"][k] = m, J["jaw"]
        b["occ"][k], b["absent"][k] = J["occ_present"], J["absent"]
        if m:
            b["ptr"][k, :m], b["fdi"][k, :m], b["space"][k, :m, :m] = J["ptr"], J["fdi"], J["space"]
            b["valid"][k, :m] = True; b["ls"][k, :m], b["l1s"][k, :m] = J["ls"], J["l1s"]
        pairs = sorted(a.items()); used = {p for _, p in pairs}; matched = {i for i, _ in pairs}
        for i, p in pairs: b["g_match"][k, i, p] = 1.0
        for p in range(16):
            if p not in used: b["g_skip"][k, p] = 1.0
        for i in range(m):
            if i not in matched: b["g_out"][k, i] = 1.0
        b["g_end"][k] = (pairs[0][1] + 15 - pairs[-1][1]) if pairs else 16
        gap_idx += [(k, ia, ib, pa, pb) for (ia, pa), (ib, pb) in zip(pairs, pairs[1:])]
    b["gap_idx"] = torch.tensor(gap_idx, dtype=torch.long).reshape(-1, 5)
    return b


def nll_batch(b, P, P0, l2=1e-3):
    B, M = b["m"].shape[0], b["M"]
    emit = P["w_ptr"] * b["ptr"] + P["w_fdi"] * b["fdi"] + P["w_occ"] * b["occ"][:, None, :] + P["w_det"] * b["ls"][:, :, None]
    emit_m = torch.where(b["valid"][:, :, None], emit, torch.full_like(emit, NEG))
    cost = torch.where(b["valid"], P["w_ins"] + P["w_dins"] * b["l1s"], torch.zeros_like(b["l1s"]))       # [B,M]
    cins = torch.cat([torch.zeros(B, 1, **F64), cost.cumsum(1)], 1)                                      # [B,M+1]
    skip = P["w_abs"] * b["absent"]
    csum = torch.cat([torch.zeros(B, 1, **F64), skip.cumsum(1)], 1)
    c = torch.stack([P["c_inc"], P["c_can"], P["c_pre"], P["c_mol"]])
    expected = (ga.SKIP_COUNTS[1:17, 1:17] * c).sum(-1).permute(2, 0, 1)[b["jaw"]]                       # [B,16,16]
    pos = torch.arange(16)
    a_pos, b_pos = pos[:, None].expand(16, 16), pos[None, :].expand(16, 16)
    valid_pp = a_pos < b_pos
    between = csum[:, b_pos] - csum[:, (a_pos + 1).clamp(max=16)]
    alphas = []
    for i in range(M):
        cands = [(cins[:, i:i + 1] + csum[:, :16] + P["w_end"] * pos.double()[None])[:, None, :]]
        if i:
            prev = torch.stack(alphas, 1)                                                                 # [B,i,16]
            ins = cins[:, i:i + 1] - cins[:, 1:i + 1]                                                     # [B,i]
            gap = -P["w_gap"] * (b["space"][:, :i, i][:, :, None, None] - expected[:, None]) ** 2
            trans = prev[:, :, :, None] + ins[:, :, None, None] + between[:, None] + gap
            cands.append(torch.where(valid_pp[None, None], trans, torch.full_like(trans, NEG)).reshape(B, -1, 16))
        alphas.append(torch.logsumexp(torch.cat(cands, 1), 1) + emit_m[:, i])
    alpha = torch.stack(alphas, 1)
    finish = alpha + (cins[:, M:M + 1] - cins[:, 1:M + 1])[:, :, None] + (csum[:, 16:17] - csum[:, 1:17])[:, None, :] \
        + (P["w_end"] * (15 - pos).double())[None, None]
    empty = cins[:, M] + csum[:, 16] + P["w_end"] * 16
    logz = torch.logsumexp(torch.cat([finish.reshape(B, -1), empty[:, None]], 1), 1)
    gold_s = (emit * b["g_match"]).sum((1, 2)) + (skip * b["g_skip"]).sum(1) + (cost * b["g_out"]).sum(1) + b["g_end"] * P["w_end"]
    g = b["gap_idx"]
    if len(g):
        gp = -P["w_gap"] * (b["space"][g[:, 0], g[:, 1], g[:, 2]] - expected[g[:, 0], g[:, 3], g[:, 4]]) ** 2
        gold_s = gold_s.index_add(0, g[:, 0], gp)
    return (logz - gold_s).mean() + l2 * sum((P[k] - P0[k]) ** 2 for k in P)


def fit(rows, P0, trainable, steps=150, lr=0.05):
    b = make_batch(rows)
    P = {k: v.clone().requires_grad_(k in trainable) for k, v in P0.items()}
    opt = torch.optim.Adam([P[k] for k in trainable], lr=lr)
    for _ in range(steps):
        opt.zero_grad(); loss = nll_batch(b, P, P0); loss.backward(); opt.step()
        with torch.no_grad():
            P["w_gap"].clamp_(min=0.0)
            for k in ("c_inc", "c_can", "c_pre", "c_mol"): P[k].clamp_(0.2, 2.5)
    return {k: v.detach() for k, v in P.items()}



# ----------------------------------------------------------------------------------- experiment
def rows_at(prep, models, t):
    out = []
    for p in prep:
        it = p["item"]; idx = [k for k, d in enumerate(p["dets"]) if d["score"] >= t]
        st = [{"label": p["dets"][k]["label"], "bbox": p["dets"][k]["bbox"]} for k in idx]
        item = {**it, "structures": st, "proposal_to_reference": E.match_proposals(st, it["structures"], E.MATCH_IOU)}
        sel = torch.tensor(idx, dtype=torch.long)
        f, g, fc = p["f"][sel], p["g"][sel], p["fc"][sel]
        with torch.no_grad():
            lp, lo = E.s3.ensemble_log_probs([models.slot(f.to(models.device), g.to(models.device))])
        out.append({"item": item, "log_ptr": lp.cpu(), "log_occ": lo.cpu(), "log_fdi": models.classifier_log_probs(fc, g),
                    "det_score": [p["dets"][k]["score"] for k in idx]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/anatomy/detector_chart_evaluation_exhaustive.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/runbooks/det_align")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.8, 0.5, 0.3])
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--limit", type=int, help="first N images only (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "run.log", "a", encoding="utf-8")
    def say(*x):
        line = " ".join(str(v) for v in x); print(line, flush=True); log.write(line + "\n"); log.flush()
    t0 = time.time()
    models = E.Models(cfg, a.device)
    spec = dict(cfg["selection_set"])
    if a.limit: spec["limit"] = a.limit
    prep = E.prepare_set(spec, models, float(cfg.get("min_score", 0.05)))
    P0 = {k: v.clone().double() for k, v in models.gap_params.items()}
    P0["w_det"] = torch.zeros((), **F64); P0["w_dins"] = torch.zeros((), **F64)
    ALL = list(P0); OLD = [k for k in ALL if k not in ("w_det", "w_dins")]
    base_rows = rows_at(prep, models, 0.8)
    current = [E.scored_image(r["item"], decode(r, P0)) for r in base_rows]
    res = {"protocol": __doc__, "selection_set": spec["name"], "n_images": len(prep), "current (frozen weights @0.8)": E.point(current)}
    say("current", res["current (frozen weights @0.8)"])
    key = lambda r: r["item"]["image"].get("leakage_group_id", r["item"]["image"]["id"])
    groups = sorted({key(r) for r in base_rows}, key=str); random.Random(20261110).shuffle(groups)
    gid = {g: n % 5 for n, g in enumerate(groups)}; fold = [gid[key(r)] for r in base_rows]
    for t in a.thresholds:
        rows = base_rows if t == 0.8 else rows_at(prep, models, t)
        frozen = [E.scored_image(r["item"], decode(r, P0)) for r in rows]
        res[f"frozen weights @{t}"] = {**E.point(frozen), "paired_vs_current": E.paired(frozen, current)}
        say(t, "frozen weights", res[f"frozen weights @{t}"]["slot_accuracy"], res[f"frozen weights @{t}"]["all_slots_correct_image_rate"])
        for label, train in (("refit 11 weights", OLD), ("detection-aware 13 weights", ALL)):
            sc, params = [None] * len(rows), []
            for f in range(5):
                P = fit([r for r, g in zip(rows, fold) if g != f], P0, train, a.steps)
                params.append({k: round(float(v), 3) for k, v in P.items()})
                for n, (r, g) in enumerate(zip(rows, fold)):
                    if g == f: sc[n] = E.scored_image(r["item"], decode(r, P))
            pt = E.point(sc); pr = E.paired(sc, current)
            err = {k: sum(1 for im in sc for s in im["slots"] if s["assessable"] and not s["correct"] and cond(s)) / len(sc)
                   for k, cond in (("false_absent", lambda s: s["occupancy"] == "absent"), ("false_present", lambda s: s.get("reference_absent")))}
            res[f"{label} @{t}"] = {**pt, "paired_vs_current": pr, "errors_per_image": err, "params_by_fold": params}
            say(t, label, "slot", round(pt["slot_accuracy"], 4), "all-correct", round(pt["all_slots_correct_image_rate"], 4),
                "| diff all-correct vs current", [round(x, 4) for x in pr["diff_all_correct"]], "McNemar", pr["mcnemar_a_only_b_only_p"],
                "| fold-0 weights", params[0], f"| {time.time() - t0:.0f}s")
            (a.out / "det_align.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    best = max((k for k in res if k.startswith("detection-aware")), key=lambda k: res[k]["all_slots_correct_image_rate"])
    cur = res["current (frozen weights @0.8)"]["all_slots_correct_image_rate"]
    res["verdict"] = {"best_detection_aware": best, "its_all_correct": res[best]["all_slots_correct_image_rate"], "current_all_correct": cur,
                      "adopt": bool(res[best]["all_slots_correct_image_rate"] > cur)}
    (a.out / "det_align.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    say("VERDICT", res["verdict"]); say(f"wrote {a.out / 'det_align.json'}")


if __name__ == "__main__":
    main()

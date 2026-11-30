"""Gap-aware monotone alignment of teeth to FDI positions (a chart-level CRF).

Within each jaw, the teeth sorted left to right on the image must occupy the 16 FDI positions
(18..11 21..28 or 48..41 31..38) in the same order. A chart is therefore a monotone alignment:
every assignable structure either matches one position or is left out ("inserted"), and every
position without a structure is absent. Skipped positions between two matched teeth are a gap,
and the physical space between those teeth should match the number and type of the missing
teeth. The score of an alignment is

    sum_matched   w_ptr log pi_p(i) + w_fdi log p_FDI(p | i) + w_occ max_o!=absent log p_p(o)
  + sum_skipped   w_abs [log pi_p(null) + log p_p(absent)]
  + sum_inserted  w_ins
  + sum_gaps     -w_gap (space(a, b) / tooth width - sum_skipped c_type(p))^2
  + sum_end_skips w_end

Exact inference is a dynamic programme over (tooth, position) states. The log-partition gives a
CRF likelihood for training, its gradient gives exact posterior marginals P(position p holds
tooth i) and P(p absent), and max-product gives the best chart. Left-right order inversions are
impossible by construction.
"""
from __future__ import annotations

import math

import torch

from .rule_based import FDI_SLOTS
from .slot_chart import ABSENT, OCCUPANCY, STRUCTURE_TO_OCCUPANCY

JAWS = (list(range(0, 16)), list(range(16, 32)))          # slot indices in image order per jaw
UPPER = torch.tensor([f // 10 in (1, 2) for f in FDI_SLOTS])
TYPE = torch.tensor([{1: 0, 2: 0, 3: 1, 4: 2, 5: 2}.get(f % 10, 3) for f in FDI_SLOTS])   # incisor/canine/premolar/molar
NEG = -1e4
# Optional floor on input log-probabilities. The frozen models are extremely overconfident (median
# pointer log-probability -33), so without a floor the CRF can only shrink their weights towards 0.
FLOOR: float | None = None

PARAM_NAMES = ["w_ptr", "w_fdi", "w_occ", "w_abs", "w_ins", "w_gap", "c_inc", "c_can", "c_pre", "c_mol", "w_end"]
INIT = {"w_ptr": 1.0, "w_fdi": 1.5, "w_occ": 1.0, "w_abs": 1.0, "w_ins": -8.0, "w_gap": 0.0,
        "c_inc": 0.8, "c_can": 0.9, "c_pre": 0.9, "c_mol": 1.3, "w_end": 0.0}


def init_params(**overrides) -> dict[str, torch.Tensor]:
    return {k: torch.tensor(float(overrides.get(k, v)), dtype=torch.float64) for k, v in INIT.items()}


def _skip_counts():
    """cnt[a, b, t]: number of positions of type t strictly between a and b (a, b in -1..16)."""
    cnt = torch.zeros(18, 18, 2, 4, dtype=torch.float64)       # index a+1, b+1, jaw, type
    for jaw, slots in enumerate(JAWS):
        types = TYPE[slots]
        for a in range(-1, 16):
            for b in range(a + 1, 17):
                for p in range(a + 1, b):
                    cnt[a + 1, b + 1, jaw, types[p]] += 1
    return cnt


SKIP_COUNTS = _skip_counts()


def jaw_inputs(row: dict) -> list[dict]:
    """Split one image's model outputs into the two jaws. Assignment of a structure to a jaw uses
    the summed pointer mass of the slot model and the FDI classifier (both are model outputs)."""
    it = row["item"]
    structures = it["structures"]
    n = len(structures)
    log_ptr, log_occ = row["log_ptr"].double(), row["log_occ"].double()
    log_fdi = row["log_fdi"].double() if n else torch.empty(0, 32, dtype=torch.float64)
    if FLOOR is not None:
        log_ptr, log_occ, log_fdi = log_ptr.clamp(min=FLOOR), log_occ.clamp(min=FLOOR), log_fdi.clamp(min=FLOOR)
    out = []
    if n:
        p = log_ptr.exp()[:, 1:]                      # [32, n]
        q = log_fdi.exp().T                           # [32, n]
        upper_mass = p[UPPER].sum(0) + q[UPPER].sum(0)
        lower_mass = p[~UPPER].sum(0) + q[~UPPER].sum(0)
        is_upper = upper_mass >= lower_mass
    for jaw, slots in enumerate(JAWS):
        if n:
            members = [i for i in range(n) if structures[i].get("label") in STRUCTURE_TO_OCCUPANCY
                       and bool(is_upper[i]) == (jaw == 0)]
        else:
            members = []
        cx = [structures[i]["bbox"][0] + structures[i]["bbox"][2] / 2 for i in members]
        order = sorted(range(len(members)), key=lambda k: cx[k])
        tokens = [members[k] for k in order]
        sl = torch.tensor(slots)
        occ_present = log_occ[sl][:, :ABSENT].max(-1).values                       # [16]
        absent = log_ptr[sl, 0] + log_occ[sl, ABSENT]                                # [16]
        if tokens:
            t = torch.tensor(tokens)
            ptr = log_ptr[sl][:, t + 1].T                                            # [m, 16]
            fdi = log_fdi[t][:, sl]                                                  # [m, 16]
            boxes = torch.tensor([structures[i]["bbox"] for i in tokens], dtype=torch.float64)
            width = float(boxes[:, 2].median()) or 1.0
            left, right = boxes[:, 0], boxes[:, 0] + boxes[:, 2]
            space = (left[None, :] - right[:, None]) / width                         # [a, b]: from tooth a to tooth b
        else:
            ptr = fdi = torch.empty(0, 16, dtype=torch.float64)
            space = torch.empty(0, 0, dtype=torch.float64)
        out.append({"jaw": jaw, "slots": slots, "tokens": tokens, "ptr": ptr, "fdi": fdi,
                    "occ_present": occ_present, "absent": absent, "space": space})
    return out


def _scores(J: dict, P: dict):
    """Emission [m,16], per-position skip score [16], and helpers."""
    m = len(J["tokens"])
    emit = P["w_ptr"] * J["ptr"] + P["w_fdi"] * J["fdi"] + P["w_occ"] * J["occ_present"][None, :]
    skip = P["w_abs"] * J["absent"]
    csum = torch.cat([torch.zeros(1, dtype=torch.float64), skip.cumsum(0)])      # csum[k] = sum skip[:k]
    return m, emit, skip, csum


def _between(csum, a, b):
    """Sum of skip scores strictly between positions a and b (a may be -1, b may be 16)."""
    return csum[b] - csum[a + 1]


def _gap_term(J, P, a_tok, b_tok, a_pos, b_pos):
    """Gap penalty between matched teeth a_tok@a_pos and b_tok@b_pos (broadcast over tensors)."""
    c = torch.stack([P["c_inc"], P["c_can"], P["c_pre"], P["c_mol"]])
    expected = (SKIP_COUNTS[a_pos + 1, b_pos + 1, J["jaw"]] * c).sum(-1)
    return -P["w_gap"] * (J["space"][a_tok, b_tok] - expected) ** 2


def _lattice(J: dict, P: dict, offset: torch.Tensor | None = None, semiring: str = "log"):
    """Forward pass. Returns log Z (or max score) and, for max, back-pointers."""
    m, emit, skip, csum = _scores(J, P)
    if offset is not None:
        emit = emit + offset
    reduce = torch.logsumexp if semiring == "log" else (lambda x, dim: x.max(dim).values)
    pos = torch.arange(16)
    end_skip = lambda k: P["w_end"] * k
    empty = m * P["w_ins"] + csum[16] + end_skip(16)
    if m == 0:
        return empty, None
    alpha = torch.full((m, 16), NEG, dtype=torch.float64)
    back = {}
    for i in range(m):
        # start: teeth before i inserted, positions before p skipped (end skip on the left)
        start = i * P["w_ins"] + csum[pos] + end_skip(pos.double())               # [16]
        cands = [start[None, :]]
        if i:
            ip = torch.arange(i)
            # predecessor (i', p') -> (i, p): p' < p
            a_pos = pos[:, None].expand(16, 16)          # p'
            b_pos = pos[None, :].expand(16, 16)          # p
            valid = a_pos < b_pos
            between = csum[b_pos] - csum[(a_pos + 1).clamp(max=16)]
            ins = (i - ip - 1).double() * P["w_ins"]                                 # [i']
            c = torch.stack([P["c_inc"], P["c_can"], P["c_pre"], P["c_mol"]])
            expected = (SKIP_COUNTS[1:17, 1:17, J["jaw"]] * c).sum(-1)              # [p', p]
            gap = -P["w_gap"] * (J["space"][ip, i][:, None, None] - expected[None]) ** 2   # [i',16,16]
            trans = alpha[ip][:, :, None] + ins[:, None, None] + between[None] + gap
            trans = torch.where(valid[None], trans, torch.full_like(trans, NEG))
            flat = trans.reshape(-1, 16)                                             # [(i',p'), p]
            cands.append(flat)
            if semiring == "max":
                allc = torch.cat(cands, 0)
                back[i] = allc.argmax(0)
        allc = torch.cat(cands, 0)
        alpha[i] = reduce(allc, 0) + emit[i]
        if semiring == "max" and not i:
            back[i] = torch.zeros(16, dtype=torch.long)
    finish = alpha + ((m - 1 - torch.arange(m)).double() * P["w_ins"])[:, None] \
        + (csum[16] - csum[pos + 1])[None, :] + end_skip((15 - pos).double())[None, :]
    total = torch.cat([finish.reshape(-1), empty.reshape(1)])
    if semiring == "log":
        return torch.logsumexp(total, 0), None
    best = int(total.argmax())
    return total[best], (best, back, m)


def gold_score(J: dict, P: dict, assignment: dict[int, int]):
    """Score of the reference alignment: assignment maps local tooth index -> position (0..15)."""
    m, emit, skip, csum = _scores(J, P)
    pairs = sorted(assignment.items())
    if any(b[1] <= a[1] for a, b in zip(pairs, pairs[1:])):
        return None                                                                   # not monotone
    s = (m - len(pairs)) * P["w_ins"]
    used = {p for _, p in pairs}
    s = s + sum(skip[p] for p in range(16) if p not in used) if len(used) < 16 else s
    for i, p in pairs:
        s = s + emit[i, p]
    for (ia, pa), (ib, pb) in zip(pairs, pairs[1:]):
        s = s + _gap_term(J, P, ia, ib, torch.tensor(pa), torch.tensor(pb))
    if pairs:
        s = s + P["w_end"] * (pairs[0][1] + 15 - pairs[-1][1])
    else:
        s = s + P["w_end"] * 16
    return s


def reference_assignment(J: dict, targets: dict):
    """Local tooth index -> position from the reference pointer targets; None if not representable."""
    ptr = targets["pointer"]
    tok_to_local = {t: k for k, t in enumerate(J["tokens"])}
    assignment = {}
    for p, slot in enumerate(J["slots"]):
        v = int(ptr[slot])
        if v < 0:
            return None
        if v > 0:
            if v - 1 not in tok_to_local:
                return None                                                           # jaw split disagrees
            assignment[tok_to_local[v - 1]] = p
    return assignment


def decode(row: dict, P: dict, with_marginals: bool = True) -> list[dict]:
    """Best chart (max-product) with exact posterior marginals as slot scores, as 32 records."""
    log_occ = row["log_occ"].double()
    p_occ = log_occ.exp()
    records = [None] * 32
    for J in jaw_inputs(row):
        m = len(J["tokens"])
        with torch.no_grad():
            _, bp = _lattice(J, P, semiring="max")
        matched = {}
        if bp is not None:
            best, back, m = bp
            if best < m * 16:
                i, p = divmod(best, 16)
                while True:
                    matched[i] = p
                    k = int(back[i][p])
                    if k == 0:                       # came from the start row
                        break
                    i, p = divmod(k - 1, 16)
        marg = torch.zeros(m, 16, dtype=torch.float64)
        if with_marginals and m:
            offset = torch.zeros(m, 16, dtype=torch.float64, requires_grad=True)
            logz, _ = _lattice(J, {k: v.detach() for k, v in P.items()}, offset=offset)
            (g,) = torch.autograd.grad(logz, offset)
            marg = g.clamp(0, 1)
        pos_to_tok = {p: i for i, p in matched.items()}
        for p, slot in enumerate(J["slots"]):
            if p in pos_to_tok:
                i = pos_to_tok[p]
                occ = p_occ[slot].clone(); occ[ABSENT] = 0.0
                state = int(occ.argmax())
                prob = float(marg[i, p]) * float(occ[state] / occ.sum().clamp(min=1e-12)) if m else 0.0
                token = J["tokens"][i]
            else:
                state = ABSENT
                prob = float(1 - marg[:, p].sum()) if m else 1.0
                token = None
            prob = min(max(prob, 1e-12), 1.0)
            records[slot] = {"fdi": FDI_SLOTS[slot], "token": token, "occupancy": OCCUPANCY[state],
                             "p_joint": prob, "log_p_joint": math.log(prob), "score": prob}
    return records


def nll(rows: list[dict], P: dict, l2: float = 1e-3):
    """Mean CRF negative log-likelihood over representable reference jaws."""
    total, count = torch.zeros((), dtype=torch.float64), 0
    for row in rows:
        for J in jaw_inputs(row):
            a = reference_assignment(J, row["item"]["targets"])
            if a is None:
                continue
            g = gold_score(J, P, a)
            if g is None:
                continue
            logz, _ = _lattice(J, P)
            total = total + (logz - g)
            count += 1
    reg = sum((P[k] - torch.tensor(INIT[k], dtype=torch.float64)) ** 2 for k in P)
    return total / max(count, 1) + l2 * reg, count


def prepare(rows: list[dict]) -> list[tuple[dict, dict]]:
    """Pre-split jaws and reference alignments once (they do not depend on the parameters)."""
    out = []
    for row in rows:
        for J in jaw_inputs(row):
            a = reference_assignment(J, row["item"]["targets"])
            if a is None:
                continue
            pairs = sorted(a.items())
            if any(b[1] <= x[1] for x, b in zip(pairs, pairs[1:])):
                continue
            out.append((J, a))
    return out


def nll_prepared(prepared, P: dict, l2: float = 1e-3):
    total = torch.zeros((), dtype=torch.float64)
    for J, a in prepared:
        logz, _ = _lattice(J, P)
        total = total + (logz - gold_score(J, P, a))
    reg = sum((P[k] - torch.tensor(INIT[k], dtype=torch.float64)) ** 2 for k in P)
    return total / max(len(prepared), 1) + l2 * reg


def fit(prepared, P: dict, trainable: list[str], steps: int = 60, lr: float = 0.08, log=None) -> dict:
    """Adam on the CRF likelihood; returns detached parameters."""
    P = {k: v.clone().requires_grad_(k in trainable) for k, v in P.items()}
    opt = torch.optim.Adam([P[k] for k in trainable], lr=lr)
    for step in range(steps):
        opt.zero_grad()
        loss = nll_prepared(prepared, P)
        loss.backward()
        opt.step()
        with torch.no_grad():                      # keep the gap weight and widths physical
            P["w_gap"].clamp_(min=0.0)
            for k in ("c_inc", "c_can", "c_pre", "c_mol"):
                P[k].clamp_(0.2, 2.5)
        if log and (step % 10 == 0 or step == steps - 1):
            log(step, float(loss))
    return {k: v.detach() for k, v in P.items()}


# ----------------------------------------------------------------- batched training path
def prepare_batch(prepared) -> dict:
    """Pad all jaws to one batch so the forward algorithm runs as one loop over tooth index."""
    B = len(prepared)
    M = max([len(J["tokens"]) for J, _ in prepared] + [1])
    f64 = dict(dtype=torch.float64)
    batch = {"m": torch.zeros(B, dtype=torch.long), "jaw": torch.zeros(B, dtype=torch.long),
             "ptr": torch.zeros(B, M, 16, **f64), "fdi": torch.zeros(B, M, 16, **f64),
             "occ": torch.zeros(B, 16, **f64), "absent": torch.zeros(B, 16, **f64),
             "space": torch.zeros(B, M, M, **f64), "valid": torch.zeros(B, M, dtype=torch.bool),
             "gold_match": torch.zeros(B, M, 16, **f64), "gold_skip": torch.zeros(B, 16, **f64),
             "gold_ins": torch.zeros(B, **f64), "gold_end": torch.zeros(B, **f64)}
    gap_idx = []
    for b, (J, a) in enumerate(prepared):
        m = len(J["tokens"])
        batch["m"][b], batch["jaw"][b] = m, J["jaw"]
        batch["occ"][b], batch["absent"][b] = J["occ_present"], J["absent"]
        if m:
            batch["ptr"][b, :m], batch["fdi"][b, :m] = J["ptr"], J["fdi"]
            batch["space"][b, :m, :m] = J["space"]
            batch["valid"][b, :m] = True
        pairs = sorted(a.items())
        used = set()
        for i, p in pairs:
            batch["gold_match"][b, i, p] = 1.0
            used.add(p)
        for p in range(16):
            if p not in used:
                batch["gold_skip"][b, p] = 1.0
        batch["gold_ins"][b] = m - len(pairs)
        batch["gold_end"][b] = (pairs[0][1] + 15 - pairs[-1][1]) if pairs else 16
        for (ia, pa), (ib, pb) in zip(pairs, pairs[1:]):
            gap_idx.append((b, ia, ib, pa, pb))
    batch["gap_idx"] = torch.tensor(gap_idx, dtype=torch.long).reshape(-1, 5)
    batch["M"] = M
    return batch


def nll_batch(batch: dict, P: dict, l2: float = 1e-3):
    B, M = batch["m"].shape[0], batch["M"]
    emit = P["w_ptr"] * batch["ptr"] + P["w_fdi"] * batch["fdi"] + P["w_occ"] * batch["occ"][:, None, :]
    emit = torch.where(batch["valid"][:, :, None], emit, torch.full_like(emit, NEG))
    skip = P["w_abs"] * batch["absent"]                                                # [B,16]
    csum = torch.cat([torch.zeros(B, 1, dtype=torch.float64), skip.cumsum(1)], 1)       # [B,17]
    c = torch.stack([P["c_inc"], P["c_can"], P["c_pre"], P["c_mol"]])
    expected_j = (SKIP_COUNTS[1:17, 1:17] * c).sum(-1)                                  # [16,16,2]
    expected = expected_j.permute(2, 0, 1)[batch["jaw"]]                               # [B,16,16]
    pos = torch.arange(16)
    a_pos, b_pos = pos[:, None].expand(16, 16), pos[None, :].expand(16, 16)
    valid_pp = (a_pos < b_pos)
    between = csum[:, b_pos] - csum[:, (a_pos + 1).clamp(max=16)]                      # [B,16,16]
    alphas = []
    for i in range(M):
        start = i * P["w_ins"] + csum[:, :16] + P["w_end"] * pos.double()[None]         # [B,16]
        cands = [start[:, None, :]]
        if i:
            prev = torch.stack(alphas, 1)                                               # [B,i,16]
            ins = (i - torch.arange(i) - 1).double() * P["w_ins"]                       # [i]
            gap = -P["w_gap"] * (batch["space"][:, :i, i][:, :, None, None] - expected[:, None]) ** 2   # [B,i,16,16]
            trans = prev[:, :, :, None] + ins[None, :, None, None] + between[:, None] + gap
            trans = torch.where(valid_pp[None, None], trans, torch.full_like(trans, NEG))
            cands.append(trans.reshape(B, -1, 16))
        alphas.append(torch.logsumexp(torch.cat(cands, 1), 1) + emit[:, i])
    alpha = torch.stack(alphas, 1)                                                      # [B,M,16]
    m = batch["m"].double()
    finish = alpha + ((m[:, None] - 1 - torch.arange(M).double()[None]) * P["w_ins"])[:, :, None] \
        + (csum[:, 16:17] - csum[:, 1:17])[:, None, :] + (P["w_end"] * (15 - pos).double())[None, None]
    empty = m * P["w_ins"] + csum[:, 16] + P["w_end"] * 16
    logz = torch.logsumexp(torch.cat([finish.reshape(B, -1), empty[:, None]], 1), 1)
    gold = (emit.clamp(min=NEG / 2) * batch["gold_match"]).sum((1, 2)) + (skip * batch["gold_skip"]).sum(1) \
        + batch["gold_ins"] * P["w_ins"] + batch["gold_end"] * P["w_end"]
    g = batch["gap_idx"]
    if len(g):
        e = expected[g[:, 0], g[:, 3], g[:, 4]]
        gp = -P["w_gap"] * (batch["space"][g[:, 0], g[:, 1], g[:, 2]] - e) ** 2
        gold = gold.index_add(0, g[:, 0], gp)
    reg = sum((P[k] - torch.tensor(INIT[k], dtype=torch.float64)) ** 2 for k in P)
    return (logz - gold).mean() + l2 * reg


def fit_batch(batch, P: dict, trainable: list[str], steps: int = 150, lr: float = 0.05, log=None) -> dict:
    P = {k: v.clone().requires_grad_(k in trainable) for k, v in P.items()}
    opt = torch.optim.Adam([P[k] for k in trainable], lr=lr)
    for step in range(steps):
        opt.zero_grad()
        loss = nll_batch(batch, P)
        loss.backward()
        opt.step()
        with torch.no_grad():
            P["w_gap"].clamp_(min=0.0)
            for k in ("c_inc", "c_can", "c_pre", "c_mol"):
                P[k].clamp_(0.2, 2.5)
        if log and (step % 25 == 0 or step == steps - 1):
            log(step, float(loss.detach()))
    return {k: v.detach() for k, v in P.items()}

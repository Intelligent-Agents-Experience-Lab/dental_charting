"""Absence-aware slot-query chart model.

The chart is predicted directly as 32 FDI slots instead of numbering detections
and post-hoc filling gaps. Each slot query

* points to one structure token **or to a learned null token** (= no structure in
  this slot), and
* predicts an occupancy state from :data:`OCCUPANCY`, including ``absent``.

Decoding is a one-to-one assignment (Hungarian) over joint pointer and occupancy log-probabilities,
so two slots never claim the same structure. Anatomical ordering is **not**
imposed; it is measured afterwards (see ``evaluation/chart_metrics.py``) so that
ordering violations remain an observable failure mode, not a hidden repair.

Inputs are frozen per-structure visual features plus normalised box geometry, so
features can be cached once per image exactly as for the contextual FDI head.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .rule_based import FDI_SLOTS

OCCUPANCY = ["natural", "implant", "pontic", "residual_root", "absent"]
ABSENT = OCCUPANCY.index("absent")
STRUCTURE_TO_OCCUPANCY = {"tooth_instance": "natural", "implant": "implant",
                          "pontic": "pontic", "residual_root": "residual_root"}
# Supernumerary teeth never occupy one of the 32 permanent slots.
NON_SLOT_STRUCTURES = {"supernumerary_tooth"}


class SlotChartNet(nn.Module):
    def __init__(self, feature_dim: int, dimension: int = 192, encoder_layers: int = 2,
                 decoder_layers: int = 2, heads: int = 4, dropout: float = 0.1, use_geometry: bool = True):
        super().__init__()
        self.visual = nn.Linear(feature_dim, dimension)
        self.geometry = nn.Sequential(nn.Linear(4, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.use_geometry = use_geometry
        self.null_token = nn.Parameter(torch.zeros(1, dimension))
        layer = lambda: nn.TransformerEncoderLayer(dimension, heads, dimension * 4, dropout, activation="gelu",
                                                   batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer(), encoder_layers, enable_nested_tensor=False) if encoder_layers else nn.Identity()
        self.slot_queries = nn.Embedding(32, dimension)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(dimension, heads, dimension * 4, dropout, activation="gelu",
                                       batch_first=True, norm_first=True), decoder_layers)
        self.norm = nn.LayerNorm(dimension)
        self.occupancy = nn.Linear(dimension, len(OCCUPANCY))
        self.query_key = nn.Linear(dimension, dimension)
        self.token_key = nn.Linear(dimension, dimension)
        self.scale = dimension ** -0.5
        nn.init.normal_(self.slot_queries.weight, std=0.02)
        nn.init.normal_(self.null_token, std=0.02)

    def forward(self, features: torch.Tensor, geometry: torch.Tensor) -> dict:
        """features [N, F], geometry [N, 4] (cx, cy, w, h normalised); N may be 0."""
        if features.ndim != 2 or geometry.shape != (features.shape[0], 4):
            raise ValueError("Expected features [N,F] and geometry [N,4]")
        tokens = self.visual(features)
        if self.use_geometry and len(tokens):
            tokens = tokens + self.geometry(geometry)
        memory = torch.cat([self.null_token, tokens], 0).unsqueeze(0)       # index 0 = null
        memory = self.context(memory)
        slots = self.decoder(self.slot_queries.weight.unsqueeze(0), memory).squeeze(0)
        slots = self.norm(slots)
        pointer = self.query_key(slots) @ self.token_key(memory.squeeze(0)).T * self.scale   # [32, N+1]
        return {"pointer_logits": pointer, "occupancy_logits": self.occupancy(slots)}


def build_slot_targets(structures: list[dict], fdi_state: str, absent_weight: float = 0.5,
                       require_all_numbered_for_absent: bool = True) -> dict:
    """Slot-level targets from one image's structure annotations.

    Args:
        structures: dicts with ``label`` (structure category) and optional ``fdi``.
            Their order defines token indices (token k -> pointer index k+1).
        fdi_state: image supervision state for ``fdi_slot`` (E/P/N/U).
        absent_weight: loss weight of inferred ``absent`` slots (W supervision).
        require_all_numbered_for_absent: only infer absence when every assignable
            structure in the image carries a valid FDI number; otherwise an
            unnumbered implant/pontic could occupy the "empty" slot.

    Returns tensors: ``pointer`` [32] (-100 unknown, 0 null, k+1 token k),
    ``occupancy`` [32] (-100 unknown), ``weight`` [32].
    """
    pointer = torch.full((32,), -100, dtype=torch.long)
    occupancy = torch.full((32,), -100, dtype=torch.long)
    weight = torch.zeros(32)
    claims: dict[int, list[int]] = {}
    assignable = [item for item in structures if item.get("label") in STRUCTURE_TO_OCCUPANCY]
    all_numbered = all(item.get("fdi") in FDI_SLOTS for item in assignable)
    if fdi_state in {"E", "P"}:
        for k, item in enumerate(structures):
            if item.get("label") in STRUCTURE_TO_OCCUPANCY and item.get("fdi") in FDI_SLOTS:
                claims.setdefault(FDI_SLOTS.index(item["fdi"]), []).append(k)
    for j, tokens in claims.items():
        if len(tokens) != 1:          # conflicting reference: leave the slot unsupervised
            continue
        k = tokens[0]
        pointer[j] = k + 1
        occupancy[j] = OCCUPANCY.index(STRUCTURE_TO_OCCUPANCY[structures[k]["label"]])
        weight[j] = 1.0
    if fdi_state == "E" and (all_numbered or not require_all_numbered_for_absent):
        for j in range(32):
            if j not in claims:
                pointer[j] = 0
                occupancy[j] = ABSENT
                weight[j] = absent_weight
    return {"pointer": pointer, "occupancy": occupancy, "weight": weight}


def slot_chart_loss(outputs: dict, targets: dict, occupancy_weight: float = 1.0) -> torch.Tensor:
    w = targets["weight"].to(outputs["pointer_logits"].device)
    ptr_t = targets["pointer"].to(w.device)
    occ_t = targets["occupancy"].to(w.device)
    terms = []
    m = ptr_t >= 0
    if m.any():
        ce = F.cross_entropy(outputs["pointer_logits"][m], ptr_t[m], reduction="none")
        terms.append((ce * w[m]).sum() / w[m].sum().clamp_min(1e-6))
    m = occ_t >= 0
    if m.any():
        ce = F.cross_entropy(outputs["occupancy_logits"][m], occ_t[m], reduction="none")
        terms.append(occupancy_weight * (ce * w[m]).sum() / w[m].sum().clamp_min(1e-6))
    if not terms:
        return outputs["pointer_logits"].sum() * 0.0
    return torch.stack(terms).sum()


@torch.no_grad()
def decode_slot_chart(outputs: dict) -> list[dict]:
    """One-to-one decoding. Returns 32 slot records in FDI_SLOTS order.

    ``token`` is the structure index or None (null). ``score`` is the joint
    confidence p(pointer) * p(occupancy); it is uncalibrated and is meant to be
    thresholded using independent data by ``calibration.risk_control``. The
    raw score need not be a calibrated probability.
    """
    from scipy.optimize import linear_sum_assignment
    log_ptr = F.log_softmax(outputs["pointer_logits"].float(), -1).cpu()
    log_occ = F.log_softmax(outputs["occupancy_logits"].float(), -1).cpu()
    p_occ = log_occ.exp()
    n_tokens = log_ptr.shape[1] - 1
    # Columns: N structure tokens, then one private null column per slot.
    cost = torch.full((32, n_tokens + 32), 1e6)
    if n_tokens:
        cost[:, :n_tokens] = -(log_ptr[:, 1:] + log_occ[:, :ABSENT].max(-1).values[:, None])
    cost[torch.arange(32), n_tokens + torch.arange(32)] = -(log_ptr[:, 0] + log_occ[:, ABSENT])
    rows, cols = linear_sum_assignment(cost.numpy())
    records = [None] * 32
    for j, col in zip(rows.tolist(), cols.tolist()):
        token = col if col < n_tokens else None
        p_pointer = float(log_ptr[j, col + 1].exp()) if token is not None else float(log_ptr[j, 0].exp())
        if token is None:
            state = ABSENT
        else:
            occ = p_occ[j].clone()
            occ[ABSENT] = 0.0
            state = int(occ.argmax())
        records[j] = {"fdi": FDI_SLOTS[j], "token": token, "occupancy": OCCUPANCY[state],
                      "p_pointer": p_pointer, "p_occupancy": float(p_occ[j, state]),
                      "score": p_pointer * float(p_occ[j, state])}
    return records


def slot_correctness(records: list[dict], targets: dict) -> list[dict]:
    """Mark each decoded slot correct/incorrect against reference targets."""
    out = []
    for j, rec in enumerate(records):
        ptr, occ = int(targets["pointer"][j]), int(targets["occupancy"][j])
        assessable = ptr >= 0 and occ >= 0
        predicted_ptr = 0 if rec["token"] is None else rec["token"] + 1
        correct = (assessable and predicted_ptr == ptr and rec["occupancy"] in OCCUPANCY
                   and OCCUPANCY.index(rec["occupancy"]) == occ)
        out.append({**rec, "assessable": bool(assessable), "correct": bool(correct),
                    "reference_absent": bool(assessable and ptr == 0)})
    return out

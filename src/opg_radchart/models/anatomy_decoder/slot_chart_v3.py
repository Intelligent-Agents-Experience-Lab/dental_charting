"""Slot-query chart model, v3.

Changes from v2 (``slot_chart.py``, kept unchanged for reproducibility):

1. **Arch context.** Each structure token also receives its position in the dental arch,
   computed from box geometry alone: upper/lower jaw (2-means on height), rank along the
   jaw, number of structures in the jaw, gaps to both neighbours in median tooth widths,
   first/last flags, and horizontal and vertical offsets. Off-by-one shifts around gaps
   were 87% of v2's numbering errors; these features describe exactly that context.
2. **Unused-tooth penalty in decoding.** v2 could leave a detected tooth unassigned at no
   cost (2.5% of slots were false "absent"). Decoding now adds a cost for every assignable
   structure left out of the chart. The penalty is chosen on validation data only.
3. **Ensembles.** Pointer and occupancy log-probabilities are averaged over checkpoints
   before decoding.
4. **A score with resolution near 1.** v2's joint probability saturated (82% of slots at
   >= 0.999), which left risk control nothing to threshold. ``rank_score`` =
   exp(-sqrt(-log p)) is a monotone transform of the same probability that spreads the
   top of the range; ``p_joint`` is kept.

Mirror and tooth-drop augmentation live in ``scripts/train_slot_chart_v3.py``.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .rule_based import FDI_SLOTS
from .slot_chart import ABSENT, OCCUPANCY, STRUCTURE_TO_OCCUPANCY

ARCH_DIM = 9
MIRROR_QUADRANT = {1: 2, 2: 1, 3: 4, 4: 3}


def mirror_fdi(fdi):
    """FDI number of the same tooth after a left-right flip of the radiograph."""
    if fdi not in FDI_SLOTS:
        return fdi
    return MIRROR_QUADRANT[fdi // 10] * 10 + fdi % 10


def _two_means(values: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """Boolean mask of the lower-valued cluster (upper jaw: smaller image y)."""
    if len(values) < 2 or float(values.max() - values.min()) < 1e-6:
        return torch.ones_like(values, dtype=torch.bool)
    lo, hi = values.min(), values.max()
    mask = values < (lo + hi) / 2
    for _ in range(iterations):
        if mask.all() or (~mask).all():
            break
        lo, hi = values[mask].mean(), values[~mask].mean()
        new = (values - lo).abs() <= (values - hi).abs()
        if torch.equal(new, mask):
            break
        mask = new
    return mask


def arch_context(geometry: torch.Tensor) -> torch.Tensor:
    """[N,4] normalised (cx, cy, w, h) -> [N, ARCH_DIM] arch-position features.

    Left-right symmetric by construction: mirroring cx -> 1 - cx maps rank -> 1 - rank,
    swaps the two gaps and the first/last flags, and negates the horizontal offset.
    """
    n = geometry.shape[0]
    out = geometry.new_zeros(n, ARCH_DIM)
    if n == 0:
        return out
    cx, cy, w, h = geometry.unbind(1)
    med_w = w.median().clamp_min(1e-4)
    med_h = h.median().clamp_min(1e-4)
    upper = _two_means(cy)
    for jaw_mask, flag in ((upper, 1.0), (~upper, 0.0)):
        idx = jaw_mask.nonzero().flatten()
        if len(idx) == 0:
            continue
        order = idx[torch.argsort(cx[idx])]
        m = len(order)
        xs = cx[order]
        half = w[order] / 2
        gap_left = torch.full((m,), 3.0, dtype=geometry.dtype, device=geometry.device)
        gap_right = gap_left.clone()
        if m > 1:
            between = (xs[1:] - xs[:-1] - half[1:] - half[:-1]) / med_w
            between = between.clamp(-1.0, 3.0)
            gap_left[1:] = between
            gap_right[:-1] = between
        rank = torch.arange(m, dtype=geometry.dtype, device=geometry.device) / max(m - 1, 1)
        if m == 1:
            rank[:] = 0.5
        midline = (xs.min() + xs.max()) / 2
        jaw_cy = cy[order].mean()
        rows = torch.stack([
            torch.full((m,), flag, dtype=geometry.dtype, device=geometry.device),
            rank,
            torch.full((m,), m / 16.0, dtype=geometry.dtype, device=geometry.device),
            gap_left,
            gap_right,
            (torch.arange(m, device=geometry.device) == 0).to(geometry.dtype),
            (torch.arange(m, device=geometry.device) == m - 1).to(geometry.dtype),
            ((xs - midline) / med_w / 8.0).clamp(-3, 3),
            ((cy[order] - jaw_cy) / med_h).clamp(-3, 3),
        ], 1)
        out[order] = rows
    return out


class SlotChartNetV3(nn.Module):
    """v2 architecture with arch-context features added to each structure token."""

    def __init__(self, feature_dim: int, dimension: int = 192, encoder_layers: int = 2,
                 decoder_layers: int = 2, heads: int = 4, dropout: float = 0.1, use_geometry: bool = True,
                 use_arch_context: bool = True):
        super().__init__()
        self.use_geometry, self.use_arch_context = use_geometry, use_arch_context
        self.visual = nn.Linear(feature_dim, dimension)
        geo_in = 4 + (ARCH_DIM if use_arch_context else 0)
        self.geometry = nn.Sequential(nn.Linear(geo_in, dimension), nn.GELU(), nn.Linear(dimension, dimension))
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
        if features.ndim != 2 or geometry.shape != (features.shape[0], 4):
            raise ValueError("Expected features [N,F] and geometry [N,4]")
        tokens = self.visual(features)
        if self.use_geometry and len(tokens):
            geo = geometry
            if self.use_arch_context:
                geo = torch.cat([geometry, arch_context(geometry)], 1)
            tokens = tokens + self.geometry(geo)
        memory = torch.cat([self.null_token, tokens], 0).unsqueeze(0)
        memory = self.context(memory)
        slots = self.norm(self.decoder(self.slot_queries.weight.unsqueeze(0), memory).squeeze(0))
        pointer = self.query_key(slots) @ self.token_key(memory.squeeze(0)).T * self.scale
        return {"pointer_logits": pointer, "occupancy_logits": self.occupancy(slots)}


def ensemble_log_probs(outputs: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Average log-probabilities (log of the mean probability) across models."""
    log_ptr = torch.stack([F.log_softmax(o["pointer_logits"].float(), -1) for o in outputs])
    log_occ = torch.stack([F.log_softmax(o["occupancy_logits"].float(), -1) for o in outputs])
    k = math.log(len(outputs))
    return torch.logsumexp(log_ptr, 0) - k, torch.logsumexp(log_occ, 0) - k


def rank_score(log_p: float) -> float:
    """Monotone in p; keeps resolution where p is within 1e-4 of 1."""
    return math.exp(-math.sqrt(max(-log_p, 0.0)))


@torch.no_grad()
def decode_slot_chart_v3(log_ptr: torch.Tensor, log_occ: torch.Tensor, assignable: list[bool] | None = None,
                         unused_penalty: float = 0.0) -> list[dict]:
    """One-to-one decoding with a cost for leaving an assignable structure out of the chart.

    Rows: 32 slots + N "discard" rows. Columns: N structure tokens + 32 slot-private nulls.
    A slot takes a token or its own null; a discard row takes any token at
    ``unused_penalty`` (0 for non-assignable structures such as supernumerary teeth) or
    any null at no cost. With ``unused_penalty = 0`` this equals v2 decoding.
    """
    from scipy.optimize import linear_sum_assignment
    log_ptr, log_occ = log_ptr.double().cpu(), log_occ.double().cpu()
    p_occ = log_occ.exp()
    n = log_ptr.shape[1] - 1
    assignable = assignable if assignable is not None else [True] * n
    big = 1e6
    cost = torch.full((32 + n, n + 32), big, dtype=torch.float64)
    if n:
        cost[:32, :n] = -(log_ptr[:, 1:] + log_occ[:, :ABSENT].max(-1).values[:, None])
        penalty = torch.tensor([unused_penalty if a else 0.0 for a in assignable], dtype=torch.float64)
        cost[32:, :n] = penalty[None, :].expand(n, n)
        cost[32:, n:] = 0.0
    cost[torch.arange(32), n + torch.arange(32)] = -(log_ptr[:, 0] + log_occ[:, ABSENT])
    rows, cols = linear_sum_assignment(cost.numpy())
    records = [None] * 32
    for r, col in zip(rows.tolist(), cols.tolist()):
        if r >= 32:
            continue
        token = col if col < n else None
        lp_pointer = float(log_ptr[r, col + 1]) if token is not None else float(log_ptr[r, 0])
        if token is None:
            state = ABSENT
        else:
            occ = p_occ[r].clone()
            occ[ABSENT] = 0.0
            state = int(occ.argmax())
        lp = lp_pointer + float(log_occ[r, state])
        records[r] = {"fdi": FDI_SLOTS[r], "token": token, "occupancy": OCCUPANCY[state],
                      "p_pointer": math.exp(lp_pointer), "p_occupancy": float(p_occ[r, state]),
                      "log_p_joint": lp, "p_joint": math.exp(lp), "score": rank_score(lp)}
    return records


def assignable_mask(structures: list[dict]) -> list[bool]:
    return [s.get("label") in STRUCTURE_TO_OCCUPANCY for s in structures]

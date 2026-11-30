"""Temperature scaling (Guo et al., 2017) fitted only on a calibration partition."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor | None = None,
                    binary: bool | None = None, max_iter: int = 200) -> torch.Tensor:
    """Return T > 0 minimising NLL of ``logits / T``.

    * Multiclass: ``logits`` [N, K], ``labels`` [N] (int, -100 ignored) -> scalar T.
    * Multi-label binary: ``logits`` [N, C], ``labels`` [N, C] in {0,1}, optional
      ``mask`` [N, C] of entries with a valid reference -> one T per column.
    """
    logits = logits.detach().float()
    if binary is None:
        binary = labels.shape == logits.shape
    if binary:
        mask = torch.ones_like(logits, dtype=torch.bool) if mask is None else mask.bool()
        temps = []
        for c in range(logits.shape[1]):
            m = mask[:, c]
            if m.sum() < 2 or labels[m, c].min() == labels[m, c].max():
                temps.append(torch.tensor(1.0))  # not estimable; leave uncalibrated
                continue
            temps.append(_fit(lambda t: F.binary_cross_entropy_with_logits(logits[m, c] / t, labels[m, c].float()), max_iter))
        return torch.stack(temps)
    keep = labels >= 0
    return _fit(lambda t: F.cross_entropy(logits[keep] / t, labels[keep]), max_iter)


def _fit(nll, max_iter):
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = nll(log_t.exp())
        loss.backward()
        return loss

    optimizer.step(closure)
    return log_t.detach().exp().squeeze().clamp(0.05, 20.0)


def apply_temperature(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    return logits / temperature

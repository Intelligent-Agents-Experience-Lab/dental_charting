"""Cluster bootstrap confidence intervals (resample images/patients, not structures)."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def bootstrap_ci(statistic: Callable[[np.ndarray], float], n_units: int, clusters: Sequence | None = None,
                 resamples: int = 2000, level: float = 0.95, seed: int = 20261023) -> dict:
    """Percentile CI for ``statistic(indices)``.

    ``statistic`` receives an integer index array into the evaluation units and
    returns a float (or None when undefined for that resample). With ``clusters``
    (e.g. image or patient id per unit) whole clusters are resampled, which is
    required whenever several structures come from one image.
    """
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_units)
    point = statistic(all_idx)
    if clusters is None:
        groups = [np.array([i]) for i in all_idx]
    else:
        clusters = np.asarray(clusters)
        groups = [np.nonzero(clusters == c)[0] for c in np.unique(clusters)]
    values = []
    for _ in range(resamples):
        pick = rng.integers(0, len(groups), len(groups))
        value = statistic(np.concatenate([groups[k] for k in pick]))
        if value is not None and np.isfinite(value):
            values.append(value)
    if point is None or len(values) < resamples * 0.5:
        return {"estimate": point, "ci_low": None, "ci_high": None, "resamples": len(values),
                "note": "statistic undefined in too many resamples"}
    lo, hi = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi), "level": level,
            "resamples": len(values), "unit": "cluster" if clusters is not None else "row",
            "n_clusters": len(groups)}

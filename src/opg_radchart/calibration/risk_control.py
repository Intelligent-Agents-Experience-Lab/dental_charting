"""Distribution-free control of errors in automatically filled chart slots.

Setting. For image i and slot j the chart model emits a confidence s_ij and a
proposed slot entry; the reference says whether that entry is correct. Slots with
s_ij >= lambda are auto-filled; the rest go to the dentist. Two risks are
supported:

* **Slot error rate** (default): L_i(lambda) = #{auto-filled and wrong} / #{assessable
  slots}. Non-increasing in lambda, bounded in [0, 1] -> conformal risk control
  (Angelopoulos et al., ICLR 2024) gives E[L_test(lambda_hat)] <= alpha.
* **Auto-fill false-discovery proportion**: L_i(lambda) = #{wrong}/#{auto-filled}.
  Not monotone -> Learn-then-Test (Angelopoulos et al., 2021) with
  Hoeffding-Bentkus p-values and fixed-sequence testing gives
  P(R(lambda_hat) <= alpha) >= 1 - delta for the population mean FDP,
  not for each patient's FDP or the realised finite test-set mean.

Both guarantees need calibration and test images to be exchangeable. Pooling
public sources breaks that under source shift, so :func:`mondrian_calibrate`
calibrates within each group (source, scanner, site) and abstains for groups
with too few calibration images. Thresholds are fitted only on the calibration
partition and must be frozen before the test partition is scored.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ----------------------------------------------------------------------------- losses

def _as_np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(x)


def _slot_inputs(scores, correct, valid, thresholds):
    s = _as_np(scores).astype(float)
    c, v = _as_np(correct), _as_np(valid)
    t = np.asarray(thresholds, dtype=float)
    if s.ndim != 2 or not s.size or c.shape != s.shape or v.shape != s.shape:
        raise ValueError("scores/correct/valid must have equal nonempty [images,slots] shapes")
    if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError("Scores must be finite probabilities in [0,1]")
    if not np.isin(c, [False, True]).all() or not np.isin(v, [False, True]).all():
        raise ValueError("correct and valid must be Boolean or binary")
    if t.ndim != 1 or not len(t) or np.isnan(t).any():
        raise ValueError("Thresholds must be a nonempty one-dimensional array without NaN")
    if np.any(v.sum(1) == 0):
        raise ValueError("Images without assessable references cannot calibrate or estimate risk")
    return s, c.astype(bool), v.astype(bool), t


def _calibration_inputs(loss, thresholds, alpha, bound=1.0):
    loss, t = np.asarray(loss, dtype=float), np.asarray(thresholds, dtype=float)
    if not math.isfinite(bound) or bound <= 0 or not 0 < alpha < bound:
        raise ValueError("Require 0 < alpha < bound and a finite positive bound")
    if loss.ndim != 2 or not loss.size or t.ndim != 1 or loss.shape[1] != len(t):
        raise ValueError("Loss must be a nonempty [images,thresholds] matrix matching the grid")
    if not np.isfinite(loss).all() or np.any((loss < 0) | (loss > bound)):
        raise ValueError("Calibration losses must be finite and within the stated bound")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Calibration grid must be finite and strictly increasing")
    return loss, t


def slot_loss_matrix(scores, correct, valid, thresholds):
    """Per-image slot-error and coverage curves.

    Args:
        scores: [n, J] confidence for each slot entry.
        correct: [n, J] bool, entry agrees with the reference.
        valid: [n, J] bool, slot has an assessable reference (others ignored).
        thresholds: [L] increasing grid.
    Returns:
        loss [n, L] (non-increasing in the grid), coverage [n, L].
    """
    s, c, v, t = _slot_inputs(scores, correct, valid, thresholds)
    auto = (s[:, :, None] >= t[None, None, :]) & v[:, :, None]
    denom = np.maximum(v.sum(1), 1)[:, None]
    loss = (auto & ~c[:, :, None]).sum(1) / denom
    coverage = auto.sum(1) / denom
    return loss, coverage


def fdr_loss_matrix(scores, correct, valid, thresholds):
    """Per-image false-discovery proportion among auto-filled slots (0 if none)."""
    s, c, v, t = _slot_inputs(scores, correct, valid, thresholds)
    auto = (s[:, :, None] >= t[None, None, :]) & v[:, :, None]
    wrong = (auto & ~c[:, :, None]).sum(1)
    n_auto = auto.sum(1)
    loss = np.where(n_auto > 0, wrong / np.maximum(n_auto, 1), 0.0)
    coverage = n_auto / np.maximum(v.sum(1), 1)[:, None]
    return loss, coverage


def chart_event_loss_matrix(scores, correct, valid, thresholds):
    """Indicator that at least one accepted entry is wrong in an image.

    This monotone [0,1] loss makes CRC control the marginal probability of any
    accepted chart error on a fresh exchangeable image. The correctness scope
    (occupancy only versus all findings) is defined by the supplied reference.
    """
    loss, coverage = slot_loss_matrix(scores, correct, valid, thresholds)
    return (loss > 0).astype(float), coverage


# --------------------------------------------------------------- conformal risk control

def conformal_risk_control(loss, thresholds, alpha, bound=1.0):
    """Smallest threshold with (n/(n+1)) R_hat + B/(n+1) <= alpha.

    ``loss`` must be non-increasing along the threshold grid (checked).
    Returns ``threshold = inf`` (abstain on everything) if no grid point qualifies.
    """
    loss, thresholds = _calibration_inputs(loss, thresholds, alpha, bound)
    n = loss.shape[0]
    if n == 0:
        raise ValueError("Empty calibration set")
    if np.any(np.diff(loss, axis=1) > 1e-12):
        raise ValueError("Loss is not monotone in the threshold; use learn_then_test")
    risk = loss.mean(0)
    adjusted = n / (n + 1) * risk + bound / (n + 1)
    ok = np.nonzero(adjusted <= alpha)[0]
    index = int(ok[0]) if len(ok) else None
    return {"method": "conformal_risk_control", "alpha": alpha, "n_calibration": n,
            "threshold": float(thresholds[index]) if index is not None else math.inf,
            "index": index, "calibration_risk": float(risk[index]) if index is not None else None,
            "guarantee": "Expected loss over calibration samples and a fresh exchangeable image <= alpha",
            "not_guaranteed": "Per-patient loss, realised test-set risk, or arbitrary distribution shift"}


# ------------------------------------------------------------------- learn then test

def _kl_bernoulli(a, b):
    a = min(max(a, 1e-12), 1 - 1e-12)
    b = min(max(b, 1e-12), 1 - 1e-12)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def hoeffding_bentkus_pvalue(risk_hat: float, n: int, alpha: float) -> float:
    """Valid p-value for H0: R > alpha with losses in [0, 1] (Bates et al., 2021)."""
    from scipy.stats import binom
    if not isinstance(n, (int, np.integer)) or n <= 0 or not 0 < alpha < 1 or not 0 <= risk_hat <= 1:
        raise ValueError("Require positive integer n, 0 < alpha < 1, and risk_hat in [0,1]")
    if risk_hat >= alpha:
        return 1.0
    hoeffding = math.exp(-n * _kl_bernoulli(risk_hat, alpha))
    bentkus = math.e * float(binom.cdf(math.ceil(n * risk_hat), n, alpha))
    return min(hoeffding, bentkus, 1.0)


def learn_then_test(loss, thresholds, alpha, delta=0.1):
    """Fixed-sequence testing from the strictest threshold downward.

    Returns the smallest threshold whose null (risk > alpha) and all stricter ones
    were rejected at level delta. Valid for non-monotone losses bounded in [0, 1].
    """
    loss, thresholds = _calibration_inputs(loss, thresholds, alpha)
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0,1)")
    n = loss.shape[0]
    risk = loss.mean(0)
    chosen = None
    pvalues = []
    for index in range(len(thresholds) - 1, -1, -1):
        p = hoeffding_bentkus_pvalue(float(risk[index]), n, alpha)
        pvalues.append((float(thresholds[index]), p))
        if p > delta:
            break
        chosen = index
    return {"method": "learn_then_test_fixed_sequence", "alpha": alpha, "delta": delta,
            "n_calibration": n, "threshold": float(thresholds[chosen]) if chosen is not None else math.inf,
            "index": chosen, "calibration_risk": float(risk[chosen]) if chosen is not None else None,
            "guarantee": "With probability >= 1-delta over iid calibration samples, population expected loss <= alpha",
            "not_guaranteed": "Per-patient FDP or the realised finite test-set mean",
            "tested": pvalues}


# ----------------------------------------------------------------------- Mondrian

def mondrian_calibrate(loss, groups: Sequence, thresholds, alpha, method="crc", delta=0.1, min_group_size=30):
    """Calibrate separately within each group; small groups abstain (threshold=inf)."""
    loss, thresholds = _calibration_inputs(loss, thresholds, alpha)
    groups = np.asarray(groups)
    if groups.shape != (len(loss),) or method not in {"crc", "ltt"} or min_group_size < 1:
        raise ValueError("Invalid groups, method, or min_group_size")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0,1)")
    out = {}
    for g in sorted(set(groups.tolist()), key=str):
        m = groups == g
        if m.sum() < min_group_size:
            out[str(g)] = {"threshold": math.inf, "n_calibration": int(m.sum()),
                           "reason": f"fewer than {min_group_size} calibration images; abstain"}
            continue
        fn = conformal_risk_control if method == "crc" else learn_then_test
        kwargs = {} if method == "crc" else {"delta": delta}
        out[str(g)] = fn(loss[m], thresholds, alpha, **kwargs)
    return out


def evaluate_threshold(scores, correct, valid, threshold, groups=None):
    """Realised slot-error rate, FDP and coverage at a frozen threshold."""
    loss, coverage = slot_loss_matrix(scores, correct, valid, [threshold])
    fdp, _ = fdr_loss_matrix(scores, correct, valid, [threshold])
    result = {"threshold": float(threshold), "n_images": int(loss.shape[0]),
              "slot_error_rate": float(loss.mean()), "auto_fill_fdp": float(fdp.mean()),
              "any_auto_fill_error_rate": float((loss > 0).mean()),
              "coverage": float(coverage.mean())}
    if groups is not None:
        groups = np.asarray(groups)
        result["by_group"] = {str(g): {"n_images": int((groups == g).sum()),
                                       "slot_error_rate": float(loss[groups == g].mean()),
                                       "coverage": float(coverage[groups == g].mean()),
                                       "auto_fill_fdp": float(fdp[groups == g].mean())}
                              for g in sorted(set(groups.tolist()), key=str)}
    return result

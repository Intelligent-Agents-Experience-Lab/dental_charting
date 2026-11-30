"""Post-hoc calibration and distribution-free risk control for chart auto-fill."""
from .temperature import fit_temperature, apply_temperature
from .risk_control import (
    slot_loss_matrix,
    fdr_loss_matrix,
    chart_event_loss_matrix,
    conformal_risk_control,
    learn_then_test,
    hoeffding_bentkus_pvalue,
    mondrian_calibrate,
    evaluate_threshold,
)

__all__ = [
    "fit_temperature", "apply_temperature", "slot_loss_matrix", "fdr_loss_matrix",
    "conformal_risk_control", "learn_then_test", "hoeffding_bentkus_pvalue",
    "mondrian_calibrate", "evaluate_threshold", "chart_event_loss_matrix",
]

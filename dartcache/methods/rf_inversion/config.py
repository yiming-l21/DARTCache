from __future__ import annotations

from dartcache.core.protocol import ProtocolConfig
from dartcache.scheduling.anchors import retention_anchors


METHOD_NAME = "rf_inversion"
PROTOCOL_CONFIG = ProtocolConfig(
    version="rf_inversion_dartcache_v1",
    split_seed=0,
    calibration_fraction=0.10,
)
INV_TERMINAL_STEP = 26
DEN_TERMINAL_STEP = 27
RETENTION_STEP = {
    "inversion": 2,
    "denoising": 2,
}
FORCED_INTERIOR_ANCHORS = {
    "inversion": tuple(retention_anchors("inversion", RETENTION_STEP["inversion"], INV_TERMINAL_STEP)),
    "denoising": tuple(retention_anchors("denoising", RETENTION_STEP["denoising"], DEN_TERMINAL_STEP)),
}
ARTIFACT_METADATA = {
    "protocol_version": PROTOCOL_CONFIG.version,
    "split_seed": PROTOCOL_CONFIG.split_seed,
    "calibration_fraction": PROTOCOL_CONFIG.calibration_fraction,
    "signal_semantics": "rf_inversion_prediction_trace_v1",
    "inversion_signal": "u_hat_t",
    "denoising_signal": "raw_noise_pred",
    "inversion_risk_metric": "velocity_delta_l1",
    "denoising_risk_metric": "raw_mask_l1",
    "aggregate": "mean",
    "smoothing": "none",
    "stage_normalization": "none",
    "schedule_constructor": "retention_anchor_risk_quantile",
    "retention_step": dict(RETENTION_STEP),
    "inv_terminal_step": INV_TERMINAL_STEP,
    "den_terminal_step": DEN_TERMINAL_STEP,
    "inversion_forced_interior_anchors": list(FORCED_INTERIOR_ANCHORS["inversion"]),
    "denoising_forced_interior_anchors": list(FORCED_INTERIOR_ANCHORS["denoising"]),
}
TRACE_ARTIFACT_METADATA = {
    key: ARTIFACT_METADATA[key]
    for key in (
        "protocol_version",
        "split_seed",
        "calibration_fraction",
        "signal_semantics",
        "inversion_signal",
        "denoising_signal",
    )
}
METHOD_CONFIG = {
    "name": METHOD_NAME,
    "backend": "dartcache.methods.rf_inversion.backend",
    "protocol": PROTOCOL_CONFIG,
    "artifact_metadata": ARTIFACT_METADATA,
}

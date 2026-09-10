from __future__ import annotations

from dartcache.core.protocol import ProtocolConfig


METHOD_NAME = "rf_inversion"
PROTOCOL_CONFIG = ProtocolConfig(
    version="rf_inversion_dartcache_v1",
    split_seed=0,
    calibration_fraction=0.10,
)
# In addition to the stage endpoints (Eq. 8), a small number of interior
# positions near stage boundaries are forced as anchors. These positions
# correspond to high-variation regions and are typically selected by the
# quantile constructor regardless; forcing them ensures boundary coverage.
FORCED_INTERIOR_ANCHORS = {
    "inversion": (24, 25),
    "denoising": (1, 2),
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
    "schedule_constructor": "forced_anchor_risk_quantile",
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

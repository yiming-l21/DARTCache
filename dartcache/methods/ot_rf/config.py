from __future__ import annotations

from dartcache.core.protocol import ProtocolConfig
from dartcache.scheduling.anchors import retention_anchors


METHOD_NAME = "ot_rf"
UPSTREAM_REPOSITORY = "https://github.com/marianlupascu/OT-RF"
UPSTREAM_COMMIT = "90d3954ceb782da935593108235d83963ba4e0a4"
DEFAULT_NUM_STEPS = 28
DEFAULT_GAMMA = 0.5
DEFAULT_ETA = 0.9
DEFAULT_TRANSPORT_STRENGTH = 0.3
DEFAULT_OT_GUIDANCE_PHASE = 0.3
PROTOCOL_CONFIG = ProtocolConfig(
    version="ot_rf_dartcache_v1",
    split_seed=0,
    calibration_fraction=0.1,
)
INV_TERMINAL_STEP = 27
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
    "artifact_schema": "dartcache_calibration_v1",
    "host_method": METHOD_NAME,
    "protocol_version": PROTOCOL_CONFIG.version,
    "signal_semantics": "ot_rf_prediction_trace_v1",
    "inversion_signal": "controlled_velocity",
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
    **ARTIFACT_METADATA,
    "artifact_schema": "dartcache_full_trace_v1",
}
METHOD_CONFIG = {
    "name": METHOD_NAME,
    "backend": "dartcache.methods.ot_rf.pipeline",
    "protocol": PROTOCOL_CONFIG,
    "artifact_metadata": ARTIFACT_METADATA,
}

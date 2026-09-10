"""Method-independent experiment contracts and utilities."""

from .protocol import (
    ProtocolConfig,
    case_id_sequence,
    evaluation_limit,
    filter_items_by_case_ids,
    load_protocol_dataset,
    prepare_protocol,
    split_case_ids,
)
from .tracing import dump_prediction_tensor, trace_enabled_for_case

__all__ = [
    "ProtocolConfig",
    "case_id_sequence",
    "dump_prediction_tensor",
    "evaluation_limit",
    "filter_items_by_case_ids",
    "load_protocol_dataset",
    "prepare_protocol",
    "split_case_ids",
    "trace_enabled_for_case",
]
